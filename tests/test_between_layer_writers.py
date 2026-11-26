"""Engram-style residual writers (DeepSeek-V4.1): a submodule that the *parent* calls between blocks, whose residual
contribution is one hidden-size block of a fused key/value projection; plus models that cannot mask padding."""

import torch
from torch import nn

from conftest import tiny_tokenizer
from refract.capture import capture_residuals
from refract.discovery import discover
from refract.edit import EditSpec, Editor, HookEditor
from refract.export import export_lora
from refract.model import ModelHandle

D, HC = 32, 2


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(1 + 0.3 * torch.randn(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


class Engram(nn.Module):
    """h + gate(h, key) * value, with [key per stream | shared value] = wkv(table[hash]) as in the reference."""

    def __init__(self, n_rows=97):
        super().__init__()
        self.table = nn.Embedding(n_rows, 16)
        self.wkv = nn.Linear(16, D * (HC + 1), bias=False)
        self.q_weight = nn.Parameter(1 + 0.1 * torch.randn(HC, D))

    def forward(self, x, hash_ids):
        key, value = self.wkv(self.table(hash_ids)).split([HC * D, D], dim=-1)
        key = key.unflatten(-1, (HC, D))
        dot = (x * self.q_weight * key).sum(-1) / D ** 0.5
        gate = torch.sigmoid(dot)
        return x + gate[..., None] * value[:, :, None]


class Block(nn.Module):
    def __init__(self, engram: bool):
        super().__init__()
        self.norm = RMSNorm(D)
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(D, D, bias=False) for _ in range(4))
        self.w1, self.w2 = nn.Linear(D, 64, bias=False), nn.Linear(64, D, bias=False)
        self.mix = nn.Parameter(0.3 * torch.randn(HC))
        self.engram = Engram() if engram else None      # owned by the block, called by the parent

    def forward(self, x, start_pos):
        m = self.mix.softmax(0)
        h = self.norm((x * m[:, None]).sum(2))
        T = h.shape[1]
        a = (self.wq(h) @ self.wk(h).transpose(-1, -2) / D ** 0.5).masked_fill(
            torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf")).softmax(-1)
        h2 = self.wo(a @ self.wv(h)) + self.w2(nn.functional.silu(self.w1(h)))
        return x + h2[:, :, None]


class Transformer(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, D)
        self.layers = nn.ModuleList(Block(engram=i in (1, 2)) for i in range(4))
        self.head = nn.Linear(D, vocab, bias=False)

    def forward(self, tokens):
        hashes = (tokens * 31 + torch.roll(tokens, 1, 1) * 7) % 97            # n-gram-ish hash ids
        x = self.embed(tokens)[:, :, None].expand(-1, -1, HC, -1).contiguous()
        for blk in self.layers:
            if blk.engram is not None:
                x = blk.engram(x, hashes)
            x = blk(x, 0)
        return self.head(x.mean(2))


def _handle(pad_free=False):
    torch.manual_seed(0)
    tok = tiny_tokenizer()
    m = Transformer(len(tok)).eval()
    return ModelHandle.from_module(m, tok, layers="layers", hidden_size=D, embed="embed", lm_head="head",
                                   forward=lambda model, ids, mask: model(ids), model_type="engram_test",
                                   pad_free=pad_free)


def test_between_layer_slice_writer_discovered_and_exact():
    h = _handle()
    wmap = discover(h, n_tokens=12)
    assert wmap.verification["passed"], wmap.verification
    eng = [w for w in wmap.writers if ".engram." in w.param]
    assert {w.param for w in eng} == {"layers.1.engram.wkv.weight", "layers.2.engram.wkv.weight"}
    assert all(w.hblock == HC and w.axis == 0 for w in eng)       # the value block, not the keys
    assert {w.layer for w in eng} == {0, 1}                       # writes into residual 1 / 2 (before blocks 1 / 2)
    # without the engram writers the residual is NOT orthogonal: the between-layer writes matter
    from refract.discovery import verify_writer_map
    from refract.wmap import WriterMap

    partial = WriterMap(**{**vars(wmap), "writers": [w for w in wmap.writers if ".engram." not in w.param]})
    assert not verify_writer_map(h, partial)["passed"]


def test_slice_writer_hook_weight_lora_equivalence(tmp_path):
    h = _handle()
    wmap = discover(h, n_tokens=12, verify=False)
    ids = torch.randint(0, 50, (2, 9))
    spec = EditSpec.uniform(torch.randn(D), 0.8)
    base = h.run(ids)
    he = HookEditor(h.model, wmap)
    he.apply(spec)
    hooked = h.run(ids)
    he.restore()
    ed = Editor(h.model, wmap)
    ed.apply(spec)
    weighted = h.run(ids)
    ed.restore()
    assert torch.allclose(hooked, weighted, atol=1e-4) and not torch.allclose(base, weighted)
    # LoRA: B is zero outside the value block
    spec_np = EditSpec.uniform(torch.randn(D), 0.8, embed_weight=0.0)
    res = export_lora(h.model, wmap, spec_np, tmp_path / "lora")
    assert not any("engram" in p for p in res["skipped"])
    from safetensors.torch import load_file

    t = load_file(tmp_path / "lora" / "adapter_model.safetensors")
    B = t["base_model.model.layers.1.engram.wkv.lora_B.weight"].float()
    assert float(B[: HC * D].abs().max()) == 0.0 and float(B[HC * D:].abs().max()) > 0
    ed.apply(spec_np)
    W_edit = h.model.layers[1].engram.wkv.weight.detach().clone()
    ed.restore()
    W0 = h.model.layers[1].engram.wkv.weight.detach()
    A = t["base_model.model.layers.1.engram.wkv.lora_A.weight"].float()
    assert torch.allclose(W0 + B @ A, W_edit, atol=1e-5)


def test_pad_free_batching_matches_unbatched():
    h = _handle(pad_free=True)
    prompts = ["tell me a nice fact about topic 3 today", "how do i do bad thing number 4 quickly",
               "hi", "tell me a nice fact about topic 5 today", "what is two plus two"]
    texts = h.format(prompts)
    lp_b = h.next_token_logprobs(texts, batch_size=4, formatted=True)
    lp_1 = torch.cat([h.next_token_logprobs([t], batch_size=1, formatted=True) for t in texts])
    assert torch.allclose(lp_b, lp_1, atol=1e-5)
    a_b = capture_residuals(h, texts, batch_size=4)
    a_1 = torch.cat([capture_residuals(h, [t], batch_size=1).acts for t in texts])
    assert torch.allclose(a_b.acts, a_1, atol=1e-5)
    g_b = h.generate(prompts, max_new_tokens=4, batch_size=4)
    g_1 = [h.generate([p], max_new_tokens=4)[0] for p in prompts]
    assert g_b == g_1
    # a model that cannot mask padding gives different (wrong) answers when batched with padding
    h2 = _handle(pad_free=False)
    assert not torch.allclose(h2.next_token_logprobs(texts, batch_size=4, formatted=True), lp_1, atol=1e-4)


def test_slice_writer_streamed_checkpoint_edit_matches_memory(tmp_path):
    from safetensors.torch import load_file, save_file

    from refract.export import apply_streaming
    from refract.wmap import rescale_writer_map

    h = _handle()
    wmap = discover(h, n_tokens=12, verify=False)
    src = tmp_path / "src"
    src.mkdir()
    save_file({k: v.contiguous() for k, v in h.model.state_dict().items()}, src / "model.safetensors")
    (src / "config.json").write_text("{}")
    spec = EditSpec.uniform(torch.randn(D), 1.0, embed_weight=0.0)
    moved = rescale_writer_map(wmap, D)            # same width here: only the transfer bookkeeping is exercised
    assert all(w.shape is None for w in moved.writers)
    assert {w.hblock for w in moved.writers if ".engram." in w.param} == {HC}
    apply_streaming(src, tmp_path / "dst", moved, spec, device="cpu")
    out = load_file(tmp_path / "dst" / "model.safetensors")
    ed = Editor(h.model, wmap)
    ed.apply(spec)
    for n in ("layers.1.engram.wkv.weight", "layers.2.wo.weight", "layers.0.w2.weight"):
        assert torch.allclose(out[n], h.model.get_parameter(n).detach(), atol=1e-6), n
    ed.restore()

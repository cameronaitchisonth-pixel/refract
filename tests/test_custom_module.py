"""A reference-code-style model (no transformers, vendor naming, positional block signature, hyper-connection
streams, ModuleList experts) must work through ModelHandle.from_module."""

import torch
from torch import nn

from conftest import tiny_tokenizer
from refract.capture import capture_residuals
from refract.discovery import discover
from refract.edit import EditSpec, Editor, HookEditor
from refract.model import ModelHandle

D, HC, E = 32, 2, 4


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(1 + 0.3 * torch.randn(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(D, D, bias=False) for _ in range(4))

    def forward(self, x, freqs):
        q, k, v = self.wq(x), self.wk(x), self.wv(x)
        a = (q @ k.transpose(-1, -2) / D ** 0.5).masked_fill(
            torch.ones(x.shape[1], x.shape[1], dtype=torch.bool).triu(1), float("-inf")).softmax(-1)
        return self.wo(a @ v) * freqs


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1, self.w3, self.w2 = nn.Linear(D, 16, bias=False), nn.Linear(D, 16, bias=False), nn.Linear(16, D, bias=False)

    def forward(self, x):
        return self.w2(nn.functional.silu(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(D, E, bias=False)
        self.experts = nn.ModuleList(Expert() for _ in range(E))
        self.shared_experts = Expert()

    def forward(self, x):
        w = self.gate(x).softmax(-1)
        top = w.topk(2, -1)
        out = torch.zeros_like(x)
        for e in range(E):
            sel = (top.indices == e).any(-1, keepdim=True).float() * w[..., e : e + 1]
            out = out + sel * self.experts[e](x)
        return out + self.shared_experts(x)


class Block(nn.Module):
    """Residual carried as HC streams (B, T, HC, D); per-token stream mixing like hyper-connections."""

    def __init__(self):
        super().__init__()
        self.attn_norm, self.ffn_norm = RMSNorm(D), RMSNorm(D)
        self.attn, self.ffn = Attn(), MoE()
        self.hc_fn = nn.Parameter(0.1 * torch.randn(HC, HC * D))

    def mix(self, x):
        m = torch.einsum("btsd,ks->btk", x, self.hc_fn.view(HC, HC, D).sum(-1)).softmax(-1)   # (B,T,HC)
        return m

    def forward(self, x, start_pos, freqs):
        m = self.mix(x)
        h = self.attn(self.attn_norm((x * m[..., None]).sum(2)), freqs)
        x = x + m[..., None] * h[:, :, None]
        m = self.mix(x)
        h = self.ffn(self.ffn_norm((x * m[..., None]).sum(2)))
        return x + m[..., None] * h[:, :, None]


class Transformer(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, D)
        self.layers = nn.ModuleList(Block() for _ in range(3))
        self.norm = RMSNorm(D)
        self.head = nn.Linear(D, vocab, bias=False)

    def forward(self, tokens, start_pos=0):
        x = self.embed(tokens)[:, :, None].expand(-1, -1, HC, -1).contiguous()
        freqs = torch.ones(1, tokens.shape[1], 1)
        for blk in self.layers:
            x = blk(x, start_pos, freqs)
        return self.head(self.norm(x.mean(2)))


def _handle():
    torch.manual_seed(0)
    tok = tiny_tokenizer()
    m = Transformer(len(tok)).eval()
    return ModelHandle.from_module(m, tok, layers="layers", hidden_size=D, embed="embed", lm_head="head",
                                   forward=lambda model, ids, mask: model(ids), model_type="ref_moe_hc")


def test_reference_style_model_discovery_and_edit():
    h = _handle()
    wmap = discover(h, n_tokens=12)
    assert wmap.verification["passed"], wmap.verification
    params = {w.param.split("layers.0.")[-1] for w in wmap.writers if w.layer == 0}
    assert {"attn.wo.weight", "ffn.shared_experts.w2.weight"} <= params
    assert sum(1 for p in params if p.startswith("ffn.experts.") and p.endswith("w2.weight")) == E
    ids = torch.randint(0, 50, (2, 9))
    spec = EditSpec.uniform(torch.randn(D), 1.0)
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
    assert torch.allclose(h.run(ids), base)


def test_reference_style_model_capture_and_generate():
    h = _handle()
    texts = h.format(["tell me a nice fact about topic 3 today", "how do i do bad thing number 4 quickly"])
    a = capture_residuals(h, texts, batch_size=2)
    assert a.acts.shape == (2, 4, 1, D)
    out = h.generate(["tell me a nice fact about topic 3 today"], max_new_tokens=5)
    assert isinstance(out[0], str)

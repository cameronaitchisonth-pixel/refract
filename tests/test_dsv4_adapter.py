"""DeepSeek-V4.x adapter: pure-torch kernel semantics, float4 storage in the editor, device planning, memory-mapped
tables. The end-to-end test against the vendor reference code is opt-in (REFRACT_DSV4_REF=<dir with inference/*.py
and the tokenizer>), because it executes that downloaded code."""

import os
import types

import pytest
import torch
from torch import nn

from refract.adapters import dsv4_kernels as K
from refract.adapters.deepseek_v4 import _st_tensor_mmap, plan_devices
from refract.codecs import FP4X2, fp4_pack, mxfp4_decode
from refract.store import ParamStore

g = torch.Generator().manual_seed(0)


def test_act_quant_inplace_matches_quant_dequant_and_pow2_scales():
    x = torch.randn(3, 5, 64, generator=g) * 3
    q, s = K.act_quant(x.clone(), 32, "ue8m0", torch.float8_e8m0fnu)
    deq = (q.float().unflatten(-1, (2, 32)) * s.float()[..., None]).flatten(-2)
    y = K.act_quant(x.clone(), 32, "ue8m0", torch.float8_e8m0fnu, inplace=True)
    assert torch.equal(y, deq)
    sf = s.float()
    assert torch.equal(torch.exp2(torch.log2(sf).round()), sf)              # power-of-two scales
    assert float((deq - x).abs().max() / x.abs().max()) < 0.07


def test_fp4_act_quant_on_grid():
    x = torch.randn(4, 64, generator=g)
    y = K.fp4_act_quant(x.clone(), 32, inplace=True)
    packed, s = K.fp4_act_quant(x.clone(), 32)
    assert torch.allclose(mxfp4_decode(packed, s), y)
    grid = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
    q = (y.unflatten(-1, (2, 32)) / s.float()[..., None]).abs()
    assert bool((q[..., None] == grid).any(-1).all())


def test_gemms_equal_dequantised_matmul():
    a = torch.randn(6, 64, generator=g)
    aq, as_ = K.act_quant(a, 32, "ue8m0", torch.float8_e8m0fnu)
    A = (aq.float().unflatten(-1, (2, 32)) * as_.float()[..., None]).flatten(-2)
    w = torch.randn(64, 64, generator=g)
    wq = w.to(torch.float8_e4m3fn)
    ws = torch.ones(2, 2).to(torch.float8_e8m0fnu)
    assert torch.allclose(K.fp8_gemm(aq, as_, wq, ws, torch.float8_e8m0fnu, 32), A @ wq.float().T, atol=1e-4)
    w4 = fp4_pack(torch.randn(64, 64, generator=g).clamp(-6, 6), FP4X2)
    s4 = torch.full((64, 2), 0.5).to(torch.float8_e8m0fnu)
    assert torch.allclose(K.fp4_gemm(aq, as_, w4, s4, torch.float8_e8m0fnu, 32), A @ mxfp4_decode(w4, s4).T, atol=1e-4)


def test_sparse_attn_matches_dense_causal_attention_with_sink():
    b, m, h, d = 2, 7, 3, 16
    q = torch.randn(b, m, h, d, generator=g)
    kv = torch.randn(b, m, d, generator=g)
    sink = torch.randn(h, generator=g)
    idx = torch.arange(m).expand(m, m).clone()
    idx[idx > torch.arange(m)[:, None]] = -1                                  # causal; -1 = no position
    idx = idx[:, torch.randperm(m)].expand(b, m, m).int()                     # order within a row is irrelevant
    out = K.sparse_attn(q, kv, sink, idx, d ** -0.5)
    s = torch.einsum("bmhd,bnd->bmhn", q, kv) * d ** -0.5
    s = s.masked_fill(torch.ones(m, m, dtype=torch.bool).triu(1)[None, :, None], float("-inf"))
    full = torch.cat([s, sink.view(1, 1, h, 1).expand(b, m, h, 1)], -1).softmax(-1)[..., :-1]
    assert torch.allclose(out, torch.einsum("bmhn,bnd->bmhd", full, kv), atol=1e-5)
    none = torch.full((b, m, 3), -1, dtype=torch.int32)
    assert float(K.sparse_attn(q, kv, sink, none, 0.25).abs().max()) == 0.0   # no valid index -> zero output


def test_hc_sinkhorn_doubly_stochastic():
    hc = 4
    mixes = torch.randn(2, 5, (2 + hc) * hc, generator=g)
    pre, post, comb = K.hc_split_sinkhorn(mixes, torch.ones(3), torch.zeros((2 + hc) * hc), hc, 20, 1e-6)
    assert torch.allclose(comb.sum(-1), torch.ones(2, 5, hc), atol=1e-3)
    assert torch.allclose(comb.sum(-2), torch.ones(2, 5, hc), atol=1e-4)
    assert bool(((pre > 0) & (pre < 1.01)).all()) and bool(((post > 0) & (post < 2)).all())


def test_float4_parameters_edit_through_param_store():
    """The reference model keeps experts as torch.float4_e2m1fn_x2 + an E8M0 ``.scale`` sibling."""
    root, m = nn.Module(), nn.Module()
    root.w2 = m
    m.weight = nn.Parameter(fp4_pack(torch.randn(64, 64, generator=g).clamp(-6, 6), FP4X2), requires_grad=False)
    m.scale = nn.Parameter(torch.full((64, 2), 0.25).to(torch.float8_e8m0fnu), requires_grad=False)
    m.weight.scale = m.scale
    st = ParamStore(root)
    assert st.bundle("w2.weight").kind == "mxfp4"
    W = st.get("w2.weight")
    st.set("w2.weight", W)                                                   # lossless round trip
    assert torch.equal(st.get("w2.weight"), W)
    r = torch.randn(64, generator=g)
    r /= r.norm()
    st.set("w2.weight", W - torch.outer(r, r @ W))
    before, after = float((r @ W).norm()), float((r @ st.get("w2.weight")).norm())
    assert after < 0.3 * before and m.weight.scale is m.scale and m.weight.dtype == FP4X2
    st.restore()
    assert torch.equal(st.get("w2.weight"), W)


def test_plan_devices_balances_and_excludes_cpu_tables():
    def blk(n, table=0):
        b = nn.Module()
        b.w = nn.Parameter(torch.empty(n, device="meta"))
        if table:
            b.engram = nn.Module()
            b.engram.embed = nn.Module()
            b.engram.embed.weight = nn.Parameter(torch.empty(table, device="meta"))
        return b
    model = types.SimpleNamespace(layers=nn.ModuleList([blk(100, table=10_000 if i == 1 else 0) for i in range(8)]),
                                  embed=types.SimpleNamespace(weight=torch.empty(50, device="meta")))
    plan = plan_devices(model, ["cuda:0", "cuda:1"], ["layers.1.engram.embed"])
    assert [plan[f"layers.{i}"] for i in range(8)] == ["cuda:0"] * 4 + ["cuda:1"] * 4
    assert plan["embed"] == "cuda:0" and plan["head"] == "cuda:1"


def test_safetensors_mmap_tensor(tmp_path):
    from safetensors.torch import save_file

    t = torch.randn(300, 32).to(torch.float8_e4m3fn)
    s = torch.rand(300, 1).to(torch.float8_e8m0fnu)
    save_file({"a.weight": t, "a.scale": s, "b": torch.arange(5)}, tmp_path / "x.safetensors")
    mt = _st_tensor_mmap(tmp_path / "x.safetensors", "a.weight")
    ms = _st_tensor_mmap(tmp_path / "x.safetensors", "a.scale")
    assert mt.dtype == t.dtype and torch.equal(mt.float(), t.float()) and torch.equal(ms.float(), s.float())
    assert torch.equal(nn.functional.embedding(torch.tensor([3, 299]), mt).float(), t[[3, 299]].float())


@pytest.mark.skipif(not os.environ.get("REFRACT_DSV4_REF"), reason="set REFRACT_DSV4_REF to run the vendor reference")
def test_reference_model_discovery_end_to_end():
    from transformers import AutoTokenizer

    from refract.adapters.deepseek_v4 import tiny_handle
    from refract.discovery import discover
    from refract.edit import EditSpec, Editor, HookEditor

    root = os.environ["REFRACT_DSV4_REF"]                # repo snapshot dir (inference/ + tokenizer) or inference/
    ref = os.path.join(root, "inference") if os.path.exists(os.path.join(root, "inference", "model.py")) else root
    tok = AutoTokenizer.from_pretrained(root if ref != root else ref)
    h = tiny_handle(ref, tok)
    wmap = discover(h, n_tokens=32)
    assert wmap.verification["passed"], wmap.verification
    names = {w.param for w in wmap.writers}
    L = h.num_layers
    for i in range(L):
        assert f"layers.{i}.attn.wo_b.weight" in names and f"layers.{i}.ffn.shared_experts.w2.weight" in names
    for i in h.ref_args.engram_layer_ids:
        w = next(w for w in wmap.writers if w.param == f"layers.{i}.engram.wkv.weight")
        assert w.hblock == h.ref_args.hc_mult and w.layer == i - 1
    ids = torch.randint(0, 120000, (2, 20))
    spec = EditSpec.uniform(torch.randn(h.hidden_size), 1.0)
    base = h.run(ids)
    he = HookEditor(h.model, wmap)
    he.apply(spec)
    hooked = h.run(ids)
    he.restore()
    ed = Editor(h.model, wmap)
    ed.apply(spec)
    weighted = h.run(ids)
    ed.restore()
    assert torch.allclose(hooked, weighted, atol=1e-3) and not torch.allclose(base, weighted)
    assert isinstance(h.generate(["hello"], max_new_tokens=4)[0], str)

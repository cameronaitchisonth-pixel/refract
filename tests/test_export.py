import json

import pytest
import torch

from conftest import tiny_model
from refract.codecs import fp8_block_decode, fp8_block_encode
from refract.discovery import discover
from refract.edit import EditSpec, Editor
from refract.export import apply_streaming, export_lora
from refract.model import ModelHandle

STREAM_ARCHS = ["llama", "gemma3_text", "qwen3_moe", "gpt2", "gpt_oss", "qwen2_moe"]


def _logits(m, ids):
    with torch.no_grad():
        return m(input_ids=ids).logits.float()


@pytest.mark.parametrize("arch", STREAM_ARCHS)
def test_streaming_matches_in_memory(arch, tmp_path):
    from transformers import AutoModelForCausalLM

    m = tiny_model(arch)
    h = ModelHandle.from_model(m)
    wmap = discover(h, verify=False)
    src = tmp_path / "src"
    m.save_pretrained(src)
    spec = EditSpec.uniform(torch.randn(h.num_layers + 1, 2, h.hidden_size), 0.8, embed_weight=0.6, norm_preserve=True)
    apply_streaming(src, tmp_path / "dst", wmap, spec, device="cpu")
    ids = torch.randint(0, 200, (2, 12))
    Editor(m, wmap).apply(spec)
    ref = _logits(m, ids)
    m2 = AutoModelForCausalLM.from_pretrained(tmp_path / "dst", dtype=torch.float32).eval()
    out = _logits(m2, ids)
    assert torch.allclose(ref, out, atol=1e-4, rtol=1e-4), (ref - out).abs().max()


@pytest.mark.parametrize("arch", ["llama", "qwen3", "gemma3_text"])
def test_lora_export_equivalent(arch, tmp_path):
    from peft import PeftModel

    m = tiny_model(arch)
    h = ModelHandle.from_model(m)
    wmap = discover(h, verify=False)
    spec = EditSpec.uniform(torch.randn(1, 2, h.hidden_size), 0.9, embed_weight=0.0, norm_preserve=False)
    export_lora(m, wmap, spec, tmp_path / "lora")
    ids = torch.randint(0, 200, (2, 10))
    pm = PeftModel.from_pretrained(tiny_model(arch), tmp_path / "lora").eval()
    lora_out = _logits(pm, ids)
    Editor(m, wmap).apply(spec)
    ref = _logits(m, ids)
    assert torch.allclose(ref, lora_out, atol=1e-4), (ref - lora_out).abs().max()


def test_fp8_block_roundtrip():
    torch.manual_seed(0)
    W = torch.randn(70, 130)
    q, s = fp8_block_encode(W, (3, 5), (70, 130), torch.float8_e4m3fn)
    assert q.dtype == torch.float8_e4m3fn and s.shape == (3, 5)
    W2 = fp8_block_decode(q, s)
    assert (W2 - W).norm() / W.norm() < 0.05


def test_streaming_fp8_checkpoint(tmp_path):
    """Writers stored as block-FP8 with separate scale tensors are dequantised, edited and re-quantised."""
    from safetensors.torch import load_file, save_file

    m = tiny_model("llama")
    h = ModelHandle.from_model(m)
    wmap = discover(h, verify=False)
    src = tmp_path / "src"
    m.save_pretrained(src)
    sd = load_file(src / "model.safetensors")
    fp8_names = [w.param for w in wmap.writers if w.role != "embed"]
    for n in fp8_names:
        W = sd[n].float()
        q, s = fp8_block_encode(W, (2, 2), tuple(W.shape), torch.float8_e4m3fn)
        sd[n] = q
        sd[n + "_scale_inv"] = s
    save_file(sd, src / "model.safetensors", metadata={"format": "pt"})
    spec = EditSpec.uniform(torch.randn(h.hidden_size), 1.0, embed_weight=0.0)
    apply_streaming(src, tmp_path / "dst", wmap, spec, device="cpu")
    out = load_file(tmp_path / "dst" / "model.safetensors")
    R = spec.basis(1)
    for n in fp8_names:
        assert out[n].dtype == torch.float8_e4m3fn
        W = fp8_block_decode(out[n], out[n + "_scale_inv"])
        rel = (R @ W).norm() / W.norm()
        assert rel < 0.05, (n, float(rel))


def test_mxfp4_matches_compressed_tensors_and_roundtrips():
    from compressed_tensors.compressors.mx_utils import decompress_mx_scale
    from compressed_tensors.compressors.nvfp4.helpers import unpack_fp4_from_uint8

    from refract.codecs import mxfp4_decode, mxfp4_encode

    torch.manual_seed(0)
    W = torch.randn(48, 128)
    packed, s = mxfp4_encode(W, torch.zeros(48, 4, dtype=torch.uint8), torch.uint8)
    ours = mxfp4_decode(packed, s)
    ref = unpack_fp4_from_uint8(packed, 48, 128, dtype=torch.float32) * \
        decompress_mx_scale(s).float().repeat_interleave(32, dim=-1)
    assert torch.equal(ours, ref)
    assert (ours - W).norm() / W.norm() < 0.2            # fp4 is coarse
    # idempotent in value: re-encoding decoded weights is lossless (bytes may differ, e.g. 3s == 6*(s/2))
    p2, s2 = mxfp4_encode(ours, s, torch.uint8)
    assert torch.equal(mxfp4_decode(p2, s2), ours)
    # DeepSeek layout: int8 storage + float8_e8m0fnu scales
    pi, si = mxfp4_encode(W, torch.zeros(48, 4, dtype=torch.float8_e8m0fnu), torch.int8)
    assert pi.dtype == torch.int8 and si.dtype == torch.float8_e8m0fnu
    assert torch.equal(mxfp4_decode(pi, si), ours)


def test_fp8_pow2_scales():
    from refract.codecs import Bundle, decode, encode

    torch.manual_seed(1)
    W = torch.randn(64, 96) * 0.05
    w0 = torch.zeros(64, 96, dtype=torch.float8_e4m3fn)
    s0 = torch.zeros(2, 3, dtype=torch.float8_e8m0fnu)
    b = Bundle("fp8", {"w": "w", "s": "s"})
    enc = encode(b, W, {"w": w0, "s": s0}.__getitem__)
    assert enc["s"].dtype == torch.float8_e8m0fnu
    sv = enc["s"].float()
    assert torch.equal(torch.exp2(torch.log2(sv).round()), sv)      # powers of two
    W2 = decode(b, enc.__getitem__)
    assert (W2 - W).norm() / W.norm() < 0.05

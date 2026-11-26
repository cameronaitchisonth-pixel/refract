"""Weight codecs: decode stored tensors to float32 for editing, re-encode afterwards.

Supported:
  * dense      bf16 / fp16 / fp32 (cast)
  * fp8-block  float8_e4m3fn weights with a block-wise float32 multiplier (DeepSeek-style ``weight_scale_inv``;
               dequant = q * scale_inv). Block size is inferred from the tensor/scale shapes.
  * fp8-block also with power-of-two scales (E8M0 / uint8 log2): DeepSeek-V4 32x32, MXFP8 1x32 (re-encoded
               with scales rounded *up* to a power of two)
  * mxfp4      FP4 E2M1 packed two per byte (low nibble first), one power-of-two scale per 32 inputs:
               DeepSeek-V4 int8 + float8_e8m0fnu ``.scale``; compressed-tensors mxfp4-pack-quantized uint8
               ``weight_packed`` + uint8 ``weight_scale``
  * int4-pack  compressed-tensors "pack-quantized" symmetric int4 (``weight_packed`` / ``weight_scale`` /
               ``weight_shape``). EXPERIMENTAL: requires the ``compressed-tensors`` package; re-quantization uses
               a plain symmetric max-abs grid, which may differ slightly from the original quantizer.

A codec works on a "bundle": a dict of the raw tensors that together encode one logical weight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

FP8_DTYPES = tuple(d for d in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if d)
FP8_MAX = {d: float(torch.finfo(d).max) for d in FP8_DTYPES}
E8M0 = getattr(torch, "float8_e8m0fnu", None)
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
_FP4_MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])   # rounding boundaries between |values|


# ----------------------------------------------------------------------------- MX scales (E8M0: power of two)

def is_e8m0(t: torch.Tensor | torch.dtype) -> bool:
    d = t if isinstance(t, torch.dtype) else t.dtype
    return E8M0 is not None and d == E8M0


def scale_decode(s: torch.Tensor) -> torch.Tensor:
    """Float value of a block scale: float, E8M0 (float8_e8m0fnu) or uint8 log2-biased-127 (compressed-tensors MX)."""
    if is_e8m0(s):
        return s.float()
    if s.dtype == torch.uint8:
        return torch.exp2(s.float() - 127.0)
    return s.float()


def scale_encode(v: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Inverse of scale_decode. Power-of-two formats round *up* so quantised values never overflow."""
    if is_e8m0(like) or like.dtype == torch.uint8:
        e = torch.ceil(torch.log2(v.clamp_min(2.0 ** -126))).clamp(-127, 127)
        if like.dtype == torch.uint8:
            return (e + 127).to(torch.uint8)
        return torch.exp2(e).to(like.dtype)
    return v.to(like.dtype)


def _is_pow2_scale(like: torch.Tensor) -> bool:
    return is_e8m0(like) or like.dtype == torch.uint8


# ----------------------------------------------------------------------------- FP4 (E2M1) packed, MX group scales

# torch's packed E2M1 dtype (the DeepSeek reference code stores experts in it)
FP4X2 = getattr(torch, "float4_e2m1fn_x2", None)


def fp4_unpack(packed: torch.Tensor) -> torch.Tensor:
    """(…, n/2) int8/uint8 -> (…, n) float. Low nibble first (DeepSeek reference / compressed-tensors convention)."""
    u = packed.view(torch.uint8) if packed.dtype in (torch.int8, FP4X2) else packed
    lo, hi = (u & 0x0F).long(), ((u >> 4) & 0x0F).long()
    t = FP4_TABLE.to(u.device)
    return torch.stack([t[lo], t[hi]], dim=-1).flatten(-2)


def fp4_pack(q: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Round float values (already divided by their scale) to the E2M1 grid and pack two per byte."""
    a = q.abs()
    idx = torch.bucketize(a, _FP4_MID.to(q.device)).to(torch.uint8)       # 0..7
    idx = idx | (torch.signbit(q).to(torch.uint8) << 3)
    idx = idx.reshape(*q.shape[:-1], q.shape[-1] // 2, 2)
    packed = idx[..., 0] | (idx[..., 1] << 4)
    return packed.view(dtype) if dtype in (torch.int8, FP4X2) else packed


def mxfp4_decode(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    vals = fp4_unpack(packed)
    group = vals.shape[-1] // scale.shape[-1]
    return vals * scale_decode(scale).repeat_interleave(group, dim=-1)


def mxfp4_encode(W: torch.Tensor, scale_like: torch.Tensor, packed_dtype: torch.dtype):
    G = scale_like.shape[-1]
    group = W.shape[-1] // G
    Wg = W.reshape(*W.shape[:-1], G, group)
    amax = Wg.abs().amax(-1)
    s_enc = scale_encode(amax / 6.0, scale_like)
    s = scale_decode(s_enc)
    q = (Wg / s[..., None].clamp_min(1e-38)).clamp(-6.0, 6.0).reshape(W.shape)
    return fp4_pack(q, packed_dtype), s_enc


def is_fp8(t: torch.Tensor) -> bool:
    return t.dtype in FP8_DTYPES


# ----------------------------------------------------------------------------- fp8 block

def _block_shape(w_shape: tuple[int, ...], s_shape: tuple[int, ...]) -> tuple[int, int]:
    if len(s_shape) == 0 or (len(s_shape) == 1 and s_shape[0] == 1):
        return (w_shape[-2], w_shape[-1])  # per-tensor scale
    return (math.ceil(w_shape[-2] / s_shape[-2]), math.ceil(w_shape[-1] / s_shape[-1]))


def _expand_scale(scale: torch.Tensor, w_shape: tuple[int, ...], block: tuple[int, int]) -> torch.Tensor:
    if scale.numel() == 1:
        return scale.reshape(())
    s = scale.repeat_interleave(block[0], dim=-2).repeat_interleave(block[1], dim=-1)
    return s[..., : w_shape[-2], : w_shape[-1]]


def fp8_block_decode(w: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    sv = scale_decode(scale_inv)
    if w.ndim == 1:
        return w.float() * sv.reshape(-1)[0]
    block = _block_shape(tuple(w.shape), tuple(scale_inv.shape))
    return w.float() * _expand_scale(sv, tuple(w.shape), block)


def fp8_block_encode(W: torch.Tensor, scale_shape: tuple[int, ...], w_shape: tuple[int, ...], dtype: torch.dtype):
    """Re-quantize float W to fp8 with fresh per-block max-abs scales of the given scale shape."""
    fmax = FP8_MAX[dtype]
    if len(scale_shape) == 0 or math.prod(scale_shape) == 1:
        amax = W.abs().amax().clamp_min(1e-12)
        s = (amax / fmax).reshape(scale_shape) if scale_shape else amax / fmax
        q = (W / s.reshape(())).clamp(-fmax, fmax).to(dtype)
        return q, s.float()
    block = _block_shape(w_shape, scale_shape)
    H, Wd = w_shape[-2], w_shape[-1]
    ph, pw = scale_shape[-2] * block[0] - H, scale_shape[-1] * block[1] - Wd
    Wp = torch.nn.functional.pad(W, (0, pw, 0, ph))
    lead = Wp.shape[:-2]
    Wb = Wp.reshape(*lead, scale_shape[-2], block[0], scale_shape[-1], block[1])
    amax = Wb.abs().amax(dim=(-3, -1)).clamp_min(1e-12)  # (..., sb0, sb1)
    s = amax / fmax
    q = (Wb / s[..., :, None, :, None]).clamp(-fmax, fmax)
    q = q.reshape(Wp.shape)[..., :H, :Wd].to(dtype)
    return q, s.float()


def fp8_block_encode_pow2(W: torch.Tensor, s0: torch.Tensor, w0: torch.Tensor):
    """FP8 with power-of-two (E8M0 / uint8-log2) block scales, e.g. DeepSeek-V4 32x32 blocks, MXFP8 1x32."""
    fmax = FP8_MAX[w0.dtype]
    block = _block_shape(tuple(w0.shape), tuple(s0.shape))
    H, Wd = w0.shape[-2], w0.shape[-1]
    ph, pw = s0.shape[-2] * block[0] - H, s0.shape[-1] * block[1] - Wd
    Wp = torch.nn.functional.pad(W, (0, pw, 0, ph))
    lead = Wp.shape[:-2]
    Wb = Wp.reshape(*lead, s0.shape[-2], block[0], s0.shape[-1], block[1])
    amax = Wb.abs().amax(dim=(-3, -1))
    s_enc = scale_encode(amax / fmax, s0)
    s = scale_decode(s_enc)
    q = (Wb / s[..., :, None, :, None].clamp_min(1e-38)).clamp(-fmax, fmax)
    return q.reshape(Wp.shape)[..., :H, :Wd].to(w0.dtype), s_enc


# ----------------------------------------------------------------------------- int4 (compressed-tensors)

def int4_decode(packed: torch.Tensor, scale: torch.Tensor, shape: torch.Tensor | tuple[int, int]) -> torch.Tensor:
    from compressed_tensors.compressors import unpack_from_int32

    shp = torch.Size([int(x) for x in (shape.tolist() if isinstance(shape, torch.Tensor) else shape)])
    q = unpack_from_int32(packed, 4, shp)
    group = shp[-1] // scale.shape[-1]
    return q.float() * scale.float().repeat_interleave(group, dim=-1)


def int4_encode(W: torch.Tensor, scale_like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from compressed_tensors.compressors import pack_to_int32

    group = W.shape[-1] // scale_like.shape[-1]
    Wg = W.reshape(*W.shape[:-1], scale_like.shape[-1], group)
    s = (Wg.abs().amax(-1) / 7.0).clamp_min(1e-12)
    q = torch.round(Wg / s[..., None]).clamp(-8, 7).reshape(W.shape).to(torch.int8)
    return pack_to_int32(q, 4), s.to(scale_like.dtype)


# ----------------------------------------------------------------------------- bundle resolution

@dataclass
class Bundle:
    """How one logical weight is stored. ``names`` maps role -> concrete tensor name."""

    kind: str  # dense | fp8 | int4
    names: dict[str, str]


SCALE_SUFFIXES = ("_scale_inv", "_scale")


def resolve_bundle(name: str, has: Callable[[str], bool], dtype_of: Callable[[str], torch.dtype]) -> Bundle:
    """Figure out which stored tensors encode the logical weight ``name``."""
    base = name[: -len(".weight")] if name.endswith(".weight") else name
    if has(name):
        if dtype_of(name) in (torch.int8, torch.uint8) or (FP4X2 is not None and dtype_of(name) == FP4X2):
            for cand in (base + ".scale", name + "_scale", base + ".weight_scale", name + "_scale_inv"):
                if has(cand):
                    return Bundle("mxfp4", {"w": name, "s": cand})
        if is_fp8_dtype(dtype_of(name)):
            for cand in (name + "_scale_inv", base + ".weight_scale_inv", name + "_scale", base + ".weight_scale",
                         base + ".scale_inv", base + ".scale"):
                if has(cand):
                    return Bundle("fp8", {"w": name, "s": cand})
            raise KeyError(f"fp8 tensor {name} has no scale tensor")
        return Bundle("dense", {"w": name})
    if has(base + ".weight_packed"):
        if dtype_of(base + ".weight_packed") == torch.uint8:     # compressed-tensors mxfp4-pack-quantized
            return Bundle("mxfp4", {"w": base + ".weight_packed", "s": base + ".weight_scale"})
        return Bundle("int4", {"w": base + ".weight_packed", "s": base + ".weight_scale", "shape": base + ".weight_shape"})
    raise KeyError(name)


def is_fp8_dtype(d: torch.dtype) -> bool:
    return d in FP8_DTYPES


def decode(bundle: Bundle, get: Callable[[str], torch.Tensor]) -> torch.Tensor:
    if bundle.kind == "dense":
        return get(bundle.names["w"]).float()
    if bundle.kind == "fp8":
        return fp8_block_decode(get(bundle.names["w"]), get(bundle.names["s"]))
    if bundle.kind == "int4":
        return int4_decode(get(bundle.names["w"]), get(bundle.names["s"]), get(bundle.names["shape"]))
    if bundle.kind == "mxfp4":
        return mxfp4_decode(get(bundle.names["w"]), get(bundle.names["s"]))
    raise ValueError(bundle.kind)


def encode(bundle: Bundle, W: torch.Tensor, get: Callable[[str], torch.Tensor]) -> dict[str, torch.Tensor]:
    """Encode float W into the bundle's storage format. ``get`` supplies the original tensors (for dtype/shape)."""
    if bundle.kind == "dense":
        return {bundle.names["w"]: W.to(get(bundle.names["w"]).dtype)}
    if bundle.kind == "fp8":
        w0, s0 = get(bundle.names["w"]), get(bundle.names["s"])
        if w0.ndim == 1:
            q, s = fp8_block_encode(W[None], (1, 1), (1, W.shape[0]), w0.dtype)
            return {bundle.names["w"]: q[0], bundle.names["s"]: s.reshape(s0.shape).to(s0.dtype)}
        if _is_pow2_scale(s0):
            return dict(zip((bundle.names["w"], bundle.names["s"]), fp8_block_encode_pow2(W, s0, w0)))
        q, s = fp8_block_encode(W, tuple(s0.shape), tuple(w0.shape), w0.dtype)
        return {bundle.names["w"]: q, bundle.names["s"]: s.reshape(s0.shape).to(s0.dtype)}
    if bundle.kind == "mxfp4":
        w0, s0 = get(bundle.names["w"]), get(bundle.names["s"])
        q, s = mxfp4_encode(W, s0, w0.dtype)
        return {bundle.names["w"]: q, bundle.names["s"]: s}
    if bundle.kind == "int4":
        packed, s = int4_encode(W, get(bundle.names["s"]))
        return {bundle.names["w"]: packed, bundle.names["s"]: s}
    raise ValueError(bundle.kind)

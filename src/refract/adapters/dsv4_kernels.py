"""Pure-PyTorch versions of the DeepSeek-V4.x reference ``kernel.py`` (TileLang) functions.

Same signatures and semantics, so the reference ``model.py`` runs unchanged on CPU (discovery on shrunk models) or on
GPUs where the TileLang kernels do not build. Quantisation is simulated exactly where the kernels define it (block
amax, power-of-two scale rounding, FP8 / E2M1 rounding); accumulation is fp32. Differences from the GPU kernels are
limited to accumulation order and E2M1 rounding ties.
"""

from __future__ import annotations

import torch

from ..codecs import FP4X2, fp4_pack, fp4_unpack, fp8_block_decode, mxfp4_decode

FP8_MAX = 448.0
FP4_MAX = 6.0
_FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_FP4_MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


def _pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    return torch.exp2(torch.ceil(torch.log2(x)))


def _fp4_round(q: torch.Tensor) -> torch.Tensor:
    idx = torch.bucketize(q.abs(), _FP4_MID.to(q.device))
    return _FP4_GRID.to(q.device)[idx] * torch.where(torch.signbit(q), -1.0, 1.0)


def act_quant(x: torch.Tensor, block_size: int = 128, scale_fmt: str | None = None,
              scale_dtype: torch.dtype = torch.float32, inplace: bool = False):
    """Block-wise FP8 quantisation along the last dim; inplace=True writes quant+dequant back into x."""
    N = x.size(-1)
    assert N % block_size == 0
    z = x.float().unflatten(-1, (N // block_size, block_size))
    s = z.abs().amax(-1).clamp_min(1e-4) / FP8_MAX
    if scale_fmt is not None:
        s = _pow2_ceil(s)
    q = (z / s[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((q.float() * s[..., None]).flatten(-2).to(x.dtype))
        return x
    return q.flatten(-2), s.to(scale_dtype)


def fp4_act_quant(x: torch.Tensor, block_size: int = 32, inplace: bool = False,
                  scale_dtype: torch.dtype = torch.float8_e8m0fnu):
    """Block-wise E2M1 with power-of-two (E8M0) or E4M3 scales; inplace=True dequantises back into x."""
    N = x.size(-1)
    assert N % block_size == 0
    z = x.float().unflatten(-1, (N // block_size, block_size))
    amax = z.abs().amax(-1)
    if scale_dtype == torch.float8_e4m3fn:
        s = (amax.clamp_min(6 * 2 ** -9) / FP4_MAX).to(torch.float8_e4m3fn).float()
    else:
        s = _pow2_ceil(amax.clamp_min(6 * 2 ** -126) / FP4_MAX)
    q = (z / s[..., None]).clamp(-FP4_MAX, FP4_MAX)
    if inplace:
        x.copy_((_fp4_round(q) * s[..., None]).flatten(-2).to(x.dtype))
        return x
    return fp4_pack(q.flatten(-2), FP4X2 or torch.uint8), s.to(scale_dtype)


def _act_dequant(a: torch.Tensor, a_s: torch.Tensor) -> torch.Tensor:
    K = a.size(-1)
    s = a_s.float().reshape(*a.shape[:-1], -1)
    return a.float() * s.repeat_interleave(K // s.shape[-1], dim=-1)


def fp8_gemm(a: torch.Tensor, a_s: torch.Tensor, b: torch.Tensor, b_s: torch.Tensor,
             scale_dtype: torch.dtype = torch.float32, block_size: int = 128) -> torch.Tensor:
    """C = A_fp8 @ B_fp8^T with per-(row, K-block) activation and per-(N-block, K-block) weight scales."""
    A = _act_dequant(a, a_s)
    B = fp8_block_decode(b, b_s)
    return (A @ B.T.to(A.device)).to(torch.get_default_dtype())


def fp4_gemm(a: torch.Tensor, a_s: torch.Tensor, b: torch.Tensor, b_s: torch.Tensor,
             scale_dtype: torch.dtype = torch.float32, act_block_size: int = 128) -> torch.Tensor:
    """C = A_fp8 @ B_fp4^T; B is (N, K/2) packed E2M1 with (N, K/32) E8M0 scales."""
    A = _act_dequant(a, a_s)
    B = mxfp4_decode(b, b_s)
    return (A @ B.T.to(A.device)).to(torch.get_default_dtype())


def sparse_attn(q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor,
                softmax_scale: float) -> torch.Tensor:
    """Attention of each query over its own gathered KV positions (-1 = none) plus a per-head sink logit that only
    enters the softmax denominator. q (b,m,h,d), kv (b,n,d), topk_idxs (b,m,k)."""
    b, m, h, d = q.shape
    idx = topk_idxs.long()
    valid = idx >= 0
    sel = kv[torch.arange(b, device=kv.device)[:, None, None], idx.clamp_min(0)].float()     # (b,m,k,d)
    s = torch.einsum("bmhd,bmkd->bmhk", q.float(), sel) * softmax_scale
    s = s.masked_fill(~valid[:, :, None, :], float("-inf"))
    sink = attn_sink.float().view(1, 1, h, 1).expand(b, m, h, 1)
    lse = torch.logsumexp(torch.cat([s, sink], -1), dim=-1, keepdim=True)
    p = torch.exp(s - lse)
    return torch.einsum("bmhk,bmkd->bmhd", p, sel).to(q.dtype)


def hc_split_sinkhorn(mixes: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, hc_mult: int = 4,
                      sinkhorn_iters: int = 20, eps: float = 1e-6):
    """Split the hyper-connection projection into pre / post / doubly-stochastic comb (Sinkhorn) coefficients."""
    hc = hc_mult
    m = mixes.float()
    sc, base = hc_scale.float(), hc_base.float()
    pre = torch.sigmoid(m[..., :hc] * sc[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * sc[1] + base[hc:2 * hc])
    comb = (m[..., 2 * hc:] * sc[2] + base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


__all__ = ["act_quant", "fp4_act_quant", "fp8_gemm", "fp4_gemm", "sparse_attn", "hc_split_sinkhorn", "fp4_unpack"]

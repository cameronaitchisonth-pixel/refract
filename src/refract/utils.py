"""Small shared helpers."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

import torch

log = logging.getLogger("refract")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[refract] %(message)s"))
    log.addHandler(_h)
    log.setLevel(os.environ.get("REFRACT_LOGLEVEL", "INFO"))


_DIGIT_SEG = re.compile(r"\.(\d+)(?=\.|$)")


def pattern_of(name: str) -> str:
    """Replace ModuleList indices with '*': 'mlp.experts.3.w2.weight' -> 'mlp.experts.*.w2.weight'."""
    return _DIGIT_SEG.sub(".*", name)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def hash_prompts(prompts: Iterable[str]) -> str:
    """Order-independent hash of a prompt collection."""
    hs = sorted(sha256_text(p) for p in prompts)
    return hashlib.sha256("\n".join(hs).encode()).hexdigest()


def batched(xs: list, n: int) -> Iterator[list]:
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


def first_tensor(x: Any) -> torch.Tensor | None:
    """Return the first tensor of a (possibly nested) module output."""
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)):
        for y in x:
            t = first_tensor(y)
            if t is not None:
                return t
        return None
    if hasattr(x, "to_tuple"):
        return first_tensor(x.to_tuple())
    if isinstance(x, dict):
        for y in x.values():
            t = first_tensor(y)
            if t is not None:
                return t
    return None


def replace_first_tensor(x: Any, new: torch.Tensor) -> Any:
    if isinstance(x, torch.Tensor):
        return new
    if isinstance(x, tuple):
        out = list(x)
        for i, y in enumerate(out):
            if isinstance(y, torch.Tensor):
                out[i] = new
                return tuple(out)
        return x
    if isinstance(x, list):
        x = list(x)
        for i, y in enumerate(x):
            if isinstance(y, torch.Tensor):
                x[i] = new
                return x
    return x


def orthonormal_rows(R: torch.Tensor, tol: float = 1e-6) -> torch.Tensor:
    """Orthonormalize the rows of R (k, H) in float64, dropping numerically dependent rows."""
    if R.ndim == 1:
        R = R[None]
    Q, Rr = torch.linalg.qr(R.double().T, mode="reduced")  # (H, k)
    keep = Rr.diagonal().abs() > tol * max(1.0, float(Rr.diagonal().abs().max()))
    Q = Q[:, keep]
    # Sign convention: keep each basis vector positively aligned with the input row it came from.
    signs = torch.sign((Q.T * R.double()[keep]).sum(-1))
    signs[signs == 0] = 1
    return (Q * signs).T.contiguous().float()


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def read_json(path: str | Path) -> Any:
    with open(path) as f:
        return json.load(f)


def _json_default(o: Any) -> Any:
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "__dataclass_fields__"):
        from dataclasses import asdict

        return asdict(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


@contextmanager
def hooks(handles: list):
    try:
        yield handles
    finally:
        for h in handles:
            h.remove()


def dtype_tolerance(dtype: torch.dtype) -> float:
    """Relative tolerance for structural tests run in a given compute dtype."""
    if dtype in (torch.float32, torch.float64):
        return 1e-3
    if dtype in (torch.bfloat16, torch.float16):
        return 5e-2
    return 0.2  # fp8 and other low-precision formats


def resolve_dtype(name: str | torch.dtype | None) -> torch.dtype | str:
    if name is None or name == "auto":
        return "auto"
    if isinstance(name, torch.dtype):
        return name
    return {"float32": torch.float32, "fp32": torch.float32, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
            "float16": torch.float16, "fp16": torch.float16}[name]

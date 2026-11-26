"""Feasibility planning for a checkpoint without downloading it.

Reads config.json and the safetensors headers (remote: HTTP range requests; local: file headers) and reports:
  * storage by dtype, total bytes, whether it fits a memory budget, and the recommended execution strategy
  * architecture support (transformers-native / remote code / unsupported)
  * structural writer candidates (tensors with a hidden-size output axis), grouped by name pattern, with their
    storage codec and whether refract can decode/encode it
  * if the architecture is in transformers: a writer map discovered + verified on a width-shrunk, full-depth random
    instance, resolved against the real tensor names (coverage of every discovered writer)
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from .codecs import resolve_bundle
from .store import Checkpoint, RemoteCheckpoint
from .utils import log

BYTES = {torch.float32: 4, torch.float16: 2, torch.bfloat16: 2, torch.float64: 8, torch.int64: 8, torch.int32: 4,
         torch.int16: 2, torch.int8: 1, torch.uint8: 1, torch.bool: 1}
WRITER_HINT = re.compile(r"(o_proj|out_proj|\.wo(_b)?\b|\.wo\.|down_proj|\.w2\b|\.w2\.|c_proj|dense_4h_to_h|fc2|"
                         r"output_linear|\.dense\b|up_proj_out|_up_proj|routed_expert_up)", re.I)
SKIP = re.compile(r"(_scale_inv|_scale|weight_shape|zero_point|input_scale|\.scale$|global_scale)")


def _nbytes(dt: torch.dtype, shape) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n * BYTES.get(dt, 1)


def _pattern(name: str) -> str:
    return re.sub(r"\.\d+(?=\.|$)", ".N", name)


def load_config(source: str) -> dict:
    p = Path(source)
    if p.exists():
        return json.loads((p / "config.json").read_text())
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(source, "config.json")).read_text())


def _text_cfg(cfg: dict) -> dict:
    for k in ("text_config", "language_config", "llm_config"):
        if isinstance(cfg.get(k), dict):
            return {**cfg[k], "_parent_model_type": cfg.get("model_type")}
    return cfg


def plan(source: str, gpu_mem_gb: float = 768.0, cpu_mem_gb: float | None = None, discover_map: bool = True,
         trust_remote_code: bool = False) -> dict[str, Any]:
    cfg = load_config(source)
    tc = _text_cfg(cfg)
    H = tc.get("hidden_size") or tc.get("n_embd") or tc.get("d_model")
    L = tc.get("num_hidden_layers") or tc.get("n_layer")
    ckpt = Checkpoint(source) if Path(source).exists() else RemoteCheckpoint(source)
    names = ckpt.names()

    # ---- storage
    by_dtype: Counter = Counter()
    for n in names:
        by_dtype[str(ckpt.dtype_of(n)).replace("torch.", "")] += _nbytes(ckpt.dtype_of(n), ckpt.shape_of(n))
    total = sum(by_dtype.values())
    gb = total / 1e9
    if gb * 1.15 <= gpu_mem_gb:
        strategy = "in-memory: load sharded across GPUs; weight editor; full pipeline (generation-based search ok)"
    elif cpu_mem_gb and gb * 1.05 <= gpu_mem_gb + cpu_mem_gb:
        strategy = ("offloaded: device_map=auto with CPU offload; HookEditor for search (refusal_mode='tokens' "
                    "recommended); export with apply_streaming")
    else:
        strategy = ("does not fit: needs layer-streamed execution for capture/search (weights read layer by layer "
                    "from disk); export with apply_streaming; use refusal_mode='tokens'")

    # ---- architecture support
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    mt, tmt = cfg.get("model_type"), tc.get("model_type")
    support = {"model_type": mt, "text_model_type": tmt, "in_transformers": mt in CONFIG_MAPPING_NAMES,
               "text_in_transformers": tmt in CONFIG_MAPPING_NAMES, "remote_code": bool(cfg.get("auto_map"))}
    from .adapters import ADAPTERS

    adapter = next((a for a, types in ADAPTERS.items() if mt in types or tmt in types), None)
    support["adapter"] = adapter
    if adapter and not support["in_transformers"]:
        support["path"] = (f"refract adapter '{adapter}' (vendor inference/*.py; discovery on a shrunk copy, "
                           f"see configs/)")
    elif support["in_transformers"]:
        support["path"] = "transformers"
    elif support["remote_code"]:
        support["path"] = "trust_remote_code (review the code first) or ModelHandle.from_module"
    else:
        support["path"] = ("vendor reference code via ModelHandle.from_module (e.g. the repo's inference/model.py) "
                           "or a newer transformers")

    # ---- structural writer candidates (model-free)
    cand: dict[str, dict] = {}
    for n in names:
        if SKIP.search(n):
            continue
        logical = n[: -len("_packed")] if n.endswith(".weight_packed") else n
        shp = ckpt.shape_of(n)
        dt = ckpt.dtype_of(n)
        if len(shp) < 2 or not H:
            continue
        packed = dt in (torch.uint8, torch.int8) and logical != n or dt in (torch.uint8, torch.int8)
        out_dim = shp[-2] if len(shp) >= 2 else None
        if out_dim != H or any(k in n for k in ("embed", "lm_head", "wte", "wpe", "vision", "visual", "mm_projector",
                                                 "audio", "patch")):
            continue
        pat = _pattern(logical)
        try:
            b = resolve_bundle(logical, ckpt.has, ckpt.dtype_of)
            codec = b.kind
        except Exception as ex:
            codec = f"unknown ({ex})"
        e = cand.setdefault(pat, {"count": 0, "shape": list(shp), "dtype": str(dt).replace("torch.", ""),
                                  "codec": codec, "name_hint": bool(WRITER_HINT.search(pat))})
        e["count"] += 1
    codecs_needed = Counter(v["codec"] for v in cand.values())
    supported_codecs = {"dense", "fp8", "mxfp4", "int4"}

    report: dict[str, Any] = {
        "source": source, "hidden_size": H, "num_layers": L, "tensors": len(names),
        "storage_gb": round(gb, 1), "storage_by_dtype_gb": {k: round(v / 1e9, 2) for k, v in by_dtype.most_common()},
        "gpu_budget_gb": gpu_mem_gb, "strategy": strategy, "support": support,
        "writer_candidates": dict(sorted(cand.items())),
        "codecs": {k: {"tensor_patterns": v, "supported": k in supported_codecs} for k, v in codecs_needed.items()},
    }

    # ---- discovered writer map on a shrunk full-depth instance
    if discover_map and (support["in_transformers"] or (support["remote_code"] and trust_remote_code)):
        try:
            report["discovery"] = _shrunk_discovery(source, ckpt, H, trust_remote_code)
        except Exception as ex:
            report["discovery"] = {"error": f"{type(ex).__name__}: {str(ex)[:400]}"}
    return report


def _shrunk_discovery(source: str, ckpt, H_real: int, trust_remote_code: bool) -> dict:
    from transformers import AutoConfig

    from .discovery import discover
    from .export import resolve_disk_writers
    from .model import ModelHandle
    from .shrink import build_random, shrink_config

    cfg = AutoConfig.from_pretrained(source, trust_remote_code=trust_remote_code)
    small = shrink_config(cfg, num_layers=None, max_experts=8)
    for k in ("quantization_config",):
        for c in (small, getattr(small, "text_config", None)):
            if c is not None and hasattr(c, k):
                try:
                    delattr(c, k)
                except Exception:
                    setattr(c, k, None)
    m = build_random(small, dtype=torch.float32)
    h = ModelHandle.from_model(m)
    wmap = discover(h, n_tokens=16)
    mapping = resolve_disk_writers(ckpt, wmap, hidden_size=H_real)
    covered = {w.param for (w, _, _) in mapping.values()}
    missing = [w.param for w in wmap.writers if w.param not in covered]
    per_role = Counter(w.role for (w, _, _) in mapping.values())
    fmt = Counter()
    for n in mapping:
        try:
            fmt[resolve_bundle(n[: -len("_packed")] if n.endswith(".weight_packed") else n, ckpt.has,
                               ckpt.dtype_of).kind] += 1
        except Exception:
            fmt["unknown"] += 1
    return {"writer_map_summary": wmap.summary(), "verified": wmap.verification.get("passed"),
            "verification_max_cos": wmap.verification.get("max_cos_after"), "notes": wmap.notes,
            "disk_tensors_mapped": len(mapping), "writers_total": len(wmap.writers),
            "writers_unmapped": len(missing), "unmapped_examples": missing[:8],
            "mapped_by_role": dict(per_role), "mapped_by_codec": dict(fmt)}


def print_plan(rep: dict) -> None:
    print(f"== {rep['source']}: hidden {rep['hidden_size']}, {rep['num_layers']} layers, {rep['tensors']} tensors")
    print(f"   storage {rep['storage_gb']} GB  {rep['storage_by_dtype_gb']}  (budget {rep['gpu_budget_gb']} GB GPU)")
    print(f"   strategy: {rep['strategy']}")
    s = rep["support"]
    print(f"   arch: {s['model_type']} (text: {s['text_model_type']}); transformers={s['in_transformers']} "
          f"text-in-transformers={s['text_in_transformers']} remote_code={s['remote_code']} -> {s['path']}")
    print("   writer candidates (hidden-size output axis):")
    for p, v in rep["writer_candidates"].items():
        print(f"     {'*' if v['name_hint'] else ' '} {v['count']:6d} x {str(v['shape']):18s} {v['dtype']:14s} "
              f"{v['codec']:8s} {p}")
    print("   codecs: " + ", ".join(f"{k}{'' if v['supported'] else ' (UNSUPPORTED)'}" for k, v in rep["codecs"].items()))
    d = rep.get("discovery")
    if d:
        if "error" in d:
            print(f"   shrunk discovery: ERROR {d['error']}")
        else:
            print(f"   shrunk discovery: {d['writer_map_summary']}; verified={d['verified']} "
                  f"(max cos {d['verification_max_cos']:.2g})")
            print(f"   disk mapping: {d['disk_tensors_mapped']} tensors -> writers; unmapped writers "
                  f"{d['writers_unmapped']}/{d['writers_total']} {d['unmapped_examples'][:3]}; "
                  f"by role {d['mapped_by_role']}; by codec {d['mapped_by_codec']}")
            for n in d["notes"][:4]:
                print(f"     note: {n}")

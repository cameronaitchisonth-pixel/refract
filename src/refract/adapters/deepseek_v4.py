"""DeepSeek-V4.x via the vendor's reference inference code (``inference/model.py`` of the HF repo).

transformers has no ``deepseek_v41`` architecture, so refract drives the reference implementation directly:

* ``load_reference(ref_dir)`` imports ``model.py`` (+ ``engram``, ``vision``, ``image_processor``) in isolation. The
  TileLang ``kernel.py`` is replaced by pure-PyTorch equivalents (``dsv4_kernels``) unless ``kernels="tilelang"``.
* ``tiny_handle(...)`` builds a width-shrunk, full-depth, dense fp32 copy with random weights. Discovery runs on it
  (exactly, on CPU); the writer map's names are the checkpoint's names, so it applies to the real model unchanged.
* ``load_handle(...)`` builds the real model in its native fp8 / fp4 layout and loads the HF checkpoint directly
  (no ``convert.py`` step, world size 1), placing blocks over several GPUs and the huge engram hash tables in
  memory-mapped CPU memory. Edit it with ``HookEditor`` (exact; no weight is touched) and export with
  ``apply_streaming`` on the checkpoint.

The reference forward has no attention mask, so the handle is ``pad_free`` (equal-length batches), and decoding uses
the reference KV caches (``generate_fn``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from ..model import ModelHandle
from ..utils import log

_AUX = ("engram", "image_processor", "vision")


# ----------------------------------------------------------------------------- import

def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_reference(ref_dir: str | Path, kernels: str = "torch"):
    """Import the reference ``model.py`` from ``ref_dir``. kernels: "torch" (portable) | "tilelang" (vendor GPU)."""
    ref = Path(ref_dir)
    for f in ("model.py", *(a + ".py" for a in _AUX)):
        if not (ref / f).exists():
            raise FileNotFoundError(f"{ref / f} missing (download inference/*.py from the model repo)")
    keys = ("kernel", *_AUX)
    saved = {k: sys.modules.get(k) for k in keys}
    try:
        if kernels == "tilelang":
            _load_file("kernel", ref / "kernel.py")
        else:
            from . import dsv4_kernels

            sys.modules["kernel"] = dsv4_kernels
        for a in _AUX:
            _load_file(a, ref / f"{a}.py")
        mod = _load_file(f"refract_dsv4_ref_{abs(hash(str(ref.resolve())))}", ref / "model.py")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return mod


def model_args(mod, config: str | Path | dict, **overrides):
    """``ModelArgs`` from the reference ``inference/config.json`` (field names are the JSON keys)."""
    cfg = json.loads(Path(config).read_text()) if not isinstance(config, dict) else dict(config)
    fields = {f.name for f in dataclasses.fields(mod.ModelArgs)}
    unknown = sorted(set(cfg) - fields)
    if unknown:
        log.info(f"deepseek_v4: ignoring config keys {unknown}")
    return mod.ModelArgs(**{k: v for k, v in {**cfg, **overrides}.items() if k in fields})


def shrink_args(mod, args, dim: int = 128, vocab_size: int | None = None, **overrides):
    """Width-shrunk, full-depth copy of ``args`` (same layer types, compress ratios, sharing, engram layers)."""
    n_heads, head_dim = 4, 64
    a = dataclasses.replace(
        args, dim=dim, moe_inter_dim=64, n_heads=n_heads, head_dim=head_dim, rope_head_dim=16, q_lora_rank=64,
        o_groups=2, o_lora_rank=32, n_routed_experts=min(args.n_routed_experts, 8),
        n_activated_experts=min(args.n_activated_experts, 2), n_shared_experts=1, window_size=8,
        index_n_heads=2, index_head_dim=32, index_topk=8,
        candidate_topk_blocks=4 if args.candidate_source_layer >= 0 else 0,
        candidate_block_size=2 if args.candidate_source_layer >= 0 else 0,
        engram_n_heads=min(args.engram_n_heads, 2) if args.engram_layer_ids else 0,
        engram_head_dim=32 if args.engram_layer_ids else 0,
        engram_vocab_size=50 if args.engram_layer_ids else 0,
        dspark_block_size=0, vision_n_layers=0, max_batch_size=4, max_seq_len=256,
        dtype="bf16", expert_dtype=None,
        vocab_size=vocab_size or args.vocab_size)
    if a.engram_layer_ids:
        layout = mod.EngramLayout.from_args(dataclasses.replace(a, engram_num_embeddings=(0,) * len(a.engram_layer_ids)))
        a = dataclasses.replace(a, engram_num_embeddings=tuple(sum(p for per in layer for p in per)
                                                               for layer in layout.primes))
    return dataclasses.replace(a, **overrides)


@contextlib.contextmanager
def _default_dtype(dt: torch.dtype):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dt)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


# ----------------------------------------------------------------------------- handle

class _Runner:
    """forward / generate functions over the reference Transformer, outside its @inference_mode."""

    def __init__(self, mod, model: nn.Module, dtype: torch.dtype):
        self.mod, self.model, self.dtype = mod, model, dtype
        self.full = False
        model.temperature = 0.0                                    # sample() -> argmax
        model.head.register_forward_pre_hook(self._head_pre, with_kwargs=True)

    def _head_pre(self, m, args, kwargs):
        if self.full:
            kwargs = {**kwargs, "full_logits": True}
        return args, kwargs

    def _fwd(self, ids: torch.Tensor, start_pos: int, full: bool):
        self.full = full
        try:
            with _default_dtype(self.dtype):
                return type(self.model).forward.__wrapped__(self.model, ids, start_pos)
        finally:
            self.full = False

    def forward(self, model, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError("the reference model has no attention mask: batches must be unpadded (pad_free)")
        _, logits, _ = self._fwd(input_ids, 0, full=True)
        return logits

    @torch.no_grad()
    def generate(self, model, input_ids: torch.Tensor, n: int, eos: int | None) -> torch.Tensor:
        """Greedy decoding with the reference KV caches (prefill at start_pos 0, then one token per step)."""
        T = input_ids.shape[1]
        n = min(n, model.max_seq_len - T)
        nxt, _, _ = self._fwd(input_ids, 0, full=False)
        out = [nxt]
        done = nxt == eos if eos is not None else torch.zeros_like(nxt, dtype=torch.bool)
        for i in range(1, n):
            if bool(done.all()):
                break
            nxt, _, _ = self._fwd(nxt[:, None], T + i - 1, full=False)
            out.append(nxt)
            if eos is not None:
                done |= nxt == eos
        return torch.stack(out, 1)


def _handle(mod, model, tokenizer, dtype, name: str) -> ModelHandle:
    run = _Runner(mod, model, dtype)
    h = ModelHandle.from_module(model, tokenizer, layers="layers", hidden_size=model.embed.dim, embed="embed",
                                lm_head="head", forward=run.forward, model_type=name, pad_free=True,
                                generate_fn=run.generate)
    h.name = name
    h._runner = run                                                  # keep alive
    return h


def _init_random(model: nn.Module, seed: int = 0) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            leaf = n.rsplit(".", 1)[-1]
            if "norm" in n and leaf == "weight":
                p.copy_(1 + 0.2 * torch.randn(p.shape, generator=g))
            elif leaf in ("bias", "bias_vl") or n.endswith("hc_attn_base") or n.endswith("hc_ffn_base"):
                p.zero_()
            elif n.endswith("_scale") or leaf == "scale":
                p.copy_(torch.ones(p.shape))
            elif leaf in ("q_weight", "k_weight"):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
            elif leaf == "attn_sink":
                p.copy_(torch.randn(p.shape, generator=g))
            else:
                fan = p.shape[-1] if p.ndim >= 2 else 1
                p.copy_((torch.randn(p.shape, generator=g) / fan ** 0.5).to(p.dtype))


def tiny_handle(ref_dir: str | Path, tokenizer, config: str | Path | dict | None = None, seed: int = 0,
                **shrink) -> ModelHandle:
    """Width-shrunk, full-depth, dense fp32 reference model with random weights (for discovery)."""
    mod = load_reference(ref_dir, kernels="torch")
    args = model_args(mod, config or Path(ref_dir) / "config.json")
    a = shrink_args(mod, args, vocab_size=len(tokenizer), **shrink)
    torch.manual_seed(seed)
    with _default_dtype(torch.float32), torch.device("cpu"):
        model = mod.Transformer(a, tokenizer if a.engram_layer_ids else None)
    for p in model.parameters():                                  # dense fp32 (keep the fp8 engram tables)
        if p.dtype in (torch.bfloat16, torch.float16):
            p.data = p.data.float()
    for name, b in model.named_buffers():
        if b.dtype in (torch.bfloat16, torch.float16):
            model.get_buffer(name).data = b.float()
    _init_random(model, seed)
    for m in model.modules():
        if type(m).__name__ == "ParallelEngramEmbedding":       # reference casts lookups to bf16
            m.register_forward_hook(lambda mod_, a_, out: out.float())
    model.eval()
    h = _handle(mod, model, tokenizer, torch.float32, "deepseek_v4_tiny")
    h.ref_args = a
    return h


# ----------------------------------------------------------------------------- real checkpoint

def _st_tensor_mmap(path: Path, name: str) -> torch.Tensor:
    """A tensor from a safetensors file as a zero-copy memory map (for 100 GB engram tables)."""
    import numpy as np

    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    info = header[name]
    s, e = info["data_offsets"]
    from ..store import _st_dtype

    dt = _st_dtype(info["dtype"])
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n + s, shape=(e - s,))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                         # read-only buffer: refract never writes it
        return torch.frombuffer(raw, dtype=torch.uint8).view(dt).reshape(info["shape"])


def _move_hook(device: torch.device):
    def pre(m, args, kwargs):
        mv = lambda t: t.to(device) if isinstance(t, torch.Tensor) and t.device != device else t
        return tuple(mv(a) for a in args), {k: mv(v) for k, v in kwargs.items()}
    return pre


def plan_devices(model: nn.Module, devices: Sequence[str], cpu_modules: Sequence[str] = ()) -> dict[str, str]:
    """Assign embed / blocks / norm / head to devices, balancing parameter bytes (CPU-resident modules excluded)."""
    nb = lambda t: t.numel() * t.element_size()
    sizes = []
    for i, blk in enumerate(model.layers):
        sizes.append(sum(nb(p) for n, p in blk.named_parameters()
                         if not any(f"layers.{i}.{n}".startswith(c + ".") for c in cpu_modules)))
    emb = nb(model.embed.weight)
    per = (sum(sizes) + 2 * emb) / len(devices)
    plan, acc, d = {"embed": devices[0]}, emb, 0
    for i, sz in enumerate(sizes):
        if acc + sz / 2 > per * (d + 1) and d < len(devices) - 1:
            d += 1
        plan[f"layers.{i}"] = devices[d]
        acc += sz
    plan["norm"] = plan["head"] = devices[-1]
    return plan


def _device_of(name: str, plan: dict[str, str], cpu_modules: Sequence[str]) -> torch.device:
    if any(name.startswith(c + ".") for c in cpu_modules):
        return torch.device("cpu")
    parts = name.split(".")
    key = ".".join(parts[:2]) if parts[0] == "layers" else parts[0]
    return torch.device(plan.get(key, plan["embed"]))


def load_handle(ref_dir: str | Path, ckpt_dir: str | Path, devices: Sequence[str] = ("cuda:0",),
                config: str | Path | dict | None = None, kernels: str = "torch", max_batch_size: int = 16,
                max_seq_len: int = 4096, engram_on_cpu: bool = True, vision: bool = False) -> ModelHandle:
    """The real model from an HF checkpoint dir (native fp8 / fp4 storage), spread over ``devices``."""
    from transformers import AutoTokenizer

    ref, ck = Path(ref_dir), Path(ckpt_dir)
    mod = load_reference(ref, kernels=kernels)
    args = model_args(mod, config or ref / "config.json", max_batch_size=max_batch_size, max_seq_len=max_seq_len,
                      dspark_block_size=0, **({} if vision else {"vision_n_layers": 0}))
    tok = AutoTokenizer.from_pretrained(ck)
    with _default_dtype(torch.bfloat16), torch.device("meta"):
        skeleton = mod.Transformer(args, None)
    cpu_mods = [f"layers.{i}.engram.embed" for i in args.engram_layer_ids] if engram_on_cpu else []
    plan = plan_devices(skeleton, list(devices), cpu_mods)
    del skeleton
    # Build on CPU (allocation is lazy: untouched pages cost nothing) with 1-row engram tables, then fill every
    # parameter from the checkpoint on its device; the 100 GB engram tables become read-only memory maps.
    real_rows = tuple(args.engram_num_embeddings)
    small = dataclasses.replace(args, engram_num_embeddings=(1,) * len(real_rows)) if real_rows else args
    with _default_dtype(torch.bfloat16), torch.device("cpu"):
        model = mod.Transformer(small, tok if args.engram_layer_ids else None)
    model.eval()
    params = dict(model.named_parameters())
    wm = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
    missing = [n for n in params if n not in wm]
    if missing:
        raise KeyError(f"{len(missing)} parameters not in the checkpoint, e.g. {missing[:5]}")
    wo_a = {n for n in params if n.endswith("wo_a.weight")}
    need = sorted(set(params) | {n.replace(".weight", ".scale") for n in wo_a})
    by_file: dict[str, list[str]] = {}
    for n in need:
        by_file.setdefault(wm[n], []).append(n)
    from safetensors import safe_open

    from ..codecs import fp8_block_decode

    fp4 = getattr(torch, "float4_e2m1fn_x2", None)
    held: dict[str, torch.Tensor] = {}
    for fi, (fname, names) in enumerate(sorted(by_file.items())):
        with safe_open(ck / fname, "pt") as f:
            for n in names:
                dev = _device_of(n, plan, cpu_mods)
                if dev.type == "cpu" and any(n.startswith(c + ".") for c in cpu_mods):
                    t = _st_tensor_mmap(ck / fname, n)
                else:
                    t = f.get_tensor(n)
                if n in wo_a or n.replace(".scale", ".weight") in wo_a:
                    held[n] = t                          # convert.py: wo_a is dequantised to bf16
                    continue
                p = params[n]
                if t.dtype == torch.int8 and fp4 is not None and p.dtype == fp4:
                    t = t.view(fp4)
                is_table = ".engram.embed." in n
                if t.dtype != p.dtype or (tuple(t.shape) != tuple(p.shape) and not is_table):
                    raise ValueError(f"{n}: checkpoint {t.dtype}{tuple(t.shape)} != model {p.dtype}{tuple(p.shape)}")
                p.data = t if t.device == dev else t.to(dev)
        log.info(f"deepseek_v4: loaded {fname} ({fi + 1}/{len(by_file)})")
    for n in wo_a:
        params[n].data = fp8_block_decode(held.pop(n), held.pop(n.replace(".weight", ".scale"))).to(
            torch.bfloat16).to(_device_of(n, plan, cpu_mods))
    for i, rows in zip(args.engram_layer_ids, real_rows):      # real table sizes for the lookup's bounds check
        emb = model.layers[i].engram.embed
        emb.num_embeddings = emb.part_num_embeddings = emb.vocab_end_idx = int(emb.weight.shape[0])
        assert emb.num_embeddings >= rows
    for m in model.modules():                                   # `linear()` reads weight.scale
        if isinstance(getattr(m, "scale", None), nn.Parameter) and isinstance(getattr(m, "weight", None), nn.Parameter):
            m.weight.scale = m.scale
    # buffers + device-moving hooks
    for name, sub in [("embed", model.embed), ("norm", model.norm), ("head", model.head)]:
        sub.to(plan[name])
    if model.engram_hash is not None:
        model.engram_hash.to(plan["embed"])
    for i, blk in enumerate(model.layers):
        d = torch.device(plan[f"layers.{i}"])
        for bn, b in blk.named_buffers():
            owner = blk.get_submodule(bn.rsplit(".", 1)[0]) if "." in bn else blk
            owner._buffers[bn.rsplit(".", 1)[-1]] = b.to(d)
        blk.register_forward_pre_hook(_move_hook(d), with_kwargs=True)
        if getattr(blk, "engram", None) is not None:
            blk.engram.register_forward_pre_hook(_move_hook(d), with_kwargs=True)
            if engram_on_cpu:
                blk.engram.embed.register_forward_pre_hook(_move_hook(torch.device("cpu")), with_kwargs=True)
                blk.engram.embed.register_forward_hook(lambda m, a, out, d=d: out.to(d))
        blk.attn.register_forward_pre_hook(_shared_state_hook(mod, d))
    model.norm.register_forward_pre_hook(_move_hook(torch.device(plan["norm"])), with_kwargs=True)
    model.head.register_forward_pre_hook(_move_hook(torch.device(plan["head"])), with_kwargs=True)
    h = _handle(mod, model, tok, torch.bfloat16, "deepseek_v4")
    h.ref_args = args
    h.device_plan = plan
    return h


def _shared_state_hook(mod, device: torch.device):
    """Layers read compressed KV / index keys / top-k indices published by an earlier (source) layer that may live on
    another GPU: move them before each attention call."""
    def pre(m, args):
        st = mod.shared_attn
        for k in ("compress_kv", "index_k", "topk_idxs", "candidates"):
            v = getattr(st, k, None)
            if isinstance(v, torch.Tensor) and v.device != device:
                setattr(st, k, v.to(device))
    return pre

"""Tensor stores: uniform float32 get/update access to weights, in memory or in safetensors checkpoints."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable, Iterator

import torch
from torch import nn

from .codecs import Bundle, decode, encode, resolve_bundle
from .utils import log

# Max elements decoded to float32 at once when editing a tensor along its expert axis.
CHUNK_ELEMS = 1 << 27


class ParamStore:
    """In-memory model parameters with lazy backups (for repeated apply/restore during search)."""

    def __init__(self, model: nn.Module, backup_device: str | torch.device = "cpu"):
        self.model = model
        self.params: dict[str, nn.Parameter] = dict(model.named_parameters())
        self.buffers: dict[str, torch.Tensor] = dict(model.named_buffers())
        self.backup_device = torch.device(backup_device)
        self._backup: dict[str, torch.Tensor] = {}

    # raw access -------------------------------------------------------------
    def has(self, name: str) -> bool:
        return name in self.params or name in self.buffers

    def raw(self, name: str) -> torch.Tensor:
        return self.params[name].data if name in self.params else self.buffers[name]

    def bundle(self, name: str) -> Bundle:
        return resolve_bundle(name, self.has, lambda n: self.raw(n).dtype)

    def shape(self, name: str) -> tuple[int, ...]:
        b = self.bundle(name)
        if b.kind == "int4":
            return tuple(int(x) for x in self.raw(b.names["shape"]).tolist())
        return tuple(self.raw(b.names["w"]).shape)

    def device(self, name: str) -> torch.device:
        return self.raw(self.bundle(name).names["w"]).device

    # float access -----------------------------------------------------------
    def get(self, name: str) -> torch.Tensor:
        return decode(self.bundle(name), self.raw)

    def set(self, name: str, W: torch.Tensor) -> None:
        b = self.bundle(name)
        self._ensure_backup(b)
        for n, t in encode(b, W, self.raw).items():
            self.raw(n).copy_(t.to(self.raw(n).device))

    def update(self, name: str, fn: Callable[[torch.Tensor, slice | None], torch.Tensor], chunk_axis: int | None) -> None:
        """Apply ``fn(W_float, slice)`` to a weight, chunked along ``chunk_axis`` (the expert axis) if given.

        Chunking is only done for dense/fp8 bundles with a leading expert axis whose scale shares that axis.
        """
        b = self.bundle(name)
        w = self.raw(b.names["w"])
        if chunk_axis is None or w.numel() <= CHUNK_ELEMS or b.kind == "int4":
            self.set(name, fn(self.get(name), None))
            return
        self._ensure_backup(b)
        E = w.shape[chunk_axis]
        per = max(1, CHUNK_ELEMS // max(1, w.numel() // E))
        for s in range(0, E, per):
            sl = slice(s, min(E, s + per))
            idx = (slice(None),) * chunk_axis + (sl,)
            sub = {k: (self.raw(v)[idx] if self.raw(v).ndim > chunk_axis and self.raw(v).shape[chunk_axis] == E else self.raw(v))
                   for k, v in b.names.items()}
            subb = Bundle(b.kind, {k: k for k in b.names})
            Wf = decode(subb, lambda k: sub[k])
            for k, t in encode(subb, fn(Wf, sl), lambda k: sub[k]).items():
                target = self.raw(b.names[k])
                if target.ndim > chunk_axis and target.shape[chunk_axis] == E:
                    target[idx].copy_(t.to(target.device))
                else:
                    target.copy_(t.to(target.device))

    # backups ----------------------------------------------------------------
    def _ensure_backup(self, b: Bundle) -> None:
        for n in b.names.values():
            if n not in self._backup:
                self._backup[n] = self.raw(n).detach().to(self.backup_device, copy=True)

    def restore(self) -> None:
        with torch.no_grad():
            for n, t in self._backup.items():
                self.raw(n).copy_(t.to(self.raw(n).device))

    def drop_backups(self) -> None:
        self._backup.clear()

    @property
    def dirty(self) -> bool:
        return bool(self._backup)


def untie_embeddings(model: nn.Module) -> bool:
    """If input and output embeddings share storage, give the LM head its own copy. Returns True if untied."""
    inp, out = model.get_input_embeddings(), model.get_output_embeddings()
    if out is None or inp is None or out.weight is not inp.weight and out.weight.data_ptr() != inp.weight.data_ptr():
        return False
    out.weight = nn.Parameter(inp.weight.detach().clone(), requires_grad=False)
    for cfg in {id(model.config): model.config, id(_tc(model.config)): _tc(model.config)}.values():
        cfg.tie_word_embeddings = False
    if hasattr(model, "_tied_weights_keys"):
        try:
            model._tied_weights_keys = {} if isinstance(model._tied_weights_keys, dict) else []
        except Exception:
            pass
    log.info("untied input/output embeddings (embedding edits would otherwise change the LM head)")
    return True


def _tc(cfg):
    try:
        return cfg.get_text_config()
    except Exception:
        return cfg


# ----------------------------------------------------------------------------- safetensors checkpoints

class Checkpoint:
    """Read-only view of a (possibly sharded) safetensors checkpoint directory."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        idx = self.path / "model.safetensors.index.json"
        if idx.exists():
            self.weight_map: dict[str, str] = json.loads(idx.read_text())["weight_map"]
        else:
            files = sorted(self.path.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(f"no safetensors in {self.path}")
            from safetensors import safe_open

            self.weight_map = {}
            for f in files:
                with safe_open(f, "pt") as sf:
                    for k in sf.keys():
                        self.weight_map[k] = f.name
        self._meta: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {}

    def names(self) -> list[str]:
        return list(self.weight_map)

    def shards(self) -> list[str]:
        return sorted(set(self.weight_map.values()))

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str, device: str = "cpu") -> torch.Tensor:
        from safetensors import safe_open

        with safe_open(self.path / self.weight_map[name], "pt", device=device) as f:
            return f.get_tensor(name)

    def dtype_of(self, name: str) -> torch.dtype:
        if name not in self._meta:
            from safetensors import safe_open

            with safe_open(self.path / self.weight_map[name], "pt") as f:
                sl = f.get_slice(name)
                dt = _st_dtype(sl.get_dtype())
                self._meta[name] = (dt, tuple(sl.get_shape()))
        return self._meta[name][0]

    def shape_of(self, name: str) -> tuple[int, ...]:
        self.dtype_of(name)
        return self._meta[name][1]

    def iter_shard(self, shard: str, device: str = "cpu") -> Iterator[tuple[str, torch.Tensor]]:
        from safetensors import safe_open

        with safe_open(self.path / shard, "pt", device=device) as f:
            for k in f.keys():
                yield k, f.get_tensor(k)

    def shard_metadata(self, shard: str) -> dict | None:
        from safetensors import safe_open

        with safe_open(self.path / shard, "pt") as f:
            return f.metadata()


def _st_dtype(s: str) -> torch.dtype:
    return {
        "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "F64": torch.float64,
        "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
        "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
        **({"F8_E8M0": torch.float8_e8m0fnu} if hasattr(torch, "float8_e8m0fnu") else {}),
        "U16": torch.uint16 if hasattr(torch, "uint16") else torch.int16,
        "U32": torch.uint32 if hasattr(torch, "uint32") else torch.int32,
    }.get(s, torch.float32)


class RemoteCheckpoint:
    """Names, dtypes and shapes of a Hub checkpoint from its safetensors headers only (HTTP range requests,
    a few KB per shard); no weights are downloaded."""

    def __init__(self, repo_id: str, revision: str | None = None):
        from huggingface_hub import get_safetensors_metadata

        md = get_safetensors_metadata(repo_id, revision=revision)
        self.repo_id = repo_id
        self.weight_map: dict[str, str] = {}
        self._meta: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {}
        self.raw_dtype: dict[str, str] = {}
        for fname, fm in md.files_metadata.items():
            for n, ti in fm.tensors.items():
                self.weight_map[n] = fname
                self._meta[n] = (_st_dtype(ti.dtype), tuple(ti.shape))
                self.raw_dtype[n] = ti.dtype

    def names(self) -> list[str]:
        return list(self.weight_map)

    def shards(self) -> list[str]:
        return sorted(set(self.weight_map.values()))

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def dtype_of(self, name: str) -> torch.dtype:
        return self._meta[name][0]

    def shape_of(self, name: str) -> tuple[int, ...]:
        return self._meta[name][1]

    def get(self, name: str, device: str = "cpu"):
        raise RuntimeError("RemoteCheckpoint holds metadata only")


def copy_aux_files(src: Path, dst: Path) -> None:
    """Copy everything except weight shards (config, tokenizer, generation config, chat templates...)."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy2(f, dst / f.name)

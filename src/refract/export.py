"""Exporters: merged weights, recipes (spec + writer map), streamed checkpoint edits, PEFT LoRA adapters.

Abliteration without norm preservation is exactly low-rank: W' = W + B A with B = -lam R'^T (H x k) and
A = R' W (k x in). ``export_lora`` writes that as a standard PEFT adapter, so an edit can be served on top of an
unmodified (e.g. natively FP8 / INT4) base, toggled, or scaled, and never suffers re-quantization error.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from safetensors.torch import save_file

from .codecs import decode, encode, resolve_bundle
from .edit import EditSpec, Editor, project_out, project_writer
from .store import Checkpoint, copy_aux_files
from .utils import log, orthonormal_rows, write_json
from .wmap import Writer, WriterMap


# ----------------------------------------------------------------------------- recipes

def save_recipe(path: str | Path, spec: EditSpec, wmap: WriterMap, extra: dict | None = None) -> None:
    path = Path(path)
    spec.save(path)
    wmap.save(path / "writer_map.json")
    if extra:
        write_json(path / "recipe_meta.json", extra)


def load_recipe(path: str | Path) -> tuple[EditSpec, WriterMap]:
    path = Path(path)
    return EditSpec.load(path), WriterMap.load(path / "writer_map.json")


def save_merged(handle, out_dir: str | Path, spec: EditSpec | None = None, wmap: WriterMap | None = None,
                card: dict | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    handle.model.save_pretrained(out, safe_serialization=True)
    if handle.tokenizer is not None:
        handle.tokenizer.save_pretrained(out)
    if spec is not None and wmap is not None:
        save_recipe(out / "refract_recipe", spec, wmap)
    if card is not None:
        write_json(out / "refract_card.json", card)
    log.info(f"saved merged model to {out}")


# ----------------------------------------------------------------------------- disk name resolution

def _conversion_rules(model_type: str):
    """(renames, converters) from transformers' checkpoint conversion mapping, if available."""
    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping

        rules = get_checkpoint_conversion_mapping(model_type) or []
    except Exception:
        return [], []
    renames, convs = [], []
    for r in rules:
        src = getattr(r, "source_patterns", None) or []
        tgt = getattr(r, "target_patterns", None) or []
        ops = [type(o).__name__ for o in (getattr(r, "operations", None) or [])]
        if type(r).__name__ == "WeightRenaming":
            for s, t in zip(src, tgt * len(src) if len(tgt) == 1 else tgt):
                renames.append((s, t))
        elif type(r).__name__ == "WeightConverter" and len(tgt) == 1:
            convs.append((src, tgt[0], ops))
    return renames, convs


def resolve_disk_writers(ckpt: Checkpoint, wmap: WriterMap, extra_renames: list[tuple[str, str]] | None = None,
                         hidden_size: int | None = None) -> dict[str, tuple[Writer, int, int | None]]:
    """Map on-disk tensor names -> (writer, axis on disk, expert index or None)."""
    if wmap.conversions:
        renames, convs = [], []
        for r in wmap.conversions:
            if r["kind"] == "rename":
                tg = r["targets"] * len(r["sources"]) if len(r["targets"]) == 1 else r["targets"]
                renames += list(zip(r["sources"], tg))
            elif len(r["targets"]) == 1:
                convs.append((r["sources"], r["targets"][0], r["ops"]))
    else:
        renames, convs = _conversion_rules(wmap.model_type)
    renames = list(extra_renames or []) + renames
    by_param = {w.param: w for w in wmap.writers}
    by_suffix: dict[tuple[int, str], Writer] = {}
    for w in wmap.writers:
        m = re.search(r"\.(\d+)\.(.+)$", w.param[len(wmap.layers_path):]) if w.param.startswith(wmap.layers_path) else None
        if m:
            by_suffix[(int(m.group(1)), m.group(2))] = w
    H = hidden_size or wmap.hidden_size
    same_scale = hidden_size is None or hidden_size == wmap.hidden_size
    out: dict[str, tuple[Writer, int, int | None]] = {}
    for n in ckpt.names():
        if n.endswith(("_scale_inv", "_scale", "weight_shape", "weight_zero_point", "input_scale")):
            continue
        logical = n[: -len("_packed")] if n.endswith(".weight_packed") else n
        if logical.endswith(".weight_packed"):
            logical = logical[: -len("_packed")]
        cands = [logical]
        x = logical
        for s, t in renames:
            try:
                x = re.sub(s, t, x)
            except re.error:
                x = x.replace(s, t)
        cands.append(x)
        eidx = None
        for srcs, tgt, ops in convs:
            for sp in srcs:
                # patterns come as globs ('.experts.*.w2.weight') or regex-escaped ('\\.experts.*.w2.weight')
                rx = re.escape(sp.replace("\\.", ".")).replace(r"\*", r"(\d+)")
                m = re.search(rx, x)
                if m and m.groups():
                    cands.append(x[: m.start()] + tgt + x[m.end():])
                    eidx = int(m.group(1))
        w = None
        for c in cands:
            w = by_param.get(c) or by_param.get(c[: -len(".weight")] if c.endswith(".weight") else c + ".weight")
            if w:
                break
        if w is None:
            for c in cands:
                m = re.search(r"layers\.(\d+)\.(.+)$", c)
                if m:
                    w = by_suffix.get((int(m.group(1)), m.group(2)))
                    if w is None and m.group(2).endswith(".weight"):
                        w = by_suffix.get((int(m.group(1)), m.group(2)[: -len(".weight")]))
                    if w:
                        break
        if w is None:
            if wmap.embed and n.split(".")[-2:] == wmap.embed.split(".")[-2:] and any(
                    x.role == "embed" and x.param == wmap.embed for x in wmap.writers):
                w = next(x for x in wmap.writers if x.param == wmap.embed)
            else:
                continue
        shp = ckpt.shape_of(n)
        if n.endswith(".weight_packed"):
            sn = n[: -len("_packed")] + "_shape"
            try:
                shp = tuple(int(v) for v in ckpt.get(sn).tolist())
            except Exception:
                shp = tuple(shp[:-1]) + (shp[-1] * 2,)       # mxfp4: two values per byte along the last dim
        axis = w.axis
        if w.expert_axis is not None and eidx is not None:
            axis = w.axis - (1 if w.expert_axis < w.axis else 0)
            eidx_use = eidx
        else:
            eidx_use = None
        if same_scale and w.shape is not None and tuple(shp) == tuple(reversed(w.shape)) and len(shp) == 2 and eidx_use is None and tuple(shp) != tuple(w.shape):
            axis = 1 - axis
        if w.hblock is not None:
            # slice writer: the axis holds several hidden-size blocks; keep the discovered axis, check the size
            if axis >= len(shp) or shp[axis] % H or shp[axis] // H <= w.hblock:
                if w.shape is not None and len(w.shape) == len(shp) and tuple(shp) != tuple(w.shape) and same_scale:
                    raise ValueError(f"slice writer {w.param}: on-disk shape {shp} != in-memory {tuple(w.shape)}")
                hs = [a for a, s in enumerate(shp) if s % H == 0 and s // H > w.hblock and s != H]
                if len(hs) != 1:
                    raise ValueError(f"cannot determine output axis of slice writer {n} with shape {shp}")
                axis = hs[0]
        elif axis >= len(shp) or shp[axis] != H:
            hs = [a for a, s in enumerate(shp) if s == H]
            if len(hs) != 1:
                raise ValueError(f"cannot determine output axis of {n} with shape {shp}")
            axis = hs[0]
        out[n] = (w, axis, eidx_use)
    return out


# ----------------------------------------------------------------------------- streamed apply

def _postnorm_gain_from_disk(ckpt: Checkpoint, wmap: WriterMap, module: str) -> tuple[str, torch.Tensor]:
    info = wmap.postnorms.get(module, {})
    if info.get("has_weight") is False:
        return info.get("kind", "rms"), torch.full((wmap.hidden_size,), float(info.get("const_gain", 1.0)))
    off = info.get("weight_offset")
    name = module + ".weight"
    if off is None or not ckpt.has(name):
        cands = [n for n in ckpt.names() if n.endswith(name.split(wmap.layers_path)[-1])]
        if off is None or not cands:
            raise ValueError(f"cannot recover post-norm gain for {module} from disk (offset={off})")
        name = cands[0]
    return info.get("kind", "rms"), ckpt.get(name).float() + float(off)


def apply_streaming(src: str | Path, dst: str | Path, wmap: WriterMap, spec: EditSpec,
                    device: str | None = None, extra_renames: list[tuple[str, str]] | None = None) -> dict:
    """Edit a safetensors checkpoint shard by shard without loading the model. Handles bf16/fp16/fp32, block-FP8
    and (experimental) compressed-tensors INT4 storage, per-expert or fused expert layouts."""
    src, dst = Path(src), Path(dst)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Checkpoint(src)
    copy_aux_files(src, dst)
    mapping = resolve_disk_writers(ckpt, wmap, extra_renames)
    covered = {w.param for (w, _, _) in mapping.values()}
    missing = [w.param for w in wmap.writers if w.param not in covered and _nonzero(spec.strength(w))]
    if missing:
        raise ValueError(f"{len(missing)} writers not found on disk, e.g. {missing[:5]}; pass extra_renames")
    gains: dict[str, torch.Tensor] = {}

    def basis(w: Writer) -> torch.Tensor:
        from .edit import transform_basis

        aff = None
        if w.postnorm is not None:
            if w.postnorm not in gains:
                gains[w.postnorm] = _postnorm_gain_from_disk(ckpt, wmap, w.postnorm)
            kind, g = gains[w.postnorm]
            aff = {"kind": kind, "gain": g}
        return transform_basis(spec.basis(w.layer + 1), w, aff)

    weight_map = dict(ckpt.weight_map)
    pending: dict[str, torch.Tensor] = {}
    edited = 0
    embed_written = None
    for shard in ckpt.shards():
        tensors = dict(ckpt.iter_shard(shard))
        for n in list(tensors):
            if n not in mapping:
                continue
            w, axis, eidx = mapping[n]
            lam = spec.strength(w)
            if isinstance(lam, torch.Tensor):
                lam = lam if eidx is None else float(lam[eidx])
            if not _nonzero(lam):
                continue
            b = resolve_bundle(n[: -len("_packed")] if n.endswith(".weight_packed") else n, ckpt.has, ckpt.dtype_of)
            get = lambda k: tensors[k] if k in tensors else ckpt.get(k)
            if w.role == "embed" and w.param == wmap.embed and wmap.tied and embed_written is None:
                embed_written = (shard, tensors[n].clone())
            W = decode(b, get).to(device)
            ex_axis = w.expert_axis if eidx is None else None
            W2 = project_writer(W, w, basis(w).to(device), lam, spec.norm_preserve and not w.is_bias, axis=axis,
                                expert_axis=ex_axis).cpu()
            for k, t in encode(b, W2, get).items():
                if k in tensors:
                    tensors[k] = t.contiguous()
                else:
                    pending[k] = t.contiguous()
            edited += 1
        if embed_written is not None and embed_written[0] == shard and "lm_head.weight" not in weight_map:
            tensors["lm_head.weight"] = embed_written[1]
            weight_map["lm_head.weight"] = shard
        save_file(tensors, dst / shard, metadata=ckpt.shard_metadata(shard) or {"format": "pt"})
        log.info(f"wrote {shard} ({edited} tensors edited so far)")
    # tensors whose companion (e.g. a scale) lived in a different shard
    for shard in {weight_map[k] for k in pending}:
        tensors = dict(Checkpoint(dst).iter_shard(shard)) if (dst / shard).exists() else {}
        for k in [k for k in pending if weight_map[k] == shard]:
            tensors[k] = pending.pop(k)
        save_file(tensors, dst / shard, metadata={"format": "pt"})
    if (src / "model.safetensors.index.json").exists() or embed_written is not None:
        idx = json.loads((src / "model.safetensors.index.json").read_text()) if (src / "model.safetensors.index.json").exists() else {"metadata": {}}
        idx["weight_map"] = weight_map
        if len(set(weight_map.values())) > 1 or (src / "model.safetensors.index.json").exists():
            (dst / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))
    if embed_written is not None:
        cfgp = dst / "config.json"
        cfg = json.loads(cfgp.read_text())
        cfg["tie_word_embeddings"] = False
        for sub in ("text_config", "language_config"):
            if isinstance(cfg.get(sub), dict):
                cfg[sub]["tie_word_embeddings"] = False
        cfgp.write_text(json.dumps(cfg, indent=2))
    save_recipe(dst / "refract_recipe", spec, wmap)
    return {"edited_tensors": edited, "untied": embed_written is not None}


def _nonzero(lam) -> bool:
    if isinstance(lam, torch.Tensor):
        return bool((lam != 0).any())
    return lam != 0


# ----------------------------------------------------------------------------- LoRA

@torch.no_grad()
def export_lora(model, wmap: WriterMap, spec: EditSpec, out_dir: str | Path, base_model_name: str = "") -> dict:
    """Write a PEFT LoRA adapter equivalent to ``spec`` for all Linear writers. ``model`` must be unedited."""
    if spec.norm_preserve:
        raise ValueError("norm-preserving edits are not low-rank; export merged weights or use norm_preserve=False")
    from torch import nn

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ed = Editor(model, wmap, untie=False)
    mods = dict(model.named_modules())
    tensors: dict[str, torch.Tensor] = {}
    targets, skipped = [], []
    r = spec.k
    for w in wmap.writers:
        lam = spec.strength(w)
        if not _nonzero(lam):
            continue
        mod_name = w.param.rsplit(".", 1)[0]
        mod = mods.get(mod_name)
        if (not isinstance(mod, nn.Linear) or w.is_bias or w.axis != 0 or isinstance(lam, torch.Tensor)
                or not w.param.endswith(".weight")):
            skipped.append(w.param)
            continue
        if mod_name in targets:
            skipped.append(w.param)          # a second writer on the same module (several slices): not low-rank-merged
            continue
        R = ed.source_basis(w, spec.basis(w.layer + 1))
        if R.shape[0] < r:
            R = torch.cat([R, torch.zeros(r - R.shape[0], R.shape[1])])
        W = mod.weight.float()
        H = R.shape[1]
        if w.hblock is None:
            A = R.to(W.device) @ W                      # (r, in)
            B = -float(lam) * R.T.to(W.device)          # (H, r)
        else:                                           # slice writer: B is zero outside its hidden-size block
            A = R.to(W.device) @ W[w.hblock * H:(w.hblock + 1) * H]
            B = torch.zeros(W.shape[0], R.shape[0], device=W.device)
            B[w.hblock * H:(w.hblock + 1) * H] = -float(lam) * R.T.to(W.device)
        tensors[f"base_model.model.{mod_name}.lora_A.weight"] = A.to(mod.weight.dtype).cpu().contiguous()
        tensors[f"base_model.model.{mod_name}.lora_B.weight"] = B.to(mod.weight.dtype).cpu().contiguous()
        targets.append(mod_name)
    save_file(tensors, out / "adapter_model.safetensors")
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model_name, "r": r,
           "lora_alpha": r, "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False, "target_modules": targets,
           "inference_mode": True, "use_rslora": False, "use_dora": False, "init_lora_weights": True,
           "modules_to_save": None, "rank_pattern": {}, "alpha_pattern": {}}
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    if skipped:
        log.warning(f"LoRA export skipped {len(skipped)} non-Linear/bias/per-expert writers (e.g. {skipped[:3]}); "
                    f"those edits are NOT in the adapter -- use merged export for exactness")
    return {"targets": len(targets), "skipped": skipped}

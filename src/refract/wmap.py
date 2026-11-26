"""WriterMap: which parameters write into the residual stream, along which axis, through which norms.

This is the model-agnostic contract between discovery (which produces it by probing the model) and the
editor / exporters (which consume it). It is plain JSON so it can be reviewed, diffed and hand-patched.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .utils import read_json, write_json

COMPONENTS = ("embed", "attn", "mixer", "mlp", "other")
ROLES = ("embed", "dense", "expert", "shared", "norm_bias")


@dataclass
class Writer:
    param: str                    # full parameter name (model.named_parameters())
    layer: int                    # decoder layer index; -1 for pre-layer (embeddings)
    axis: int                     # axis of size hidden_size along which the param writes into the residual
    component: str                # embed | attn | mixer | mlp | other
    role: str                     # embed | dense | expert | shared | norm_bias
    source: str                   # module (full name) whose output is the contribution source
    contribution: str             # module (full name) whose output is added to the residual
    is_bias: bool = False
    expert_axis: int | None = None    # fused expert tensors: axis indexing experts
    expert_index: int | None = None   # ModuleList experts: which expert
    postnorm: str | None = None       # module (full name) of a norm between source output and residual add
    gain: float | list[float] | None = None  # per-channel / scalar multiplier between source and residual
    shape: list[int] | None = None           # in-memory tensor shape (used to map on-disk layouts)
    gains_multi: list[list[float]] | None = None  # per-lag diagonal gains of a temporal filter on the path
    wrapper: str | None = None                # module (full name) of that filter
    hblock: int | None = None                 # slice writer: only the hblock-th hidden-size block of ``axis`` writes
                                              # (e.g. the value part of a fused key/value projection)


@dataclass
class Router:
    layer: int
    source: str          # MoE block module name (its input is the router input)
    weight: str          # (E, H) router weight
    bias: str | None
    num_experts: int
    top_k: int


@dataclass
class WriterMap:
    model_type: str
    hidden_size: int
    num_layers: int
    layers_path: str
    writers: list[Writer]
    routers: list[Router] = field(default_factory=list)
    embed: str | None = None
    tied: bool = False
    postnorms: dict[str, dict] = field(default_factory=dict)   # module -> {"kind": rms|layer, ...}
    notes: list[str] = field(default_factory=list)
    verification: dict[str, Any] = field(default_factory=dict)
    conversions: list[dict] = field(default_factory=list)   # transformers checkpoint<->module name rules
    version: int = 1

    # ------------------------------------------------------------------ queries
    def by_layer(self) -> dict[int, list[Writer]]:
        d: dict[int, list[Writer]] = defaultdict(list)
        for w in self.writers:
            d[w.layer].append(w)
        return dict(d)

    def components(self) -> list[str]:
        return sorted({w.component for w in self.writers}, key=COMPONENTS.index)

    def is_moe(self) -> bool:
        return any(w.role == "expert" for w in self.writers)

    def router_for(self, layer: int) -> Router | None:
        for r in self.routers:
            if r.layer == layer:
                return r
        return None

    def summary(self) -> str:
        from collections import Counter

        c = Counter((w.component, w.role) for w in self.writers)
        parts = [f"{k[0]}/{k[1]}={v}" for k, v in sorted(c.items())]
        pn = sum(1 for w in self.writers if w.postnorm)
        return (f"{self.model_type}: {len(self.writers)} writers over {self.num_layers} layers "
                f"({', '.join(parts)}); {pn} behind post-norms; {len(self.routers)} routers; tied={self.tied}")

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "WriterMap":
        d = dict(d)
        d["writers"] = [Writer(**w) for w in d["writers"]]
        d["routers"] = [Router(**r) for r in d.get("routers", [])]
        return cls(**d)

    def save(self, path: str | Path) -> None:
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "WriterMap":
        return cls.from_dict(read_json(path))


def rescale_writer_map(wmap: "WriterMap", hidden_size: int) -> "WriterMap":
    """A map discovered on a width-shrunk copy, for the full-width model: names, axes, hidden-size blocks, roles and
    layers carry over; in-memory shapes are dropped. Per-channel gains cannot be transferred (re-discover then)."""
    import copy

    out = copy.deepcopy(wmap)
    bad = [w.param for w in out.writers if isinstance(w.gain, list) or w.gains_multi]
    if bad:
        raise ValueError(f"{len(bad)} writers carry per-channel gains measured at the shrunk width (e.g. {bad[:3]}); "
                         f"discover on the full model instead")
    for w in out.writers:
        w.shape = None
    out.notes = list(out.notes) + [f"transferred from a width-{wmap.hidden_size} discovery to width {hidden_size}"]
    out.hidden_size = hidden_size
    return out

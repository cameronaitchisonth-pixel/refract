"""Name-list coverage baseline (refract.baselines): what it keeps and drops on the families where it differs."""

import pytest

from refract.baselines import name_list_map, name_list_params
from refract.discovery import discover, verify_writer_map
from refract.model import ModelHandle

from conftest import tiny_model


def _run(arch):
    h = ModelHandle.from_model(tiny_model(arch))
    full = discover(h)
    assert full.verification["passed"]
    sub, rep = name_list_map(h.model, full)
    return h, full, sub, rep


def test_llama_name_list_is_everything_but_the_embedding():
    h, full, sub, rep = _run("llama")
    assert rep["missed_by_component"] == {"embed/embed": 1} and rep["targets_not_writers"] == []
    assert {w.param for w in sub.writers} == set(name_list_params(h.model, full.layers_path))


@pytest.mark.parametrize("arch,missed", [
    ("falcon_h1", {"mixer/dense", "mlp/dense"}),          # mamba.out_proj and feed_forward.down_proj are not listed
    ("qwen3_moe", {"mlp/expert"}),                        # fused (E, H, I) experts are not a ModuleList
])
def test_name_list_misses_writers(arch, missed):
    h, full, sub, rep = _run(arch)
    assert missed <= set(rep["missed_by_component"])
    assert not verify_writer_map(h, sub)["passed"]       # the residual keeps the direction


def test_postnorm_writers_lose_their_correction():
    h, full, sub, rep = _run("gemma3_text")
    assert rep["plain_projection_on"] > 0
    assert all(w.postnorm is None and w.gain is None for w in sub.writers)
    assert any(w.postnorm for w in full.writers)
    exact, _ = name_list_map(h.model, full, plain=False)
    assert any(w.postnorm for w in exact.writers)

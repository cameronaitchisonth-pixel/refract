import pytest
import torch

from conftest import tiny_model
from refract.discovery import discover, residual_alignment
from refract.edit import EditSpec, Editor
from refract.model import ModelHandle


def test_discovery_exact_orthogonality(arch):
    h = ModelHandle.from_model(tiny_model(arch))
    wmap = discover(h, verify=True)
    assert wmap.writers, "no writers found"
    v = wmap.verification
    assert v["passed"], f"{arch}: residual not orthogonal after full ablation: {v}"
    # every layer has at least one writer
    layers = {w.layer for w in wmap.writers}
    assert set(range(h.num_layers)) <= layers, f"{arch}: layers without writers: {set(range(h.num_layers)) - layers}"


def test_restore_is_exact(arch):
    m = tiny_model(arch)
    h = ModelHandle.from_model(m)
    wmap = discover(h, verify=False)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    r = torch.randn(h.hidden_size)
    ed = Editor(m, wmap, untie=False)
    ed.apply(EditSpec.uniform(r, 1.0, norm_preserve=True))
    ed.restore()
    for n, p in m.named_parameters():
        assert torch.equal(p, before[n]), n

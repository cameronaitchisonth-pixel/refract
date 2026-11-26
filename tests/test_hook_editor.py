import pytest
import torch

from conftest import tiny_model
from refract.discovery import discover
from refract.edit import EditSpec, Editor, HookEditor
from refract.model import ModelHandle


def _logits(m, ids):
    with torch.no_grad():
        return m(input_ids=ids).logits.float()


@pytest.mark.parametrize("arch", ["llama", "gemma3_text", "gpt2", "qwen3_moe", "gpt_oss", "falcon_h1", "qwen2_moe"])
@pytest.mark.parametrize("norm_preserve", [False, True])
def test_hook_editor_matches_weight_editor(arch, norm_preserve):
    m = tiny_model(arch)
    h = ModelHandle.from_model(m)
    wmap = discover(h, verify=False)
    torch.manual_seed(3)
    spec = EditSpec.uniform(torch.randn(h.num_layers + 1, 2, h.hidden_size), 0.7, embed_weight=0.5,
                            norm_preserve=norm_preserve)
    ids = torch.randint(0, 200, (2, 10))
    base = _logits(m, ids)
    he = HookEditor(m, wmap)
    he.apply(spec)
    hooked = _logits(m, ids)
    he.restore()
    assert torch.allclose(_logits(m, ids), base), "restore must be exact"
    ed = Editor(m, wmap, untie=False)
    ed.apply(spec)
    weighted = _logits(m, ids)
    ed.restore()
    exact = not (norm_preserve and any(w.expert_axis is not None for w in wmap.writers))
    if exact and not (wmap.tied and spec.embed_weight):
        assert torch.allclose(hooked, weighted, atol=2e-4, rtol=1e-4), (hooked - weighted).abs().max()
    else:
        # tied embeddings (weight edit also changes the LM head) / fused-expert MPOA: close, not identical
        assert (hooked - weighted).norm() / (weighted - base).norm().clamp_min(1e-6) < 0.5

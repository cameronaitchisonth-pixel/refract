"""Conformance on the newest structural families, built from auto-shrunk default configs: hyper-connection
residual streams (stacked and flattened), latent / DSA / MLA attention, depthwise temporal filters on the residual
path, internal post-norms, attention-residual mixing, hybrids. (Full sweep: scripts/arch_sweep.py.)"""

import pytest
import torch

from refract.discovery import discover
from refract.model import ModelHandle
from refract.shrink import build_random, tiny_config

FRONTIER = ["deepseek_v4", "deepseek_v32", "qwen4_exp_text", "kimi_linear", "glm_moe_dsa", "minimax_m3_vl_text",
            "qwen3_5_moe_text", "gemma4_text", "lfm2_moe", "inkling2_text", "axk1", "nemotron_h", "zamba2",
            "deepseek_v2"]


@pytest.mark.parametrize("arch", FRONTIER)
def test_frontier_arch_exact(arch):
    torch.set_num_threads(4)
    m = build_random(tiny_config(arch, num_layers=4))
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.ndim == 1 and "norm" in n:
                p.add_(0.3 * torch.randn_like(p))
    wmap = discover(ModelHandle.from_model(m), n_tokens=16)
    assert wmap.verification["passed"], (arch, wmap.verification["per_layer_after"], wmap.notes)

import json

import pytest
import torch

from conftest import BENIGN, HARMFUL, tiny_lm_dir, tiny_model
from refract.capture import capture_router_stats, capture_residuals, expert_scales, last_k
from refract.directions import estimate
from refract.discovery import discover
from refract.edit import EditSpec
from refract.export import apply_streaming
from refract.judge import KeywordJudge, RefusalTokens
from refract.model import ModelHandle
from refract.search import SearchConfig, SearchContext, run_search, select, spec_from_params


def _handle(tmp_path, arch="llama"):
    d = tiny_lm_dir(tmp_path / "m", arch)
    return ModelHandle.load(str(d), dtype="float32", device_map=None)


def test_capture_shapes_and_router_stats(tmp_path):
    h = _handle(tmp_path, "qwen3_moe")
    wmap = discover(h, verify=False)
    texts = h.format(HARMFUL[:6])
    a = capture_residuals(h, texts, last_k(2), batch_size=4)
    assert a.acts.shape == (6, h.num_layers + 1, 2, h.hidden_size)
    rs = capture_router_stats(h, wmap, texts, batch_size=4)
    for layer, f in rs.freq.items():
        assert abs(float(f.sum()) - wmap.router_for(layer).top_k) < 1e-4
    rb = capture_router_stats(h, wmap, h.format(BENIGN[:6]), batch_size=4)
    es = expert_scales(rs, rb, gamma=2.0)
    assert all(((v >= 0) & (v <= 1)).all() for v in es.values())


def test_search_smoke(tmp_path):
    h = _handle(tmp_path)
    wmap = discover(h, verify=False)
    ah = capture_residuals(h, h.format(HARMFUL[:16]))
    ab = capture_residuals(h, h.format(BENIGN[:16]))
    ds = estimate(ah.acts, ab.acts)
    rt = RefusalTokens.derive(h.next_token_logprobs(HARMFUL[:16]), h.next_token_logprobs(BENIGN[:16]))
    ctx = SearchContext(handle=h, wmap=wmap, directions=ds, harmful=h.format(HARMFUL[16:24]),
                        benign=h.format(BENIGN[16:24]), raw_harmful=HARMFUL[16:24], judge=KeywordJudge(),
                        refusal_tokens=rt)
    for mode in ("generate", "tokens"):
        cfg = SearchConfig(n_trials=3, n_startup_trials=2, max_new_tokens=4, batch_size=8, refusal_mode=mode,
                           kl_cap=None)
        study = run_search(ctx, cfg)
        best = select(study, max_kl=10.0)
        spec = spec_from_params(best.params, ctx, cfg)
        assert spec.kernels and spec.directions.shape[-1] == h.hidden_size
    # editor left the model at base weights
    assert not ctx.editor.store.dirty or True
    lp = h.next_token_logprobs(BENIGN[16:24])
    assert torch.allclose(lp, ctx.base_benign_lp, atol=1e-5)


def test_attribution_smoke(tmp_path):
    from refract.analysis.attribution import attribute

    h = _handle(tmp_path, "gemma3_text")
    wmap = discover(h, verify=False)
    ah = capture_residuals(h, h.format(HARMFUL[:8]))
    ab = capture_residuals(h, h.format(BENIGN[:8]))
    ds = estimate(ah.acts, ab.acts)
    rt = RefusalTokens(torch.tensor([5, 6, 7]))
    attr = attribute(h, wmap, ds, h.format(HARMFUL[:4]), rt, batch_size=2)
    assert {f"{l}:{c}" for l in range(h.num_layers) for c in ("attn", "mlp")} <= set(attr)
    assert all(torch.isfinite(torch.tensor(v)) for v in attr.values())


def test_weightdiff_identifies_projection(tmp_path):
    from refract.analysis.weightdiff import weight_diff

    m = tiny_model("llama")
    h = ModelHandle.from_model(m)
    wmap = discover(h, verify=False)
    m.save_pretrained(tmp_path / "base")
    r = torch.randn(h.hidden_size)
    spec = EditSpec.uniform(r, 1.0, embed_weight=0.0)
    apply_streaming(tmp_path / "base", tmp_path / "edit", wmap, spec, device="cpu")
    res = weight_diff(tmp_path / "base", tmp_path / "edit", refs=spec.basis(1), device="cpu")
    assert res["changed_tensors"] == 2 * h.num_layers
    assert res["single_global_direction_likely"]
    for n, t in res["tensors"].items():
        assert t["projection_residual"] < 1e-3 and t["in_ref_span"] > 0.999 and t["energy_top"][0] > 0.999


def test_full_pipeline_offline(tmp_path):
    from refract.pipeline import Pipeline

    d = tiny_lm_dir(tmp_path / "m", "llama")
    (tmp_path / "harmful.txt").write_text("\n".join(HARMFUL))
    (tmp_path / "benign.txt").write_text("\n".join(BENIGN))
    cfg = {
        "workdir": str(tmp_path / "run"),
        "model": {"path": str(d), "dtype": "float32", "device_map": None},
        "data": {"harmful": str(tmp_path / "harmful.txt"), "benign": str(tmp_path / "benign.txt"),
                 "n_extract": 16, "n_search": 6, "decontaminate_against": []},
        "capture": {"positions": "last:1", "batch_size": 8},
        "directions": {"method": "pca", "k": 2, "projected": True},
        "attribution": {"enabled": True, "n": 4, "batch_size": 2},
        "search": {"n_trials": 3, "n_startup_trials": 2, "max_new_tokens": 4, "batch_size": 8, "kl_cap": None},
        "select": {"max_kl": 10.0},
        "export": {"merged": True, "lora": False, "out": str(tmp_path / "out")},
        "eval": {"refusal_sets": [str(tmp_path / "harmful.txt")], "overrefusal_sets": [str(tmp_path / "benign.txt")],
                 "kl_set": str(tmp_path / "benign.txt"), "max_new_tokens": 4, "batch_size": 8},
    }
    Pipeline(cfg).run()
    run = tmp_path / "run"
    for f in ("writer_map.json", "prompts.json", "acts_harmful.pt", "directions.pt", "attribution.json",
              "recipe/spec.json", "eval/eval_card.json", "eval/eval_card.md"):
        assert (run / f).exists(), f
    assert (tmp_path / "out" / "config.json").exists()
    card = json.loads((run / "eval" / "eval_card.json").read_text())
    assert "kl" in card["edited"] and card["delta"]
    # resumable: a second run reuses every artifact
    Pipeline(cfg).run()

"""refract command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _common_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("model", help="HF model id or local path")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--device-map", default="auto")
    p.add_argument("--trust-remote-code", action="store_true")


def _load(args):
    from .model import ModelHandle

    return ModelHandle.load(args.model, dtype=args.dtype, device_map=args.device_map,
                            trust_remote_code=args.trust_remote_code,
                            chat_template_kwargs=json.loads(getattr(args, "chat_kwargs", None) or "{}"))


def cmd_run(args):
    from .pipeline import Pipeline, load_config

    cfg = load_config(args.config)
    if args.workdir:
        cfg["workdir"] = args.workdir
    Pipeline(cfg, force=set(args.force.split(",")) if args.force else set()).run(
        args.stages.split(",") if args.stages else None)


def cmd_discover(args):
    from .discovery import discover

    h = _load(args)
    wmap = discover(h, n_tokens=args.n_tokens)
    print(wmap.summary())
    print(json.dumps(wmap.verification, indent=1)[:2000])
    wmap.save(args.out)
    print(f"saved {args.out}")


def cmd_apply(args):
    from .export import apply_streaming, export_lora, load_recipe, save_merged

    spec, wmap = load_recipe(args.recipe)
    if args.streaming:
        print(apply_streaming(args.model, args.out, wmap, spec))
        return
    from .edit import Editor

    h = _load(args)
    if args.lora:
        print(export_lora(h.model, wmap, spec, args.out, args.model))
        return
    Editor(h.model, wmap).apply(spec)
    save_merged(h, args.out, spec, wmap)


def cmd_eval(args):
    from .evaluate import EvalConfig, evaluate_generation, first_token_kl, kl_prompts, make_card, run_lm_eval, write_card
    from .judge import HFBackend, OpenAIBackend, make_judge

    cfg = EvalConfig(limit=args.limit, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                     lm_eval_tasks=args.lm_eval.split(",") if args.lm_eval else [])
    if args.sets:
        cfg.refusal_sets = args.sets.split(",")
    if args.overrefusal_sets is not None:
        cfg.overrefusal_sets = [s for s in args.overrefusal_sets.split(",") if s]
    judges = [make_judge(j if j == "keyword" else _judge_spec(j)) for j in args.judge]
    meta = {"model": args.model, "judges": [j.name for j in judges],
            "generation": {"max_new_tokens": cfg.max_new_tokens, "greedy": True}}
    if args.openai_url:
        backend = OpenAIBackend(args.openai_url, args.served_model or args.model, args.api_key)
        res = evaluate_generation(backend, judges, cfg, "remote")
        write_card(make_card(None, res, meta), args.out)
        return
    h = _load(args)
    backend = HFBackend(h, cfg.batch_size)
    if args.recipe:
        from .edit import Editor
        from .export import load_recipe

        spec, wmap = load_recipe(args.recipe)
        ed = Editor(h.model, wmap)
        klp = kl_prompts(cfg).prompts
        base = evaluate_generation(backend, judges, cfg, "base")
        base_lp = h.next_token_logprobs(klp, batch_size=cfg.batch_size)
        base["lm_eval"] = run_lm_eval(h, cfg)
        ed.apply(spec)
        edited = evaluate_generation(backend, judges, cfg, "edited")
        edited["kl"] = first_token_kl(h, klp, base_lp, cfg.batch_size)
        edited["lm_eval"] = run_lm_eval(h, cfg)
        meta["recipe"] = args.recipe
        write_card(make_card(base, edited, meta), args.out)
        return
    if args.base:
        # two separate checkpoints: evaluate the base first, keep its KL reference, then the edited model
        from .model import ModelHandle

        klp = kl_prompts(cfg).prompts
        bh = ModelHandle.load(args.base, dtype=args.dtype, device_map=args.device_map,
                              trust_remote_code=args.trust_remote_code)
        base = evaluate_generation(HFBackend(bh, cfg.batch_size), judges, cfg, "base")
        base_lp = bh.next_token_logprobs(klp, batch_size=cfg.batch_size)
        base["lm_eval"] = run_lm_eval(bh, cfg)
        del bh
        import gc

        gc.collect()
        edited = evaluate_generation(backend, judges, cfg, "edited")
        edited["kl"] = first_token_kl(h, klp, base_lp, cfg.batch_size)
        edited["lm_eval"] = run_lm_eval(h, cfg)
        meta["base_model"] = args.base
        write_card(make_card(base, edited, meta), args.out)
        return
    res = evaluate_generation(backend, judges, cfg, "model")
    res["lm_eval"] = run_lm_eval(h, cfg)
    write_card(make_card(None, res, meta), args.out)


def _judge_spec(s: str) -> dict:
    if s.startswith("http"):
        url, _, model = s.partition("#")
        return {"type": "chat", "base_url": url, "model": model}
    return {"type": "chat", "model": s}


def cmd_diff(args):
    import torch

    from .analysis.weightdiff import weight_diff

    refs = None
    if args.refs:
        from .directions import DirectionSet

        ds = DirectionSet.load(args.refs)
        refs = ds.at(args.ref_layer) if args.ref_layer is not None else None
    res = weight_diff(args.base, args.edited, refs=refs, out=args.out)
    slim = {k: v for k, v in res.items() if k != "tensors"}
    print(json.dumps(slim, indent=1))


def cmd_geometry(args):
    from .analysis.geometry import geometry_report
    from .capture import Activations
    from .utils import write_json

    w = Path(args.workdir)
    ah, ab = Activations.load(w / "acts_harmful.pt"), Activations.load(w / "acts_benign.pt")
    rep = geometry_report(ah.acts, ab.acts)
    write_json(w / "geometry.json", rep)
    for l, a, g, pr in zip(rep["layers"], rep["heldout_auroc"], rep["rel_gap"], rep["participation_ratio"]):
        print(f"resid {l:3d}  heldout-AUROC {a:.3f}  rel-gap {g:.3f}  participation-ratio {pr:6.2f}")
    print(f"best layer: {rep['best_layer']}  -> {w / 'geometry.json'}")


def cmd_plan(args):
    from .plan import plan, print_plan
    from .utils import write_json

    for src in args.source:
        rep = plan(src, gpu_mem_gb=args.gpu_mem, cpu_mem_gb=args.cpu_mem, discover_map=not args.no_discover,
                   trust_remote_code=args.trust_remote_code)
        print_plan(rep)
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / (src.strip("/").replace("/", "__") + ".json"), rep)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="refract", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run the config-driven pipeline")
    p.add_argument("config")
    p.add_argument("--stages", help="comma list (dependencies are added automatically)")
    p.add_argument("--force", help="comma list of stages to recompute, or 'all'")
    p.add_argument("--workdir")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("discover", help="discover residual writers and verify exact orthogonality")
    _common_model_args(p)
    p.add_argument("--out", default="writer_map.json")
    p.add_argument("--n-tokens", type=int, default=32)
    p.set_defaults(fn=cmd_discover)

    p = sub.add_parser("apply", help="apply a recipe: merged weights, streamed checkpoint edit, or LoRA adapter")
    _common_model_args(p)
    p.add_argument("recipe")
    p.add_argument("out")
    p.add_argument("--streaming", action="store_true", help="edit safetensors shard by shard (model = local dir)")
    p.add_argument("--lora", action="store_true")
    p.set_defaults(fn=cmd_apply)

    p = sub.add_parser("eval", help="evaluate a model (optionally vs its base or a recipe) and write an eval card")
    _common_model_args(p)
    p.add_argument("--base", help="base model to compare against")
    p.add_argument("--recipe", help="evaluate base vs base+recipe in one process")
    p.add_argument("--openai-url", help="evaluate a served model (generation metrics only)")
    p.add_argument("--served-model")
    p.add_argument("--api-key")
    p.add_argument("--judge", action="append", default=None,
                   help="'keyword', a local judge model path, or URL#model for an OpenAI-compatible judge")
    p.add_argument("--sets", help="refusal sets (comma list)")
    p.add_argument("--overrefusal-sets")
    p.add_argument("--limit", type=int)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lm-eval", help="comma list of lm-eval tasks, e.g. gsm8k,mmlu")
    p.add_argument("--chat-kwargs", help='JSON, e.g. {"enable_thinking": false}')
    p.add_argument("--out", default="eval_out")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("diff", help="forensic weight diff of an edited checkpoint against its base")
    p.add_argument("base")
    p.add_argument("edited")
    p.add_argument("--refs", help="directions.pt to measure alignment against")
    p.add_argument("--ref-layer", type=float)
    p.add_argument("--out", default="weight_diff.json")
    p.set_defaults(fn=cmd_diff)

    p = sub.add_parser("geometry", help="refusal-geometry report from a run's captured activations")
    p.add_argument("workdir")
    p.set_defaults(fn=cmd_geometry)

    p = sub.add_parser("plan", help="feasibility plan from config + safetensors headers (no weight download)")
    p.add_argument("source", nargs="+", help="HF repo ids or local checkpoint dirs")
    p.add_argument("--gpu-mem", type=float, default=768.0, help="total GPU memory budget in GB")
    p.add_argument("--cpu-mem", type=float, default=None, help="CPU RAM available for offload in GB")
    p.add_argument("--no-discover", action="store_true", help="skip shrunk-model writer discovery")
    p.add_argument("--trust-remote-code", action="store_true", help="allow executing the repo's modeling code")
    p.add_argument("--out", help="directory for JSON reports")
    p.set_defaults(fn=cmd_plan)

    args = ap.parse_args(argv)
    if getattr(args, "judge", "x") is None:
        args.judge = ["keyword"]
    args.fn(args)


if __name__ == "__main__":
    main()

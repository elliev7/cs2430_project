"""run_drafters.py -- tokens per verification step (tau) and step time for each drafter, Qwen3-8B in SGLang,
whole KV cache on the GPU. Nothing is offloaded: these two numbers are the drafter inputs that
analysis/predict_drafters.py feeds to the pipeline model.

Two subcommands, because SGLang may need a different transformers version than the repo's pinned 5.15:

  prompts  (repo .venv)   build the same prompts as run_arms.py and save their token ids
      python -m experiments.run_drafters prompts --dataset speed:throughput_16k --max-samples 6 \
          --out results/drafter_prompts_16k.json
  run      (SGLang venv)  measure one drafter on those prompts, one JSON line per prompt
      python -m experiments.run_drafters run --prompts results/drafter_prompts_16k.json --drafter eagle3_tree16 \
          --out results/drafters_16k.jsonl

Drafters. EAGLE-3 has three fixed settings, named by draft shape and tokens verified per step:
  eagle3_chain4   3 steps, top-1, 4 tokens    one chain; at most 4 tokens per step
  eagle3_tree16   3 steps, top-4, 16 tokens   the EAGLE-3 example in SGLang's speculative decoding docs
  eagle3_tree32   6 steps, top-10, 32 tokens  the launch command on the Tengyunw/qwen3_8b_eagle3 model card
  eagle3_tuned    no settings of its own: pass the three chosen by the sweep with --engine-arg
dspark has no default checkpoint (--draft-model). Any speculative_* setting can be overridden with --engine-arg,
which is how scripts/run_drafters.sh sweeps EAGLE-3; the settings used are written to every row.

One untimed generate on the first prompt at full length comes first, so one-time kernel compilation is not
counted in any prefill_ms. Per prompt, greedy, prefix caching off: a 1-token generate gives prefill_ms, a max_new_tokens generate gives
total_ms. decode_ms = total_ms - prefill_ms, tau = new_tokens / verify_steps, step_ms = decode_ms / verify_steps,
tpot_ms = decode_ms / new_tokens. With no drafter every token is one step, so tau = 1. Every row keeps the
generated token ids (output_ids).
"""

import argparse
import hashlib
import json
import os
import time

EAGLE3_DRAFT = "Tengyunw/qwen3_8b_eagle3"

DRAFTERS = {
    "none": dict(algorithm=None, draft=None, settings={}),
    "dflash": dict(algorithm="DFLASH", draft="z-lab/Qwen3-8B-DFlash-b16",
                   settings=dict(speculative_num_draft_tokens=16)),
    "eagle3_chain4": dict(algorithm="EAGLE3", draft=EAGLE3_DRAFT,
                          settings=dict(speculative_num_steps=3, speculative_eagle_topk=1,
                                        speculative_num_draft_tokens=4)),
    "eagle3_tree16": dict(algorithm="EAGLE3", draft=EAGLE3_DRAFT,
                          settings=dict(speculative_num_steps=3, speculative_eagle_topk=4,
                                        speculative_num_draft_tokens=16)),
    "eagle3_tree32": dict(algorithm="EAGLE3", draft=EAGLE3_DRAFT,
                          settings=dict(speculative_num_steps=6, speculative_eagle_topk=10,
                                        speculative_num_draft_tokens=32)),
    "eagle3_tuned": dict(algorithm="EAGLE3", draft=EAGLE3_DRAFT, settings={}),
    "dspark": dict(algorithm="DSPARK", draft=None, settings=dict(speculative_num_draft_tokens=16)),
}

EAGLE3_SETTINGS = ("speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens")

LEGACY_DRAFTERS = {"eagle3": "eagle3_chain4", "dspine": "dspark"}


def canonical_drafter(name: str) -> str:
    """Current name for a drafter label found in an older result file."""
    return LEGACY_DRAFTERS.get(name, name)


VERIFY_STEP_FIELD = "spec_verify_ct"


def context_label(dataset: str) -> str:
    """'speed:throughput_16k' -> '16k'. Any other dataset name is returned unchanged."""
    return dataset.rsplit("_", 1)[-1] if dataset.startswith("speed:") else dataset


def out_hash(text: str) -> str:
    """Short hash of the generated text, to compare a drafter's output with the no-drafter output."""
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def parse_engine_args(pairs) -> dict:
    """['key=value', ...] -> {key: value}, with ints and floats converted. Extra sgl.Engine arguments."""
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"--engine-arg must be KEY=VALUE, got {pair!r}")
        key, value = pair.split("=", 1)
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except ValueError:
                pass
        out[key] = value
    return out


def engine_kwargs(drafter: str, *, model: str, context_length: int, mem_fraction: float,
                  algorithm: str | None = None, draft_model: str | None = None, extra: dict | None = None) -> dict:
    """Keyword arguments for sgl.Engine for one drafter. `algorithm` and `draft_model` override DRAFTERS."""
    if drafter not in DRAFTERS:
        raise ValueError(f"unknown drafter {drafter!r}; choose from {list(DRAFTERS)}")
    spec = DRAFTERS[drafter]
    kwargs = dict(model_path=model, context_length=context_length, mem_fraction_static=mem_fraction,
                  disable_radix_cache=True)
    if drafter != "none":
        draft = draft_model or spec["draft"]
        if draft is None:
            raise ValueError(f"drafter {drafter!r} has no default checkpoint; pass --draft-model")
        kwargs.update(speculative_algorithm=algorithm or spec["algorithm"],
                      speculative_draft_model_path=draft, **spec["settings"])
    kwargs.update(extra or {})
    missing = [k for k in EAGLE3_SETTINGS if kwargs.get("speculative_algorithm") == "EAGLE3" and k not in kwargs]
    if missing:
        raise ValueError(f"drafter {drafter!r} needs {missing}; pass each as --engine-arg KEY=VALUE")
    return kwargs


def verify_steps(meta: dict, speculative: bool) -> int:
    """Target forward passes used for the decode, from SGLang's meta_info. Without a drafter, one per token."""
    if not speculative:
        return int(meta["completion_tokens"])
    if VERIFY_STEP_FIELD not in meta:
        raise KeyError(f"meta_info has no {VERIFY_STEP_FIELD!r}; its keys are {sorted(meta)}. "
                       f"Set VERIFY_STEP_FIELD in run_drafters.py to the field that counts verification steps.")
    return int(meta[VERIFY_STEP_FIELD])


def summarize_request(meta: dict, total_ms: float, prefill_ms: float, speculative: bool) -> dict:
    """One prompt's numbers: new_tokens, verify_steps, tau, prefill_ms, decode_ms, step_ms, tpot_ms."""
    tokens = int(meta["completion_tokens"])
    steps = verify_steps(meta, speculative)
    if tokens < 1 or steps < 1:
        raise ValueError(f"no decode to measure: {tokens} tokens in {steps} steps")
    decode_ms = total_ms - prefill_ms
    return dict(new_tokens=tokens, verify_steps=steps, tau=tokens / steps, prefill_ms=prefill_ms,
                decode_ms=decode_ms, step_ms=decode_ms / steps, tpot_ms=decode_ms / tokens)


def cmd_prompts(args):
    """Write the run_arms.py prompts (same loader, chat template and truncation) as token ids to args.out."""
    from dflash.benchmark import apply_chat_template
    from transformers import AutoTokenizer

    from experiments.run_arms import load_prompts

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = []
    excluded = set()
    for path in args.exclude_prompts or []:
        with open(path) as f:
            excluded |= {p["idx"] for p in json.load(f)["prompts"]}
    numbered = list(enumerate(load_prompts(args.dataset, args.skip + args.max_samples + len(excluded))))
    kept = [(i, text) for i, text in numbered[args.skip:] if i not in excluded][: args.max_samples]
    if len(kept) < args.max_samples:
        raise SystemExit(f"{args.dataset} has only {len(kept)} prompts after --skip and --exclude-prompts")
    for i, text in kept:
        chat = apply_chat_template(tok, [{"role": "user", "content": text}], args.reasoning)
        ids = tok.encode(chat, add_special_tokens=False)
        if args.max_prompt_tokens and len(ids) > args.max_prompt_tokens:
            ids = ids[-args.max_prompt_tokens:]
        prompts.append(dict(idx=i, ids=ids))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(model=args.model, dataset=args.dataset, context=context_label(args.dataset),
                       prompts=prompts), f)
    lengths = [len(p["ids"]) for p in prompts]
    print(f"{len(prompts)} prompts, {min(lengths)}-{max(lengths)} tokens -> {args.out}")


def _generate(engine, ids, max_new_tokens, top_logprobs=0):
    """One greedy request. Returns (SGLang output dict, wall ms)."""
    logprobs = dict(return_logprob=True, top_logprobs_num=top_logprobs) if top_logprobs else {}
    start = time.perf_counter()
    out = engine.generate(input_ids=ids, sampling_params=dict(temperature=0.0, max_new_tokens=max_new_tokens),
                          **logprobs)
    ms = (time.perf_counter() - start) * 1000
    return (out[0] if isinstance(out, list) else out), ms


def cmd_run(args):
    """Measure one drafter on a prompts file and append one JSON line per prompt to args.out."""
    import sglang as sgl

    with open(args.prompts) as f:
        spec = json.load(f)
    prompts = spec["prompts"][: args.max_samples] if args.max_samples else spec["prompts"]
    longest = max(len(p["ids"]) for p in prompts)
    engine_args = parse_engine_args(args.engine_arg)
    kwargs = engine_kwargs(args.drafter, model=spec["model"], context_length=longest + args.max_new_tokens + 64,
                           mem_fraction=args.mem_fraction, algorithm=args.algorithm, draft_model=args.draft_model,
                           extra=engine_args)
    speculative = args.drafter != "none"
    print(f"{args.drafter}: {len(prompts)} prompts, engine {kwargs}")

    engine = sgl.Engine(**kwargs)
    try:
        _generate(engine, prompts[0]["ids"], 8)  # warmup at full prompt length, discarded
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        gpu = _gpu_name()
        for p in prompts:
            _, prefill_ms = _generate(engine, p["ids"], 1)
            out, total_ms = _generate(engine, p["ids"], args.max_new_tokens, args.top_logprobs)
            row = dict(drafter=args.drafter, context=spec["context"], prompt_idx=p["idx"],
                       prompt_tokens=len(p["ids"]),
                       **summarize_request(out["meta_info"], total_ms, prefill_ms, speculative),
                       out_hash=out_hash(out["text"]), output_ids=out["output_ids"], gpu=gpu, sglang_version=sgl.__version__,
                       settings={k: v for k, v in kwargs.items() if k.startswith("speculative_")},
                       engine_args={k: v for k, v in engine_args.items() if not k.startswith("speculative_")})
            if args.top_logprobs:
                row["top_logprobs"] = [[[round(lp, 4), tok] for lp, tok, _ in position]
                                       for position in out["meta_info"]["output_top_logprobs"]]
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  prompt {p['idx']}: tau {row['tau']:.2f}, step {row['step_ms']:.1f} ms, "
                  f"{row['tpot_ms']:.1f} ms/token")
    finally:
        engine.shutdown()


def _gpu_name() -> str:
    """Name of GPU 0, from torch (installed with SGLang)."""
    import torch

    return torch.cuda.get_device_name(0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prompts", help="save the run_arms.py prompts as token ids (run in the repo .venv)")
    pp.add_argument("--model", default="Qwen/Qwen3-8B")
    pp.add_argument("--dataset", default="speed:throughput_16k")
    pp.add_argument("--max-samples", type=int, default=6)
    pp.add_argument("--skip", type=int, default=0,
                    help="leave out the first N prompts, so a tuning set and a reporting set do not overlap")
    pp.add_argument("--exclude-prompts", nargs="+", metavar="JSON",
                    help="leave out the prompts in these prompt files (matched by idx), e.g. the tuning set")
    pp.add_argument("--reasoning", default="off", help="same default as run_arms.py")
    pp.add_argument("--max-prompt-tokens", type=int, default=None, help="truncate long prompts (left)")
    pp.add_argument("--out", required=True)

    pr = sub.add_parser("run", help="measure one drafter in SGLang (run in the SGLang venv)")
    pr.add_argument("--prompts", required=True, help="file written by the prompts subcommand")
    pr.add_argument("--drafter", required=True, choices=list(DRAFTERS))
    pr.add_argument("--max-samples", type=int, default=None, help="first N prompts only, for smoke tests")
    pr.add_argument("--max-new-tokens", type=int, default=256)
    pr.add_argument("--top-logprobs", type=int, default=0, metavar="K",
                    help="also save the K most likely tokens and their log-probabilities at every output position "
                         "(top_logprobs); for analysis.fig_drafters --divergence, not for timing")
    pr.add_argument("--algorithm", default=None, help="override SGLang's --speculative-algorithm name")
    pr.add_argument("--draft-model", default=None, help="override the draft checkpoint (required for dspark)")
    pr.add_argument("--mem-fraction", type=float, default=0.8, help="sgl.Engine mem_fraction_static")
    pr.add_argument("--engine-arg", action="append", metavar="KEY=VALUE", help="extra sgl.Engine argument")
    pr.add_argument("--out", required=True)

    args = p.parse_args()
    cmd_prompts(args) if args.cmd == "prompts" else cmd_run(args)


if __name__ == "__main__":
    main()

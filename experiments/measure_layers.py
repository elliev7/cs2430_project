"""
measure_layers.py -- per-layer attention vs. rest-of-layer time on the GPU.
Produces the c_attn / c_other inputs that simulate.py's zero-copy branch needs.

  python -m experiments.measure_layers --dataset speed:throughput_8k  --max-samples 6 \
      --block-sizes 1,16 --out results/layer_times_8k.jsonl
  python -m experiments.measure_layers --dataset speed:throughput_16k --max-samples 6 \
      --block-sizes 1,16 --out results/layer_times_16k.jsonl

Same prompts as run_arms.py (same loader, seed and chat template), the all-GPU `hbm`
arm, the same dflash_generate call. Forward hooks on every target decoder layer and on
its self_attn module record CUDA events, so for each decode step and layer:

  c_attn  = the self_attn forward: q/k/v projections, cache update (including any
            cache expansion or copy the attention path does), the attention kernel,
            the output projection
  c_other = the rest of the decoder layer: norms, residual adds, MLP
  c_layer = c_attn + c_other

Prefill is excluded (its q_len equals the prompt length). One JSON line per
(prompt, block size, layer): means over decode steps, with the step count, the q_len
seen, and the whole-step time from dflash_generate for cross-checking against the
sum over layers (the difference is drafter + lm_head + sampling, which simulate.py
keeps in "other" so that the no-offload step still equals T).

Status: NOT YET RUN ON THE GPU. Needs the L40S box. Assumes eager execution: hooks do
not fire inside CUDA graphs or compiled regions, so if DFlash is ever run with those the
records come back empty and the script says so.

CPU smoke test (hook mechanics and output schema only; the times mean nothing):
  python -m experiments.measure_layers --device cpu --tiny --max-samples 2 --out /tmp/layer_times_tiny.jsonl
"""

import argparse
import json
import os
import statistics
import time

import torch

from kvoffload import cache as ko
from experiments.run_arms import load_prompts


class LayerTimer:
    """Four timestamps per (layer forward): layer start, attn start, attn end, layer end.
    CUDA events on a GPU; perf_counter on CPU (smoke test only)."""

    def __init__(self, layers, cuda=True):
        self.cuda = cuda
        self.records = []  # (q_len, layer, e_layer0, e_attn0, e_attn1, e_layer1)
        self._cur = {}
        self.handles = []
        for i, layer in enumerate(layers):
            self.handles += [
                layer.register_forward_pre_hook(self._pre(i, 0), with_kwargs=True),
                layer.self_attn.register_forward_pre_hook(self._pre(i, 1), with_kwargs=True),
                layer.self_attn.register_forward_hook(self._post(i, 2), with_kwargs=True),
                layer.register_forward_hook(self._post(i, 3), with_kwargs=True),
            ]

    def _event(self):
        if not self.cuda:
            return time.perf_counter()
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def _ms(self, a, b):
        return a.elapsed_time(b) if self.cuda else 1e3 * (b - a)

    def _pre(self, i, k):
        def hook(module, args, kwargs):
            if k == 0:
                hs = args[0] if args else kwargs["hidden_states"]
                self._cur[i] = [int(hs.shape[1]), i, None, None, None, None]
            self._cur[i][2 + k] = self._event()
        return hook

    def _post(self, i, k):
        def hook(module, args, kwargs, output):
            self._cur[i][2 + k] = self._event()
            if k == 3:
                self.records.append(tuple(self._cur.pop(i)))
        return hook

    def reset(self):
        self.records, self._cur = [], {}

    def remove(self):
        for h in self.handles:
            h.remove()

    def collect(self, prompt_tokens):
        """-> {layer: dict(attn=[ms...], other=[ms...], q_len=[...])} over decode steps only."""
        if self.cuda:
            torch.cuda.synchronize()
        per = {}
        for q_len, i, e0, e1, e2, e3 in self.records:
            if q_len >= prompt_tokens:  # prefill
                continue
            d = per.setdefault(i, dict(attn=[], other=[], q_len=[]))
            d["attn"].append(self._ms(e1, e2))
            d["other"].append(self._ms(e0, e1) + self._ms(e2, e3))
            d["q_len"].append(q_len)
        return per


def tiny_models(device):
    """Random tiny Qwen3 target + DFlash drafter from test_kvoffload.py (CPU smoke test)."""
    from kvoffload import tiny as tk

    tk.DEVICE = device
    target = tk.tiny_target()
    return target, tk.tiny_drafter(target), None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--draft", default="z-lab/Qwen3-8B-DFlash-b16")
    p.add_argument("--dataset", default="speed:throughput_8k")
    p.add_argument("--max-samples", type=int, default=6)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--block-sizes", default="1,16")
    p.add_argument("--reasoning", default="off")
    p.add_argument("--max-prompt-tokens", type=int, default=None)
    p.add_argument("--out", default="results/layer_times.jsonl")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tiny", action="store_true", help="random tiny models + random prompts (smoke test)")
    p.add_argument("--tiny-prompt-len", type=int, default=300)
    args = p.parse_args()

    import dflash.model as dm

    torch.manual_seed(0)
    device = torch.device(args.device)
    on_gpu = device.type == "cuda"
    if not on_gpu:
        dm._cuda_time = time.perf_counter  # DFlash's timer calls torch.cuda.synchronize
        if not args.tiny:
            raise SystemExit("CPU runs are smoke tests only: add --tiny")
    block_sizes = [int(x) for x in args.block_sizes.split(",")]

    if args.tiny:
        target, draft, stops = tiny_models(device)
        args.dataset = "tiny"
        prompts = [torch.randint(0, 120, (1, args.tiny_prompt_len), device=device)
                   for _ in range(args.max_samples)]
    else:
        from dflash.benchmark import apply_chat_template, load_transformers_models, stop_token_ids

        target, draft, tok = load_transformers_models(args.model, args.draft, device)
        stops = stop_token_ids(target, tok)
        prompts = []
        for text in load_prompts(args.dataset, args.max_samples):
            chat = apply_chat_template(tok, [{"role": "user", "content": text}], args.reasoning)
            ids = tok.encode(chat, return_tensors="pt", add_special_tokens=False)
            if args.max_prompt_tokens and ids.shape[1] > args.max_prompt_tokens:
                ids = ids[:, -args.max_prompt_tokens:]
            prompts.append(ids.to(device))
    max_len = max(x.shape[1] for x in prompts) + args.max_new_tokens + max(block_sizes) + 32
    layers = target.model.layers
    attn_impl = getattr(target.config, "_attn_implementation", None)
    print(f"{len(prompts)} prompts, {len(layers)} layers, attention implementation {attn_impl}, device {device}")

    hook = ko.install(target, "all_gpu", max_len=max_len)  # identical cache path to run_arms.py
    timer = LayerTimer(layers, cuda=on_gpu)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a") as f:
        for bs in block_sizes:
            dm.dflash_generate(draft, target, prompts[0][:, :256], 32, None, block_size=bs)  # warmup
            for i, ids in enumerate(prompts):
                timer.reset()
                t0 = time.perf_counter()
                res = dm.dflash_generate(draft, target, ids, args.max_new_tokens, stops,
                                         temperature=0.0, block_size=bs, return_stats=True)
                wall = time.perf_counter() - t0
                per = timer.collect(res.num_input_tokens)
                if not per:
                    raise SystemExit("no decode-step records: hooks did not fire (CUDA graphs / compile?)")
                tau = statistics.mean(res.acceptance_lengths) if res.acceptance_lengths else 1.0
                step_ms = 1e3 * res.time_per_output_token * tau
                sum_layers = sum(statistics.mean(d["attn"]) + statistics.mean(d["other"]) for d in per.values())
                for layer in sorted(per):
                    d = per[layer]
                    row = {
                        "dataset": args.dataset, "prompt_idx": i, "prompt_tokens": res.num_input_tokens,
                        "block_size": bs, "layer": layer,
                        "c_attn_ms": statistics.mean(d["attn"]),
                        "c_other_ms": statistics.mean(d["other"]),
                        "c_layer_ms": statistics.mean(d["attn"]) + statistics.mean(d["other"]),
                        "c_attn_sd_ms": statistics.pstdev(d["attn"]),
                        "n_steps": len(d["attn"]),
                        "q_len_mean": statistics.mean(d["q_len"]),
                        "verify_steps": len(res.acceptance_lengths),
                        "mean_accept": tau,
                        "step_ms": step_ms,              # whole step from dflash_generate
                        "sum_layers_ms": sum_layers,     # sum over layers of c_layer (same step)
                        "attn_impl": attn_impl,
                        "wall_s": wall,
                    }
                    f.write(json.dumps(row) + "\n")
                f.flush()
                attn_tot = sum(statistics.mean(d["attn"]) for d in per.values())
                print(f"bs={bs:2d} p{i} ctx={res.num_input_tokens:6d} steps={len(res.acceptance_lengths):4d} "
                      f"step={step_ms:7.2f} ms  layers={sum_layers:7.2f} ms  attn={attn_tot:7.2f} ms "
                      f"({100 * attn_tot / sum_layers:4.1f}% of layer time)")
    timer.remove()
    ko.uninstall()


if __name__ == "__main__":
    main()

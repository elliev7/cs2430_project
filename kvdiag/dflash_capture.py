"""Collect batch-one DFlash acceptance traces with forward timings on a real GPU."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

from .shapes import CONFIG_DIR


def capture(request_id, target, draft, ids, block_size, output_limit, stops):
    """Measure stream elapsed time around model forwards; preserve DFlash's sampling loop."""
    import torch
    from dflash.model import dflash_generate

    device = ids.device
    records = {"target": [], "draft": []}
    gpu = device.type == "cuda"

    def stamp():
        if gpu:
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(device))
            return event
        return time.perf_counter()

    def hooks(name):
        def before(module, args, kwargs):
            width = kwargs["noise_embedding"].shape[1] if name == "draft" else args[0].shape[1]
            records[name].append([int(width), stamp(), None])

        def after(module, args, output):
            records[name][-1][2] = stamp()

        return before, after

    with ExitStack() as stack:
        for name, module in (("target", target), ("draft", draft)):
            before, after = hooks(name)
            stack.callback(module.register_forward_pre_hook(before, with_kwargs=True).remove)
            stack.callback(module.register_forward_hook(after).remove)
        result = dflash_generate(draft, target, ids, output_limit, stops, temperature=0.0,
                                 block_size=block_size, return_stats=True)

    if gpu:
        torch.cuda.synchronize(device)

    def durations(name):
        return [a.elapsed_time(b) if gpu else (b - a) * 1000 for _, a, b in records[name]]

    if len(records["target"]) != len(result.acceptance_lengths) + 1:
        raise RuntimeError("target forward count disagrees with DFlash round count")
    return dict(id=request_id, source=f"DFlash greedy trace on {device}", block_size=block_size,
                prompt_tokens=ids.shape[1], output_limit=output_limit,
                output_tokens=result.num_output_tokens, acceptance_lengths=result.acceptance_lengths,
                verify_widths=[width for width, _, _ in records["target"][1:]],
                draft_forward_ms=durations("draft"), target_forward_ms=durations("target")[1:],
                ttft_ms=1000 * result.time_to_first_token,
                decode_ms=1000 * result.time_per_output_token * result.num_output_tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path, help='JSONL with id and prompt text')
    parser.add_argument("--block-size", choices=[1, 16], type=int, default=16)
    parser.add_argument("--output-limit", type=int, default=128)
    args = parser.parse_args()
    if args.output_limit < 1:
        parser.error("output limit must be positive")

    import torch
    from huggingface_hub import snapshot_download
    from dflash.benchmark import apply_chat_template, load_transformers_models, stop_token_ids

    revisions = json.loads((CONFIG_DIR / "REVISIONS.json").read_text())
    paths = [snapshot_download(revisions[key]["repo"], revision=revisions[key]["sha"])
             for key in ("qwen3-8b", "qwen3-8b-dflash-b16")]
    device = torch.device("cuda:0")
    target, draft, tokenizer = load_transformers_models(*paths, device)
    stops = stop_token_ids(target, tokenizer)
    with args.prompts.open() as f:
        for line in f:
            req = json.loads(line)
            chat = apply_chat_template(tokenizer, [{"role": "user", "content": req["prompt"]}], "off")
            ids = tokenizer.encode(chat, return_tensors="pt", add_special_tokens=False).to(device)
            out = capture(req["id"], target, draft, ids, args.block_size, args.output_limit, stops)
            out.update(gpu=torch.cuda.get_device_name(device), model_revisions=revisions)
            print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()

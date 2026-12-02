"""Stand-in model constants and cluster config shared by the upstream LLMServingSim harness."""
import os
from pathlib import Path

UPSTREAM = Path(os.environ.get("LLMSERVINGSIM", Path.home() / "code" / "LLMServingSim"))
MODEL = "meta-llama/Llama-3.1-8B"
HARDWARE = "RTXPRO6000"
BLOCK_TOKENS = 16
QUESTION_TOKENS = 32
WEIGHT_BYTES = 16_060_522_496
TARGET_KV_BYTES_PER_TOKEN = 2 * 32 * 8 * 128 * 2
TARGET_BLOCK_BYTES = TARGET_KV_BYTES_PER_TOKEN * BLOCK_TOKENS
DRAFT_KV_BYTES_PER_TOKEN = 20480
DRAFT_MS = {"1": 8, "2": 10}
DEFAULT_HOST_GB = 512
DEFAULT_HOST_GBPS = 256


def cluster(kv_blocks, block_bytes=TARGET_BLOCK_BYTES, host_gb=DEFAULT_HOST_GB,
            host_gbps=DEFAULT_HOST_GBPS):
    """One GPU whose memory leaves exactly `kv_blocks` blocks of `block_bytes` after weights."""
    mem_gib = (WEIGHT_BYTES + kv_blocks * block_bytes + block_bytes // 2) / 2**30
    return {
        "num_nodes": 1, "link_bw": 16, "link_latency": 20000,
        "nodes": [{
            "num_instances": 1,
            "cpu_mem": {"mem_size": host_gb, "mem_bw": host_gbps, "mem_latency": 0},
            "instances": [{
                "model_name": MODEL, "hardware": HARDWARE,
                "npu_mem": {"mem_size": mem_gib, "mem_bw": 1597, "mem_latency": 0, "mem_util": 1.0},
                "num_npus": 1, "tp_size": 1, "pd_type": None,
            }],
        }],
    }

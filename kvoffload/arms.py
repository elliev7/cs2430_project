"""Names of the KV cache arms. No torch import, so analysis code can use this module."""

ARMS = ("all_gpu", "hf_roundtrip_copy", "copy_on_demand", "copy_prefetch", "zerocopy")

# Result rows and commands written before 2026-12-12 use these names.
LEGACY_NAMES = {
    "hbm": "all_gpu",
    "hf_offload": "hf_roundtrip_copy",
    "ondemand": "copy_on_demand",
    "ours": "copy_prefetch",
}


def canonical(name: str) -> str:
    return LEGACY_NAMES.get(name, name)

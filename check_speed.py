from datasets import get_dataset_config_names, load_dataset

MASK = "FULL BENCHMARK DATA SHOULD BE FETCHED"
print("configs:", get_dataset_config_names("nvidia/SPEED-Bench"))
for cfg in ["throughput_2k", "throughput_8k", "throughput_16k"]:
    ds = load_dataset("nvidia/SPEED-Bench", name=cfg, split="test")
    if "turns" not in ds.column_names:
        print(cfg, "has no 'turns' column; columns are:", ds.column_names)
        continue
    masked = sum(MASK in (r["turns"][0] if r["turns"] else "") for r in ds)
    print(f"{cfg}: {len(ds)} rows, {masked} masked, {len(ds) - masked} usable")

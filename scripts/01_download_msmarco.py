import os
from datasets import load_dataset

CACHE_DIR = os.environ.get("HF_DATASETS_CACHE")
OUT_BASE = os.environ.get("MSMARCO_OUT", os.path.abspath("msmarco_out"))

def ensure_dirs():
    os.makedirs(os.path.join(OUT_BASE, "parquet"), exist_ok=True)
    os.makedirs(os.path.join(OUT_BASE, "samples"), exist_ok=True)

def download_msmarco(config_name: str = "v2.1"):
    ensure_dirs()

    print("=== SETTINGS ===")
    print("CACHE_DIR:", CACHE_DIR)
    print("OUT_BASE :", OUT_BASE)
    print("=============")

    ds = load_dataset("microsoft/ms_marco", config_name, cache_dir=CACHE_DIR)
    print(ds)

    for split in ds.keys():
        out_file = os.path.join(OUT_BASE, "parquet", f"msmarco_{config_name}_{split}.parquet")
        print(f"Saving {split} -> {out_file}")
        ds[split].to_parquet(out_file)

    first_split = list(ds.keys())[0]
    n = min(1000, len(ds[first_split]))
    sample = ds[first_split].select(range(n))
    sample_path = os.path.join(OUT_BASE, "samples", f"msmarco_{config_name}_sample.parquet")
    print(f"Saving sample -> {sample_path}")
    sample.to_parquet(sample_path)

    print("Done")

if __name__ == "__main__":
    download_msmarco("v2.1")

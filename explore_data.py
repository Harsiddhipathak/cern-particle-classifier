import os, glob, polars as pl

# Search user cache and current folder (excluding venv)
search_paths = [
    os.path.expanduser("~/.cache"),
    os.path.expanduser("~/.colliderml"),
    "."
]

cern_files = []
for base in search_paths:
    for root, dirs, files in os.walk(base):
        if "venv" in root:
            continue
        for f in files:
            if f.endswith(".parquet"):
                cern_files.append(os.path.join(root, f))

print(f"Found {len(cern_files)} CERN Parquet files:")
for f in sorted(cern_files):
    df = pl.read_parquet(f)
    print(f"- {f} -> {len(df)} rows | Columns: {df.columns}")

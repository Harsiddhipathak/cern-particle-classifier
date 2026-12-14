import os, glob
import polars as pl
import numpy as np

cache_root = os.path.expanduser("~/.cache/colliderml/CERN__ColliderML-Release-1")
os.makedirs("data", exist_ok=True)

with open("data/particles_stream.csv", "w") as out:
    out.write("channel,event_id,px,py,pz,energy\n")
    for ch in ["ggf", "ttbar"]:
        p_file = glob.glob(f"{cache_root}/{ch}_pu0_particles/**/*.parquet", recursive=True)[0]
        df_p = pl.read_parquet(p_file)
        for row in df_p.iter_rows(named=True):
            eid = row["event_id"]
            for px, py, pz, e in zip(row["px"], row["py"], row["pz"], row["energy"]):
                out.write(f"{ch},{eid},{px:.6f},{py:.6f},{pz:.6f},{e:.6f}\n")

print("Exported particle 4-vectors to data/particles_stream.csv for C++ engine.")

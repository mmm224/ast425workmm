import numpy as np
import glob
import os

# Path to directory with npz files
ratio_dir = "/home/mmalik/ratios"

# Load baseline (norm)
norm = np.load(f"{ratio_dir}/ratio_outputss_norm.npz")
norm_diff = norm["frac_diff"]
norm_mean = np.mean(np.abs(norm_diff))

print(f"Baseline (norm) mean error: {norm_mean:.5e}\n")

# Find all pat_val files automatically
files = sorted(glob.glob(f"{ratio_dir}/ratio_outputs_*_pat_val.npz"))

results = {}

for file in files:
    data = np.load(file)
    pat_diff = data["frac_diff"]
    pat_mean = np.mean(np.abs(pat_diff))

    # Extract the number (0,100,200,500,1000,1024,etc.)
    name = os.path.basename(file).replace("ratio_outputs_", "").replace("_pat_val.npz", "")

    ratio_change = pat_mean / norm_mean
    results[name] = ratio_change

    print(f"{name:>10s} → Relative change: {ratio_change:.3f}")

print("\nDone!")
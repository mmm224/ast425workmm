import numpy as np
import glob
import os

# Directory
ratio_dir = "/home/mmalik/ratios"

# Load baseline
norm = np.load(f"{ratio_dir}/ratio_outputss_norm.npz")
norm_diff = norm["frac_diff"]
norm_mean = np.mean(np.abs(norm_diff))

print(f"Baseline (norm) mean error: {norm_mean:.5e}\n")

# 🔹 Only faste (learning-rate) runs
files = sorted(glob.glob(f"{ratio_dir}/ratio_outputs_faste*_bat_val.npz"))

results = {}

for file in files:
    data = np.load(file)
    bat_diff = data["frac_diff"]
    bat_mean = np.mean(np.abs(bat_diff))

    # Extract learning rate label
    name = os.path.basename(file) \
        .replace("ratio_outputs_", "") \
        .replace("_bat_val.npz", "")

    ratio_change = bat_mean / norm_mean
    results[name] = ratio_change

    print(f"{name:>10s} → Relative change: {ratio_change:.3f}")

print("\nDone!")
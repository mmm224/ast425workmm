import numpy as np
import os

ratio_dir = "/home/mmalik/ratios"

baseline_path = os.path.join(ratio_dir, "ratio_outputss_norm.npz")  # your original/norm
target_path   = os.path.join(ratio_dir, "ratio_outputs_small_big_val.npz")  # the one in your screenshot

def load_frac_diff(path, key="frac_diff"):
    data = np.load(path)
    if key not in data.files:
        raise KeyError(f"{os.path.basename(path)} missing '{key}'. Keys found: {data.files}")
    return data[key]

def summarize(arr):
    abs_arr = np.abs(arr)
    return {
        "mean_abs": float(np.mean(abs_arr)),
        "median_abs": float(np.median(abs_arr)),
        "p95_abs": float(np.percentile(abs_arr, 95)),
        "max_abs": float(np.max(abs_arr)),
    }

# Load
base_diff = load_frac_diff(baseline_path)
tgt_diff  = load_frac_diff(target_path)

# Summaries
base = summarize(base_diff)
tgt  = summarize(tgt_diff)

# Relative change wrt baseline mean_abs
ratio_change = tgt["mean_abs"] / base["mean_abs"]
pct_change = (ratio_change - 1.0) * 100

print(f"Baseline (norm) file: {os.path.basename(baseline_path)}")
print(f"  mean|diff|   = {base['mean_abs']:.5e}")
print(f"  median|diff| = {base['median_abs']:.5e}")
print(f"  p95|diff|    = {base['p95_abs']:.5e}")
print(f"  max|diff|    = {base['max_abs']:.5e}\n")

print(f"Target file: {os.path.basename(target_path)}")
print(f"  mean|diff|   = {tgt['mean_abs']:.5e}")
print(f"  median|diff| = {tgt['median_abs']:.5e}")
print(f"  p95|diff|    = {tgt['p95_abs']:.5e}")
print(f"  max|diff|    = {tgt['max_abs']:.5e}\n")

print(f"Relative change (target / baseline) using mean|diff|: {ratio_change:.3f}  ({pct_change:+.1f}%)")
print("Done!")

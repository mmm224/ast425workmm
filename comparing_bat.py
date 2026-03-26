import numpy as np
import os
import matplotlib.pyplot as plt

ratio_dir = "/home/mmalik/ratios"

norm = np.load(f"{ratio_dir}/ratio_outputss_norm.npz")

ell = norm["ells"]
norm_diff = np.abs(norm["frac_diff"])

baseline_curve = np.mean(norm_diff, axis=0)

norm_mean = np.mean(norm_diff)
norm_med  = np.median(norm_diff)
norm_p95  = np.percentile(norm_diff,95)
norm_p99  = np.percentile(norm_diff,99)
norm_max  = np.max(norm_diff)

print("Baseline (CosmoPower)")
print(f"mean : {norm_mean:.5e}")
print(f"med  : {norm_med:.5e}")
print(f"p95  : {norm_p95:.5e}")
print(f"p99  : {norm_p99:.5e}")
print(f"max  : {norm_max:.5e}\n")

files = {
    "ratio_outputs_512_batpat500_val.npz": "Batch 512, Patience 500",
    "ratio_outputs_512_256_128_bat_pat_500.npz": "512→256→128 schedule, patience 1000",
    #"ratio_outputs_512_256_64_64_bat_pat_1000.npz": "512→256→64→64 schedule, patience 1000",
    #"ratio_outputs_128_bat_pat_500.npz": "Batch 128, Patience 500",
    "ratio_outputs_1000_pat_val.npz": "Batch 1024, patience 1000", 
    "ratio_outputs_512_256_256_64_64_bat_pat_500_arch_768.npz": "512->256->64, patience 500, arch: 768", 
    #"ratio_outputs_500_pat_val.npz": "Batch: 1024, Patience: 500", 
    "ratio_outputs_512_batpat500_val_arch_768.npz": "Batch: 512, Patience: 500, arch: 768",
    "ratio_outputs_512_bat_1024_arch_pat_500.npz": "Batch: 512, Patience: 500, arch: 1024",
    "ratio_outputs_2048_1024_512_256_64_bat_pat_500.npz": "Batch: 2048-1024-512-256-64, Pat: 500",
    #"ratio_outputss_norm_N20000.npz": "Batch: 1024, Patience: 1000, N=20000", 
    "ratio_outputs_512_256_256_64_64_bat_patt_500.npz": "512→256→64→64 schedule, patience 500", 
    #"ratio_outputs_512_256_256_64_64_bat_pat_500_arch_768_N_20000.npz": "512->256_64, patience: 500, arch: 768, N=20000", 
    "ratio_outputs_512_256_256_64_64_bat_patt_500_arch_384.npz": "512->256->64, patience: 500, arch: 384",
    #"ratio_outputs_512_256_256_64_64_bat_pat_500_arch_768_N_5000.npz": "512->256->64, patience: 500, arch: 768, N=5000",
    #"ratio_outputs_small_big_val.npz": "batch: 1024, patience: 1000, N=5000"

}

plt.figure(figsize=(10,6))

colors = plt.cm.tab20(np.linspace(0, 1, len(files)))

for (fname, label), c in zip(files.items(), colors):

    data = np.load(os.path.join(ratio_dir, fname))
    diff = np.abs(data["frac_diff"])

    mean_err = np.mean(diff)
    med_err  = np.median(diff)
    p95_err  = np.percentile(diff,95)
    p99_err  = np.percentile(diff,99)
    max_err  = np.max(diff)

    print(label)
    
    print(f" mean : {mean_err:.5e}  ({(1-mean_err/norm_mean)*100:+.2f}%)")
    print(f" med  : {med_err:.5e}  ({(1-med_err/norm_med)*100:+.2f}%)")
    print(f" p95  : {p95_err:.5e}  ({(1-p95_err/norm_p95)*100:+.2f}%)")
    print(f" p99  : {p99_err:.5e}  ({(1-p99_err/norm_p99)*100:+.2f}%)")
    print(f" max  : {max_err:.5e}  ({(1-max_err/norm_max)*100:+.2f}%)\n")

    model_curve = np.mean(diff, axis=0)

    ratio = model_curve / (baseline_curve + 1e-12)

    min_len = min(len(ell), len(ratio))

    ell_plot = ell[:min_len]
    ratio_plot = ratio[:min_len]

    mean_ratio = np.mean(ratio_plot)

    plt.plot(ell_plot, ratio_plot, lw=2, color=c, label=f"{label} (mean={mean_ratio:.2f})")

plt.axhline(1, linestyle="--", color="black", label="CosmoPower baseline")

plt.xlabel("Multipole ℓ")
plt.ylabel("Relative Emulator Error")
plt.title("Relative Emulator Error vs CosmoPower Baseline")

plt.legend()
plt.grid(True)

plt.tight_layout()

save_name = "batch_ratio_comparison_all.png"

plt.savefig(save_name, dpi=300)

print(f"\nSaved combined plot: {save_name}")

plt.show()
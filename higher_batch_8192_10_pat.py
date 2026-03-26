#!/usr/bin/env python
# coding: utf-8

# ---- IMPORTS ----

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd

# ---------------------------------------------
# GPU CHECK
# ---------------------------------------------
device = 'gpu:0' if len(tf.config.list_physical_devices('GPU')) > 0 else 'cpu'
print("using", device, "device\n")

np.random.seed(1)
tf.random.set_seed(2)

# ---------------------------------------------
# DOWNLOAD TRAINING / TEST DATA
# ---------------------------------------------
# Replace get_ipython() with os.system()
os.system("gdown --id 1FERzMIinJjIPvITKFv6wzjZgm5Y5VeFv -O ./camb_tt_testing_params.npz")
os.system("gdown --id 16MSqQOxKqqmH37fV2e2vsVGx1rJO5YuQ -O ./camb_tt_testing_log_spectra.npz")
os.system("gdown --id 1KF5NLYs9DJ1W7yfE48BHaouHgj71Fd1i -O ./camb_tt_training_params.npz")
os.system("gdown --id 1QmvUnrOoT2roQAPUNgoRCTq46HJTwkR7 -O ./camb_tt_training_log_spectra.npz")

# ---------------------------------------------
# LOAD TRAINING DATA
# ---------------------------------------------
training_parameters = np.load("./camb_tt_training_params.npz")
training_features = np.load("./camb_tt_training_log_spectra.npz")

training_log_spectra = training_features["features"]
ell_range = training_features["modes"]

testing_params = np.load("./camb_tt_testing_params.npz")
testing_spectra = 10.0 ** (np.load("./camb_tt_testing_log_spectra.npz")["features"])

print("Training samples:", training_log_spectra.shape)
print("Number of multipoles =", len(ell_range))

# ---------------------------------------------
# MODEL PARAMETERS FOR COSMOPOWER
# ---------------------------------------------
model_parameters = [
    "h",
    "tau_reio",
    "omega_b",
    "n_s",
    "ln10^{10}A_s",
    "omega_cdm",
]

from cosmopower import cosmopower_NN

cp_nn = cosmopower_NN(
    parameters=model_parameters,
    modes=ell_range,
    n_hidden=[512, 512, 512, 512],
    verbose=True,
)

# ---------------------------------------------
# TRAINING
# ---------------------------------------------
with tf.device(device):
    cp_nn.train(
        training_parameters=training_parameters,
        training_features=training_log_spectra,
        filename_saved_model="TT_cp_NN_example",
        validation_split=0.1,
        learning_rates=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6],
        batch_sizes=[1024] * 5,
        gradient_accumulation_steps=[1] * 5,
        patience_values=[5000] * 5,
        max_epochs=[1000] * 5,
    )

print("Training completed.")

# ---------------------------------------------
# TESTING
# ---------------------------------------------
cp_nn = cosmopower_NN(
    restore=True,
    restore_filename="TT_cp_NN_example",
)

predicted_testing_spectra = cp_nn.ten_to_predictions_np(testing_params)

# ---------------------------------------------
# SIMPLE PLOTS
# ---------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(30, 10))
for i in range(3):
    pred = predicted_testing_spectra[i] * ell_range * (ell_range + 1) / (2 * np.pi)
    true = testing_spectra[i] * ell_range * (ell_range + 1) / (2 * np.pi)

    ax[i].semilogx(ell_range, true, label="True")
    ax[i].semilogx(ell_range, pred, "--", label="Predicted")
    ax[i].set_xlabel("ℓ")
    ax[i].set_ylabel("ℓ(ℓ+1)/(2π) C_ℓ")
    ax[i].legend()

plt.savefig("examples_reconstruction_TT.pdf")

# ---------------------------------------------
# DOWNLOAD SO NOISE MODEL
# ---------------------------------------------
os.system("git clone https://github.com/simonsobs/so_noise_models")

noise_levels = np.loadtxt(
    "./so_noise_models/LAT_comp_sep_noise/v3.1.0/SO_LAT_Nell_T_atmv1_goal_fsky0p4_ILC_CMB.txt"
)

conv_factor = (2.7255e6) ** 2

ells = noise_levels[:, 0]
SO_TT_noise = noise_levels[:, 1][:2509 - 40] / conv_factor
new_ells = ells[:2509 - 40]

# ---------------------------------------------
# ACCURACY METRICS
# ---------------------------------------------
f_sky = 0.4
prefac = np.sqrt(2 / (f_sky * (2 * new_ells + 1)))

denominator = prefac * (testing_spectra[:, 38:] + SO_TT_noise)

diff = np.abs((predicted_testing_spectra[:, 38:] - testing_spectra[:, 38:]) / denominator)

percentiles = np.zeros((4, diff.shape[1]))
percentiles[0] = np.percentile(diff, 68, axis=0)
percentiles[1] = np.percentile(diff, 95, axis=0)
percentiles[2] = np.percentile(diff, 99, axis=0)
percentiles[3] = np.percentile(diff, 99.9, axis=0)

plt.figure(figsize=(12, 9))
plt.fill_between(new_ells, 0, percentiles[2], color="salmon", alpha=0.8, label="99%")
plt.fill_between(new_ells, 0, percentiles[1], color="red", alpha=0.7, label="95%")
plt.fill_between(new_ells, 0, percentiles[0], color="darkred", alpha=1.0, label="68%")

plt.legend(fontsize=25)
plt.ylim(0, 0.2)
plt.xlabel("ℓ", fontsize=40)
plt.ylabel("|ΔCℓ| / σℓ", fontsize=40)

plt.tight_layout()
plt.savefig("accuracy_emu_TT_wide.pdf")

print("Finished accuracy plots and saved output.")


import numpy as np
import camb
import matplotlib.pyplot as plt
from cosmopower import cosmopower_NN
import time


# ===============================
# SETTINGS
# ===============================

PARAM_FILE = "camb_tt_training_params.npz"
MODEL_FILE = "TT_cp_NN_example"

ELL_MIN = 2
LMAX = 2508
ells = np.arange(ELL_MIN, LMAX+1)

sample_index = 4


start = time.perf_counter()


# ===============================
# LOAD PARAMETERS
# ===============================

params = np.load(PARAM_FILE)

h     = float(params["h"][sample_index])
tau   = float(params["tau_reio"][sample_index])
Ob    = float(params["omega_b"][sample_index])
Oc    = float(params["omega_cdm"][sample_index])
ns    = float(params["n_s"][sample_index])
lnAs  = float(params["ln10^{10}A_s"][sample_index])


ombh2 = Ob * h**2
omch2 = Oc * h**2

As = np.exp(lnAs) * 1e-10 


print("\nCosmology used:")
print("h =", h)
print("ombh2 =", ombh2)
print("omch2 =", omch2)
print("As =", As)


# ===============================
# RUN CAMB
# ===============================

pars = camb.CAMBparams()

pars.set_cosmology(
    H0=100*h,
    ombh2=ombh2,
    omch2=omch2,
    tau=tau,
    mnu=0.06,
    omk=0
)

pars.InitPower.set_params(ns=ns, As=As)

pars.set_for_lmax(LMAX)

results = camb.get_results(pars)

powers = results.get_cmb_power_spectra(
    pars,
    CMB_unit="muK",
    raw_cl=True
)

TT_camb = powers["total"][ELL_MIN:LMAX+1,0]


# ===============================
# LOAD COSMOPOWER MODEL
# ===============================

cp_model = cosmopower_NN(
    restore=True,
    restore_filename=MODEL_FILE
)

print("\nCosmoPower parameters:", cp_model.parameters)


input_dict = {
"h": np.array([h]),
"omega_b": np.array([ombh2]),
"omega_cdm": np.array([omch2]),
"tau_reio": np.array([tau]),
"n_s": np.array([ns]),
"ln10^{10}A_s": np.array([lnAs])
}


# ===============================
# COSMOPOWER PREDICTION
# ===============================

TT_cp_log = cp_model.predictions_np(input_dict)[0]

TT_cp = 10**TT_cp_log


# ===============================
# MATCH ARRAY LENGTHS
# ===============================

min_len = min(len(TT_camb), len(TT_cp))

TT_camb = TT_camb[:min_len]
TT_cp   = TT_cp[:min_len]
ells    = ells[:min_len]


# ===============================
# CONVERT TO Dl
# ===============================

Dl_camb = ells*(ells+1)/(2*np.pi) * TT_camb
Dl_cp   = ells*(ells+1)/(2*np.pi) * TT_cp


# ===============================
# FRACTIONAL DIFFERENCE
# ===============================

frac_diff = (Dl_cp - Dl_camb)/Dl_camb


print("\n===== CAMB vs CosmoPower =====")
print("Min fractional diff :", np.min(frac_diff))
print("Max fractional diff :", np.max(frac_diff))
print("Mean |fractional diff| :", np.mean(np.abs(frac_diff)))

print("\nAmplitude check")
print("CAMB max:", np.max(Dl_camb))
print("CosmoPower max:", np.max(Dl_cp))


# ===============================
# MAIN COMPARISON PLOT
# ===============================

fig, ax = plt.subplots(2,1, figsize=(9,8))


# Spectrum comparison
ax[0].plot(ells, Dl_camb, label="CAMB", linewidth=2)
ax[0].plot(ells, Dl_cp, '--', label="CosmoPower", linewidth=2)

ax[0].set_ylabel(r"$D_\ell^{TT}$ [$\mu K^2$]")
ax[0].set_title("TT Spectrum Comparison")

ax[0].legend()
ax[0].grid(True)


# Residual
ax[1].plot(ells, frac_diff)

ax[1].axhline(0, color='black')

ax[1].set_xlabel(r"$\ell$")
ax[1].set_ylabel("(CP − CAMB) / CAMB")
ax[1].set_title("Fractional Difference")

ax[1].grid(True)

plt.tight_layout()

plt.savefig("CAMB_vs_CosmoPower_validation.png", dpi=200)

plt.show()


# ===============================
# NORMALIZED SHAPE CHECK
# ===============================

Dl_camb_norm = Dl_camb / np.max(Dl_camb)
Dl_cp_norm   = Dl_cp   / np.max(Dl_cp)

plt.figure(figsize=(8,5))

plt.plot(ells, Dl_camb_norm, label="CAMB normalized", linewidth=2)
plt.plot(ells, Dl_cp_norm, "--", label="CosmoPower normalized", linewidth=2)

plt.xlabel(r"$\ell$")
plt.ylabel("Normalized $D_\ell$")
plt.title("Shape Comparison (Max-normalized spectra)")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("CAMB_vs_CosmoPower_shape_check.png", dpi=200)

plt.show()


# ===============================
# COSMOPOWER ONLY PLOT
# ===============================

plt.figure(figsize=(8,5))

plt.plot(ells, Dl_cp, color="orange", linewidth=2)

plt.xlabel(r"$\ell$")
plt.ylabel(r"$D_\ell^{TT}$ [$\mu K^2$]")
plt.title("CosmoPower TT Spectrum")

plt.grid(True)

plt.tight_layout()

plt.savefig("CosmoPower_only_TT.png", dpi=200)

plt.show()


end = time.perf_counter()

print("\nSaved:")
print("CAMB_vs_CosmoPower_validation.png")
print("CAMB_vs_CosmoPower_shape_check.png")
print("CosmoPower_only_TT.png")

print("\nRuntime:", round(end-start,2), "seconds")
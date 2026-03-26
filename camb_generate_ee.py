import numpy as np
import camb
from camb.baseconfig import CAMBError
import matplotlib.pyplot as plt

PARAM_FILE = "camb_tt_training_params.npz"

ELL_MIN = 2
LMAX = 2508

# ----------------------------
# Load your training params
# ----------------------------
params_npz = np.load(PARAM_FILE)

h_vals      = params_npz["h"]
tau_vals    = params_npz["tau_reio"]
ob_vals     = params_npz["omega_b"]
oc_vals     = params_npz["omega_cdm"]
ns_vals     = params_npz["n_s"]
lnAs_vals   = params_npz["ln10^{10}A_s"]

debug_i = 4  # pick which training sample to compare

ells = np.arange(ELL_MIN, LMAX + 1)

# ----------------------------
# (A) CAMB EE for your sampled cosmology (lensed total)
# ----------------------------
pars_train = camb.CAMBparams()

pars_train.set_cosmology(
    H0=100.0 * h_vals[debug_i],
    ombh2=ob_vals[debug_i] * h_vals[debug_i]**2,
    omch2=oc_vals[debug_i] * h_vals[debug_i]**2,
    tau=tau_vals[debug_i]
)

pars_train.InitPower.set_params(
    ns=ns_vals[debug_i],
    As=np.exp(lnAs_vals[debug_i]) * 1e-10
)

pars_train.set_for_lmax(LMAX, lens_potential_accuracy=0)

results_train = camb.get_results(pars_train)
powers_train = results_train.get_cmb_power_spectra(pars_train, CMB_unit="muK")
EE_train = powers_train["total"][ELL_MIN:LMAX + 1, 1]   # lensed EE


# ----------------------------
# (B) CAMB EE for the tutorial Planck-like cosmology (lensed total)
# ----------------------------
pars_ref = camb.set_params(
    H0=67.5,
    ombh2=0.022,
    omch2=0.122,
    mnu=0.06,
    omk=0,
    tau=0.06,
    As=2e-9,
    ns=0.965,
    halofit_version="mead",
    lmax=LMAX
)

results_ref = camb.get_results(pars_ref)
powers_ref = results_ref.get_cmb_power_spectra(pars_ref, CMB_unit="muK")
EE_ref = powers_ref["total"][ELL_MIN:LMAX + 1, 1]       # lensed EE


# ----------------------------
# Fractional difference
# ----------------------------
frac_diff = (EE_train - EE_ref) / EE_ref


# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4))

# Overlay
ax[0].plot(ells, EE_ref, color="k", label="Reference CAMB (tutorial params)")
ax[0].plot(ells, EE_train, color="C2", label=f"Training CAMB (i={debug_i})")

ax[0].set_title("Lensed EE: training sample vs reference")
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlim([2, 1e3])
ax[0].set_xlabel("ell")
ax[0].set_ylabel(r"$C_\ell^{EE}$")
ax[0].legend()

# Fractional difference
ax[1].plot(ells, frac_diff)
ax[1].axhline(0, color="k", linewidth=1)

ax[1].set_title(r"Fractional difference: $(EE_{train} - EE_{ref})/EE_{ref}$")
ax[1].set_xscale("log")
ax[1].set_xlim([2, 1e3])
ax[1].set_xlabel("ell")

plt.tight_layout()
plt.savefig(f"EE_train_vs_ref_fracdiff_i{debug_i}.png", dpi=150)
plt.show()
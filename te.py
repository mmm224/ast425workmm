import numpy as np
import matplotlib.pyplot as plt

from cosmopower import cosmopower_PCAplusNN

train_params = np.load('camb_te_training_params_1.npz')['arr_0']
train_spectra = np.load('camb_te_training_spectra_1.npz')['arr_0']

# testing
test_params = np.load('camb_te_testing_params.npz')['arr_0']
test_spectra = np.load('camb_te_testing_spectra.npz')['arr_0']

print(train_params.shape, train_spectra.shape)


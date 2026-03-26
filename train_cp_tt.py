import tensorflow as tf
import numpy as np
import os

def load_training_data():
    print("Loading training data...")
    training_parameters = np.load('./camb_tt_training_params.npz')
    training_log_spectra = np.load('./camb_tt_training_log_spectra.npz')['features']
    ell_range = np.load('./camb_tt_training_log_spectra.npz')['modes']
    return training_parameters, training_log_spectra, ell_range

def main():
    print("Initializing model...")
    training_parameters, training_log_spectra, ell_range = load_training_data()

    from cosmopower import cosmopower_NN

    cp_nn = cosmopower_NN(
        parameters=['h','tau_reio','omega_b','n_s','ln10^{10}A_s','omega_cdm'],
        modes=ell_range,
        n_hidden=[512, 512, 512, 512],
        verbose=True
    )

    print("Starting training...")
    with tf.device('gpu:0'):
        cp_nn.train(
            training_parameters=training_parameters,
            training_features=training_log_spectra,
            filename_saved_model='TT_cp_NN_example',
            validation_split=0.1,
            learning_rates=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6],
            batch_sizes=[1024,1024,1024,1024,1024],
            gradient_accumulation_steps=[1,1,1,1,1],
            patience_values=[5000,5000,5000,5000,5000],
            max_epochs=[1000,1000,1000,1000,1000]
        )

    print("Training complete. Model saved as TT_cp_NN_example.pkl")

if __name__ == "__main__":
    main()

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

######################################################################################################

# KDE
from a5_kde import (
    generate_synthetic_data,
    kde_on_synthetic_data,
    gmm_on_synthetic_data
)

# Generate and plot the synthetic dataset
synthetic_data = generate_synthetic_data()

# Fit a KDE model to the synthetic data
kde_on_synthetic_data()

# Fit a GMM model to the synthetic data
gmm_on_synthetic_data()

########################################################################################################

# HMM
from a5_hmm import (
    extract_mfcc_one_file,
    visualise_mfcc,
    train_hmm_models,
    predict_digit,
    evaluate,
    run_hmm_on_train_test,
    run_on_my_recordings
)

# Extract and visualise MFCC features
extract_mfcc_one_file()
visualise_mfcc()

# Train separate HMM models for each of the 10 digits using their respective MFCC features
train_hmm_models()

# For prediction, evaluate all HMM models on the test sample and select the digit corresponding to the model with the highest probability.
predict_digit()
evaluate()

# Run the HMM model on the training and testing datasets
run_hmm_on_train_test()

# Run the HMM model on the custom recordings dataset
run_on_my_recordings()
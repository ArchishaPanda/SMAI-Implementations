import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

######################################################################################################

# Multi Layer Perceptron Classification

from a3_MLP import (
    find_mean_min_max_std,
    plot_graphs_to_show_distrubution,
    plot_distribution_of_quality,
    preprocess_data_wine,
    hyperparameter_tuning,
    get_best_model,
    run_best_model_on_test,
    analyse_activation_effect,
    analyse_batch_size_effect,
    analyse_lr_effect
    )

# 2.1
# Describe the dataset using mean, standard deviation, min, and max values for all attributes.
find_mean_min_max_std()

# Draw a graph that shows the distribution of the various labels across the entire dataset.
plot_graphs_to_show_distrubution()
plot_distribution_of_quality()

# Normalise and standarize the data.
preprocess_data_wine()

# 2.3
hyperparameter_tuning()

# Report the parameters for the best model that you get
get_best_model()

# 2.4
run_best_model_on_test()

# 2.5
analyse_activation_effect()
analyse_batch_size_effect()
analyse_lr_effect()

# 2.6
from a3_multiclass import (
    hyperparameter_tuning,
    get_best_model as get_best_model_multiclass,
    best_model_on_test as run_best_model_on_test_multiclass,
    analyse_class_wise_performance
)

hyperparameter_tuning()
get_best_model_multiclass()
run_best_model_on_test_multiclass()

# 2.7
analyse_class_wise_performance()

#########################################################################################################

# Multilayer Perceptron Regression
from a3_regression import (
    find_mean_min_max_std as find_mean_min_max_std_regression,
    plot_distribution_of_labels,
    split_to_train_val_test,
    preprocess_data,
    hyperparameter_tuning as hyperparameter_tuning_regression,
    get_best_model as get_best_model_regression,
    best_model_on_test as run_best_model_on_test_regression,
    analyse_mse_loss,
    mse_vs_bce,
    analyse_mse_wrt_columns
)

# 3.1
# Describe the dataset using mean, standard deviation, min, and max values for all attributes.
find_mean_min_max_std_regression()

# Draw a graph that shows the distribution of the various labels
plot_distribution_of_labels()

# Partition the dataset into train, validation, and test sets
split_to_train_val_test()

# Normalise and standarize the data.
preprocess_data()

# 3.3
hyperparameter_tuning_regression()
get_best_model_regression()

# 3.4
run_best_model_on_test_regression()

# 3.5
mse_vs_bce()

# 3.6
analyse_mse_loss()
analyse_mse_wrt_columns()

#########################################################################################################

# AutoEncoders
from a3_autoencoder import (
    autoencoder_on_spotify
)

# 4.2 and 4.3
autoencoder_on_spotify()

# 4.4
from a3_MLP_Spotify import (
    MLP_on_spotify
)

MLP_on_spotify()

#########################################################################################################

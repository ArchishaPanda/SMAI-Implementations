import sys
import os

# Append the path to a1_knn.py for import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Import functions from a1_knn.py
from a1_knn import (
    load_data,
    initial_knn,
    optimized_knn,
    best_knn,
    default_sklearn_knn,
    find_best_pair,
    extract_top_10_pairs,
    measure_knn_time,
    plot_k_vs_accuracy,
    inference_vs_time,
    inference_vs_train_size,
    run_for_spotify_2
)

from a1_linreg import (
    load_data,
    visualise_splits,
    write_metrics_to_file_lin_reg,
    write_metrics_to_file_poly_reg,
    run_linear_regression,
    experiment_with_learning_rates,
    run_polynomial_regression,
    compare_poly_reg_k_learning_rate,
    save_best_model_to_file,
    load_best_model_from_file,
    make_gif
)

from a1_regularisation import (
    load_data,
    visualise_splits,
    fit_higher_degree_polynomial,
    fit_higher_degree_polynomial_with_reg
)

def main():
    # Example of loading data (adjust paths as necessary)
    X_train, y_train, X_test, y_test, X_val, y_val = load_data(
        "../../data/interim/knn/knn_train.csv",
        "../../data/interim/knn/knn_test.csv",
        "../../data/interim/knn/knn_val.csv"
    )

    # Run Initial KNN model
    initial_knn_results = initial_knn(3, 'manhattan', X_train, X_test, y_train, y_test)
    print("Initial KNN Results:", initial_knn_results)

    # Run Optimized KNN model
    optimized_knn_results = optimized_knn(3, 'manhattan', 50, X_train, X_test, y_train, y_test)
    print("Optimized KNN Results:", optimized_knn_results)

    # Run Best KNN model
    best_knn_results = best_knn(X_train, X_test, y_train, y_test)
    print("Best KNN Results:", best_knn_results)

    # Run default sklearn KNN model
    sklearn_knn_accuracy = default_sklearn_knn(3, 'manhattan', X_train, X_test, y_train, y_test)
    print("Default Sklearn KNN Accuracy:", sklearn_knn_accuracy)

    # Find the best (k, distance_metric) pair
    find_best_pair(20)

    # Extract top 10 pairs from the results file
    top_10_pairs = extract_top_10_pairs('knn_metrics_results.txt')
    print("Top 10 Pairs:", top_10_pairs)

    # Measure and compare inference times
    inference_results, elapsed_time = measure_knn_time(3, 'manhattan', X_train, X_test, y_train, y_test, 'InitialKNN')
    print("Inference Time for InitialKNN:", elapsed_time)

    # Plot k vs accuracy for Manhattan distance
    plot_k_vs_accuracy()

    # Plot inference time vs train set size
    inference_vs_train_size()

    # Run the model on the Spotify 2 dataset
    run_for_spotify_2()

    # Set paths
    train_csv_path = "../../data/interim/lin_reg/lin_reg_train.csv"
    val_csv_path = "../../data/interim/lin_reg/lin_reg_val.csv"
    test_csv_path = "../../data/interim/lin_reg/lin_reg_test.csv"

    # Load the data
    data_splits = load_data(train_csv_path, val_csv_path, test_csv_path)

    # Visualize the splits
    output_image_path = "figures/lin_reg/data_vis/regression_data_split.png"
    if not os.path.exists('figures'):
        os.makedirs('figures')
    visualise_splits(data_splits, output_image_path)

    # Experiment with learning rates for linear regression
    learning_rates = [1e-6,1e-4,1e-2,0.1,1]
    best_learning_rate = experiment_with_learning_rates(data_splits, learning_rates)

    # Experiment with polynomial regression for different k values
    learning_rates = [1e-6,1e-4,1e-2,0.1]
    k_max = 25  # You can set this to any maximum degree you want to test
    best_k, best_learning_rate_poly = compare_poly_reg_k_learning_rate(k_max, data_splits, learning_rates)

    # Save the best model details to a file
    save_best_model_to_file(best_k, best_learning_rate_poly, data_splits)

    # Load the best model details from the file
    best_model_details = load_best_model_from_file()

    # Create a GIF from the result images
    image_folder = "figures/lin_reg/for_gif/1/"
    output_gif_path = "figures/lin_reg/for_gif/1"
    make_gif(image_folder, output_gif_path)

    # Regularization
    train_path = "../../data/interim/regularization/regularize_train.csv"
    test_path = "../../data/interim/regularization/regularize_test.csv"
    val_path = "../../data/interim/regularization/regularize_val.csv"

    data_splits = load_data(train_path,test_path,val_path)
    visualise_splits(data_splits,"figures/lin_reg/data_vis/regularisation_data_split.png")

    fit_higher_degree_polynomial(data_splits)
    fit_higher_degree_polynomial_with_reg(data_splits,"L2")
    fit_higher_degree_polynomial_with_reg(data_splits,"L1")

if __name__ == "__main__":
    main()

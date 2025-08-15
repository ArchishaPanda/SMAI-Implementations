import librosa
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from hmmlearn import hmm

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

def extract_mfcc_one_file(file_path, n_mfcc=13): # 13 MFCCs are typically enough to capture the most important features of the audio signal
    # Load the audio file
    y, sr = librosa.load(file_path)
    # Extract MFCC features
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfccs

def visualise_mfcc():
    file_path = '../../data/external/Free_Spoken_Digit_Dataset/recordings/4_george_0.wav'
    # Extract MFCC features for an audio file
    mfccs = extract_mfcc_one_file(file_path)

    # Visualize the MFCC features
    plt.figure(figsize=(10, 4))
    sns.heatmap(mfccs, cmap='viridis')
    plt.xlabel('Time')
    plt.ylabel('MFCC Coefficients')
    plt.title('MFCC Features')
    plt.show()

def extract_mfcc_features_all_files(directory, n_mfcc=13):
    data = {digit: [] for digit in range(10)}  # Initialize a dictionary for each digit (0-9)
    
    for file_name in os.listdir(directory):
        if file_name.endswith('.wav'):
            # Extract digit label from the file name
            digit_label = int(file_name.split('_')[0])
            file_path = os.path.join(directory, file_name)
            
            # Load the audio file and extract MFCC features
            y, sr = librosa.load(file_path)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
            
            # Store the MFCC feature matrix (transposed) in the appropriate list for the digit
            data[digit_label].append(mfcc.T)  # Transpose so time steps are rows
    
    return data

def train_hmm_models(data, n_components=5, n_iter=100):
    models = {}
    for digit, features in data.items():
        lengths = [len(f) for f in features]  # Lengths of individual sequences
        X = np.concatenate(features)  # Combine all sequences for the digit
        model = hmm.GaussianHMM(n_components=n_components, covariance_type="diag", n_iter=n_iter)
        model.fit(X, lengths)  # Fit HMM to data for each digit
        models[digit] = model
    return models

def predict_digit(models, mfcc_features):
    max_score = float("-inf")
    predicted_digit = None
    for digit, model in models.items():
        try:
            score = model.score(mfcc_features)
            if score > max_score:
                max_score = score
                predicted_digit = digit
        except:
            pass  # Handle exceptions for samples the model can't handle
    return predicted_digit

def evaluate(models, data):
    correct = 0
    total = 0
    for digit, features in data.items():
        for mfcc_features in features:
            prediction = predict_digit(models, mfcc_features)
            if prediction == digit:
                correct += 1
            total += 1
    return correct / total

def run_hmm_on_train_test():
    train_mfccs = extract_mfcc_features_all_files('../../data/external/Free_Spoken_Digit_Dataset/training-recordings')
    models = train_hmm_models(train_mfccs, n_components=5, n_iter=100)
    accuracy = evaluate(models, train_mfccs)
    print(f"Training accuracy: {accuracy:.2f}")

    test_mfccs = extract_mfcc_features_all_files('../../data/external/Free_Spoken_Digit_Dataset/testing-recordings')
    accuracy = evaluate(models, test_mfccs)
    print(f"Testing accuracy: {accuracy:.2f}")

def run_on_my_recordings():
    # Run model on my-recordings dataset
    my_mfccs = extract_mfcc_features_all_files('../../data/external/my_recordings')
    accuracy = evaluate(models, my_mfccs,1)
    print(f"My recordings accuracy: {accuracy:.2f}")
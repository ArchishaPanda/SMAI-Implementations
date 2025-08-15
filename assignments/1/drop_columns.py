import pandas as pd
import numpy as np

import sys
import os

import itertools

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.knn import knn
from performance_measures import metrics

df = pd.read_csv('../../data/interim/knn/pre_processed.csv')
# important_columns_to_drop = ['acousticness','valence','liveness','popularity']
# important_columns_to_drop = ['duration_ms','explicit','danceability','energy','speechiness']
important_columns_to_drop = ['key','loudness','instrumentalness','tempo','time_signature']

output_file = "knn_drop_effect.txt"

def load_data(path_to_train_csv,path_to_test_csv,path_to_val_csv,column):
    train_df = pd.read_csv(path_to_train_csv).drop([column],axis=1)
    test_df = pd.read_csv(path_to_test_csv).drop([column],axis=1)
    val_df = pd.read_csv(path_to_val_csv).drop([column],axis=1)

    X_train = train_df.iloc[:,:-1].to_numpy()
    y_train = train_df['track_genre'].to_numpy()

    X_test = test_df.iloc[:,:-1].to_numpy()
    y_true = test_df['track_genre'].to_numpy()

    X_val = val_df.iloc[:,:-1].to_numpy()
    y_val = val_df['track_genre'].to_numpy()

    return [X_train,y_train,X_test,y_true,X_val,y_val]

with open(output_file, "+a") as file:
    for column in important_columns_to_drop:
        data_split = load_data("../../data/interim/knn/knn_train.csv","../../data/interim/knn/knn_test.csv","../../data/interim/knn/knn_val.csv",column)
        model = knn.BestKNN()
        model.fit(data_split[0],data_split[1])
        prediction = model.predict(data_split[2])

        eval_model = metrics.Metrics(data_split[3],prediction)
        accuracy = eval_model.accuracy()

        file.write(f"Column dropped: {column}\n")
        file.write(f"Accuracy: {accuracy}\n")
        file.write("\n")


def evaluate_model(df_train, df_test, df_val, columns):    
    if 'track_genre' not in columns: 
        columns_to_keep = columns + ['track_genre'] 
    else:
        columns_to_keep = columns
    
    # Filter the DataFrames to keep only the specified columns
    train_df = df_train[columns_to_keep][:8000]
    test_df = df_test[columns_to_keep][:1000]
    val_df = df_val[columns_to_keep]

    # Process on a smaller dataset
    X_train = train_df.iloc[:,:-1].to_numpy()
    y_train = train_df['track_genre'].to_numpy()

    X_test = test_df.iloc[:,:-1].to_numpy()
    y_true = test_df['track_genre'].to_numpy()

    model = knn.MostOptimizedKNN(25,'manhattan',50)
    model.fit(X_train,y_train)
    y_pred = model.predict(X_test)

    perf_measure = metrics.Metrics(y_true,y_pred)
    accuracy = perf_measure.accuracy()

    return accuracy

def find_best_column_combination(df_train,df_test,df_val):
    all_columns = df.columns
    best_accuracy = 0
    best_combination = []
    
    with open(output_file, "+a") as file:
        # Try all possible combinations of columns
        for i in range(1, len(all_columns) + 1):
            for combination in itertools.combinations(all_columns, i):
                columns = list(combination)
                accuracy = evaluate_model(df_train,df_test,df_val, columns)
                file.write(f"Combination: {columns}\n")
                file.write(f"Accuracy: {accuracy}\n")

                print(f"Combination: {columns}")
                print(f"Accuracy: {accuracy}")

                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_combination = columns
        file.write((f"Best combination of columns: {best_combination}\n"))
        file.write((f"Best accuracy achieved: {best_accuracy}\n"))

    print((f"Best combination of columns: {best_combination}"))
    print((f"Best accuracy achieved: {best_accuracy}"))


   
df_train = pd.read_csv("../../data/interim/knn/knn_train.csv")
df_test = pd.read_csv("../../data/interim/knn/knn_test.csv")
df_val = pd.read_csv("../../data/interim/knn/knn_val.csv")

# find_best_column_combination(df_train, df_test, df_val)
# print(df_train['track_genre'])







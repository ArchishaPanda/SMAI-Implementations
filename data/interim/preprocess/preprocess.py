import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('../../../data/external/spotify.csv')

def split(path_to_csv):
    df = pd.read_csv(path_to_csv)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    train_size = int(0.8 * len(df))
    val_size = int(0.1 * len(df))
    test_size = len(df) - train_size - val_size

    train_df = df[:train_size]
    val_df = df[train_size:train_size + val_size]
    test_df = df[train_size + val_size:]

    train_df = train_df.to_csv("../knn/knn_train.csv",index=False)
    test_df = test_df.to_csv("../knn/knn_test.csv",index=False)
    val_df = val_df.to_csv("../knn/knn_val.csv",index=False)


# Step 1: Identify and drop irrelevant features
df = df.drop(['track_id', 'track_name', 'album_name', 'artists'], axis=1)

# Step 2. Label Encode 'track_genre' and 'explicit'
def label_encode(column):
    unique_vals = sorted(column.unique())
    label_map = {val: idx for idx, val in enumerate(unique_vals)}
    return column.map(label_map), label_map

df['track_genre'], genre_label_map = label_encode(df['track_genre'])
df['explicit'], explicit_label_map = label_encode(df['explicit'])

# Step 3. Normalize numerical features
def normalize(column):
    return (column - column.mean()) / column.std()

numerical_features = ['popularity', 'duration_ms', 'danceability', 'energy', 'key',
                      'loudness', 'speechiness', 'acousticness', 
                      'instrumentalness', 'liveness', 'valence', 
                      'tempo', 'time_signature']

for feature in numerical_features:
    df[feature] = normalize(df[feature])

df = df.drop(columns=['Unnamed: 0'])
df.to_csv('../knn/pre_processed.csv', index=False)

split("../knn/pre_processed.csv")
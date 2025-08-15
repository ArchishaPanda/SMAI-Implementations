import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df_test = pd.read_csv('../../external/spotify-2/test.csv')
df_train = pd.read_csv('../../external/spotify-2/train.csv')
df_validate = pd.read_csv('../../external/spotify-2/validate.csv')

combined_data = pd.concat([df_train, df_test, df_validate], ignore_index=True)


# Step 1: Identify and drop irrelevant features
# df_test = df_test.drop(['track_id', 'track_name', 'album_name', 'artists'], axis=1)
# df_train = df_train.drop(['track_id', 'track_name', 'album_name', 'artists'], axis=1)
# df_validate = df_validate.drop(['track_id', 'track_name', 'album_name', 'artists'], axis=1)
combined_data = combined_data.drop(['track_id', 'track_name', 'album_name', 'artists'], axis=1)


# Step 2. Label Encode 'track_genre' and 'explicit'
def label_encode(column):
    unique_vals = sorted(column.unique())
    label_map = {val: idx for idx, val in enumerate(unique_vals)}
    return column.map(label_map), label_map

combined_data['track_genre'], genre_label_map = label_encode(combined_data['track_genre'])
combined_data['explicit'], explicit_label_map = label_encode(combined_data['explicit'])

# df_train['track_genre'], genre_label_map = label_encode(df_train['track_genre'])
# df_train['explicit'], explicit_label_map = label_encode(df_train['explicit'])

# df_validate['track_genre'], genre_label_map = label_encode(df_validate['track_genre'])
# df_validate['explicit'], explicit_label_map = label_encode(df_validate['explicit'])

# Step 3. Normalize numerical features
def normalize(column):
    return (column - column.mean()) / column.std()

numerical_features = ['popularity', 'duration_ms', 'danceability', 'energy', 'key',
                      'loudness', 'speechiness', 'acousticness', 
                      'instrumentalness', 'liveness', 'valence', 
                      'tempo', 'time_signature']

for feature in numerical_features:
    # df_test[feature] = normalize(df_test[feature])
    # df_train[feature] = normalize(df_train[feature])
    # df_validate[feature] = normalize(df_validate[feature])
    combined_data[feature] = normalize(combined_data[feature])


# df_test = df_test.drop(columns=['Unnamed: 0'])
# df_train = df_train.drop(columns=['Unnamed: 0'])
# df_validate = df_validate.drop(columns=['Unnamed: 0'])
    
combined_data = combined_data.drop(columns=['Unnamed: 0'])

# df_test.to_csv('../spotify_2/pre_processed_test.csv', index=False)
# df_train.to_csv('../spotify_2/pre_processed_train.csv', index=False)
# df_validate.to_csv('../spotify_2/pre_processed_validate.csv', index=False)

combined_data.to_csv('../spotify_2/pre_processed_combined.csv', index=False)
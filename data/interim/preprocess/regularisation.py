import pandas as pd

def split(path_to_csv):
    df = pd.read_csv(path_to_csv)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    train_size = int(0.8 * len(df))
    val_size = int(0.1 * len(df))
    test_size = len(df) - train_size - val_size

    train_df = df[:train_size]
    val_df = df[train_size:train_size + val_size]
    test_df = df[train_size + val_size:]

    train_df = train_df.to_csv("../regularization/regularize_train.csv",index=False)
    val_df = val_df.to_csv("../regularization/regularize_val.csv",index=False)    
    test_df = test_df.to_csv("../regularization/regularize_test.csv",index=False)

split('../../external/regularisation.csv')
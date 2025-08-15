import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset to a dataframe
df = pd.read_csv('../../data/interim/knn/knn_train.csv')

def plot_categorical_bars(df, categorical_columns):
    for column in categorical_columns:
        plt.figure(figsize=(20, 6))
        sns.countplot(data=df, x=column, palette='viridis')
        plt.title(f'Distribution of {column}', fontsize=16)
        plt.xlabel(column, fontsize=14)
        plt.ylabel('Count', fontsize=14)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"figures/heatmaps/{column}_distribution.png")

def create_histogram(column,bins,color,save_path):
    """The function plots a histogram to show distribution of a numerical features in dataset.
    Arguments:
        column: Feature we want to plot
        bins: Number of bins
        color: Specifies color of histogram
        save_path: Path for saving the final graph
        
    Returns:
        Saved figure of histogram"""
       
    plt.figure(figsize=(10,6))
    plt.hist(df[column],bins=bins,color=color,edgecolor='black')
    plt.title(f'Distribution of {column}')
    plt.xlabel(column)
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig(save_path)

def plot_heat_maps():
    df = pd.read_csv('../../data/interim/spotify_2/pre_processed_train.csv')

    corr_matrix = df.corr()
    plt.figure(figsize=(20, 15))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Feature Correlation Matrix', fontsize=16)
    plt.savefig("figures/spotify2/heatmap.png")

def plot_violin_plots(features, data, output_path):
    num_features = len(features)
    cols = 4  # Number of columns in the subplot grid
    rows = (num_features // cols) + (num_features % cols > 0)  # Calculate rows needed
    
    plt.figure(figsize=(cols * 6, rows * 6))
    
    for i, feature in enumerate(features):
        plt.subplot(rows, cols, i + 1)
        sns.violinplot(y=feature, data=data)
        plt.title(f'Distribution of {feature}')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_box_plots(features, data, output_path):
    num_features = len(features)
    cols = 4  # Number of columns in the subplot grid
    rows = (num_features // cols) + (num_features % cols > 0)  # Calculate rows needed
    
    plt.figure(figsize=(cols * 6, rows * 6))
    
    for i, feature in enumerate(features):
        plt.subplot(rows, cols, i + 1)
        sns.boxplot(y=feature, data=data)
        plt.title(f'Distribution of {feature}')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_violin_plots_against_genres(numerical_columns, genre_column, data, output_dir):
    """Plots violin plots for all numerical features against track genres.
    
    Arguments:
        numerical_columns: List of numerical feature names.
        genre_column: Name of the column containing track genres.
        data: The dataset containing the features and genres.
        output_dir: Directory to save the violin plots.
        
    Returns:
        Saves violin plots for each feature against track genres.
    """
    for feature in numerical_columns:
        plt.figure(figsize=(20, 15))
        sns.violinplot(x=genre_column, y=feature, data=data, palette='Set3')
        plt.xticks(rotation=90)
        plt.title(f'Distribution of {feature} by {genre_column}', fontsize=16)
        plt.xlabel(genre_column, fontsize=14)
        plt.ylabel(feature, fontsize=14)
        plt.grid(True, linestyle='--', alpha=0.6)
        
        output_path = f"{output_dir}/{feature}_vs_{genre_column}.png"
        plt.savefig(output_path)
        plt.close()

numerical_columns = ['popularity', 'duration_ms', 'danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 
                     'instrumentalness', 'liveness', 'valence', 'tempo', 'key']
categorical_columns = ['explicit', 'mode', 'time_signature', 'track_genre']   


# plot_heat_maps()
# plot_violin_plots(numerical_columns,df,"figures/spotify2/violin_plots.png")
# plot_box_plots(numerical_columns,df,"figures/spotify2/box_plots.png")
# plot_violin_plots_against_genres(numerical_columns,'track_genre',df,"figures/spotify2/")
plot_categorical_bars(df,categorical_columns)
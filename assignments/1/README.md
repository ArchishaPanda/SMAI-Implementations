# Assignment 1 Report

# kNN Classification Report

# K- Nearest Neighbors

## Exploratory Data Analysis

### Task 1

There are multiple features in the dataset however features like track_ids, artists, album_name and track_name do not contribute to prediction on the track_genre and hence can be dropped.

For analyzing the distribution of a particular feature in a dataset including identification of outliers, skewed data, we can use violin and box plots.

Individual features have also been visualized as histograms however it is not being included in this report.

![violin_plots.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/violin_plots.png)

![box_plots.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/box_plots.png)

Analysis Of Individual Features Based On Above Plots

1. Popularity
    
    We can see the values range from 0 to 100. There are many songs with very low popularity around 0. Further data is evenly distributed from popularity of 20 to 80 with median lying in the range 20-40 as is seen in box and violin plot.
    
2. duration_ms
    
    Most of the values are less than 1000 seconds. However there are many outliers with duration as long as 5000 seconds.
    
3. Danceability
    
    Values range from 0 to 1 with most songs lying around 0.6. This also has certain outliers with very low danceability below 0.1 as can be seen from the box plot.
    
4. Energy
    
    Energy showed skewed data with maximum songs being high in energy. Median is around 0.7 while data ranges from 0 to 1. There are no significant outliers.
    
5. Loudness
    
    Values in the dataset given are negative ranging from -50 to 0
    
6. Speechiness
    
    Most of the data lies between 0 to 0.2. However there are many outliers. The data is very skewed as can be seen from the violin plot.
    
7. Acousticness
    
    Most of the songs have this value to be close to 0. Median is around 0.2. There are no outliers.
    
8. Instrumentaliness
    
    Most data points are limited to a very small range between 0 to 0.1. The data is skewed with respect to this feature.
    
9. Liveness
    
    Data mostly lies between 0.1 to 0.3. This also has few outliers beyond 0.5.
    
10. Valence
    
    Data distribution is fairly symmetric with median around 0.45.
    
11. Tempo
    
    Data is mostly ranged between 100 to 150 with median around 125. There are a few outliers.
    
12. Key
    
    Most data points between 2 to 8 with a symmetric distribution as can be seen from the violin plot. 
    

Dependency Of Features With Track Genre

![acousticness_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/acousticness_vs_track_genre.png)

![danceability_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/danceability_vs_track_genre.png)

![duration_ms_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/duration_ms_vs_track_genre.png)

![energy_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/energy_vs_track_genre.png)

![instrumentalness_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/instrumentalness_vs_track_genre.png)

![key_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/key_vs_track_genre.png)

![liveness_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/liveness_vs_track_genre.png)

![loudness_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/loudness_vs_track_genre.png)

![popularity_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/popularity_vs_track_genre.png)

![speechiness_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/speechiness_vs_track_genre.png)

![tempo_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/tempo_vs_track_genre.png)

![valence_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/valence_vs_track_genre.png)

Plotting such dependency diagrams tells us how much a feature affects the target column. In above plots we see that features like tempo, speechiness, loudness, key, duration have their medians aligned along genres. Hence genre does not have a very high dependence on these features. 

However features like acousticness, danceability, liveness, energy, instrumentalness to some extent, popularity and valence have a higher divergence. Hence the dependency of genre on these features is more compared to the ones mentioned above.

Such dependence can also be gauged using a heat map as below.

![heatmap.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/heatmap.png)

According to this heatmap, some features in order of importance could be acousticness, valence, liveness, popularity. 

## KNN Implementation

This assignment required us to implement KNN algorithm from scratch.

The dataset given is that of spotify. For predicting genre of any song, we follow the steps below:

1. Preprocessing the data
    
    ```makefile
    numerical_features = ['popularity', 'duration_ms', 'danceability', 'energy', 'key',
                          'loudness', 'speechiness', 'acousticness', 
                          'instrumentalness', 'liveness', 'valence', 
                          'tempo', 'time_signature']
    ```
    
    Preprocessing the data includes dropping non-numerical columns like ['track_id', 'track_name', 'album_name', 'artists']. Next we label encode the track genres to values between 0 to 114 since there are 114 genres. We further need to normalize the numerical features so that all of them are treated equally and their magnitude or range does not make them weighted in the distance computation. 
    
    We normalize the column using Gaussian Normalization.
    

$$
X_{\text{norm}} = \frac{X - \mu}{\sigma}
$$

1. Training the Model
    
    For training the model, we split the data into train, test and validation set in the ratio (80:10:10).
    
    ```makefile
        knn_object = knn.InitialKNN(k, distance_metric)
        knn_object.fit(X_train, y_train)
        predictions = knn_object.predict(X_test)
    ```
    

In the predict function, we compute the distance of each test point from all the train points using the distance metric chosen. By default we use the euclidean distance. Following this, the k-nearest neighbors are found and the genre most popular in these neighbors is declared as the genre for that test point.

**Optimization**

Optimization can be done by computing the test points by dividing them into batches of nominal size such that the batch_size*train_points can be processed in memory at once. For this batch, the distance in computed in parallel for all test points with train points. When the batch is computed, we have distance of all test in batch from all train samples. The parallelization becomes possible through computing distance of all test points with train points feature wise. More optimization can be achieved by threading by computing multiple batches at once on different threads.

1. Testing The Model
    
    The model is evaluated using evaluation metrics like accuracy, precision, recall and f1 score.
    

## Hyperparameter Tuning

The kNN model has 2 main hyperparameters that is k and distance_metric.

After running the model on k values from 1 to 25 and further on 50, 100 and 200, it is observed that the accuracy continuously increases till k=125 which achieves an accuracy of 25.84%. Following this, accuracy starts decreasing.

The best distance metric is undoubtedly Manhattan followed by euclidean and lastly cosine with least accuracy. Similar trend is seen across distance metrics for precision, recall and f1_score as well.

Hence the best {k,distance_metric} pair is {125,’manhattan’}.

Top k such pairs along with their accuracies according to k values run above are as follows:

```makefile
125, Manhattan -> 25.84%
100, Manhattan -> 25.75%
50, Manhattan -> 25.67%
25, Manhattan -> 25.64%
24, Manhattan -> 25.56%
20, Manhattan -> 25.53%
21, Manhattan -> 25.50%
150, Manhattan -> 25.49%
23, Manhattan -> 25.48%
22, Manhattan -> 25.39%
```

As can be seen, the number of neighbors we take does not have a very drastic effect on the accuracy.

Run following command to obtain this:

```makefile
print(extract_top_10_pairs("knn_metrics_results.txt"))
```

Note: I have used code given by LLM for this as it was supposed to extract distance metrics from a text file. The code makes use of re(regular expressions) and heapq for finding top 10.

### k vs accuracy for Manhattan Distance

![accuracy_vs_k.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/accuracy_vs_k.png)

### Effect Of Dropping Columns

```makefile
Column dropped: acousticness
Accuracy: 0.2481578947368421

Column dropped: valence
Accuracy: 0.25149122807017543

Column dropped: liveness
Accuracy: 0.265

Column dropped: popularity
Accuracy: 0.19210526315789472

Column dropped: duration_ms
Accuracy: 0.23710526315789474

Column dropped: explicit
Accuracy: 0.2528947368421053

Column dropped: danceability
Accuracy: 0.24421052631578946

Column dropped: energy
Accuracy: 0.25473684210526315

Column dropped: speechiness
Accuracy: 0.2528947368421053

Column dropped: key
Accuracy: 0.2644736842105263

Column dropped: loudness
Accuracy: 0.25280701754385965

Column dropped: instrumentalness
Accuracy: 0.24894736842105264

Column dropped: tempo
Accuracy: 0.24201754385964913

Column dropped: time_signature
Accuracy: 0.2575438596491228
```

From above data we can see that accuracy greatly decreases when we remove columns like popularity, acousticness, duration, tempo, danceability and instrumentalness. All these features have a relatively high magnitude of correlation factor in the heatmap. 

For example: Explicit and Energy have similar magnitudes in heatmap (0.5 and 0.6). We can see that dropping both of them one by one gives similar accuracies.

We can also see that removing certain columns like key and mode increases the accuracy since they are almost binary as can be seen from violin plots and not very categorical hence not contributing to prediction.

Some features are ambiguous in the heatmap say danceability correlation is 0 in the heatmap but in reality the accuracy falls on removing that column.

Hence data exploration gives us a fair idea on the contribution of every feature to prediciton column however we cannot be very sure of the results unless dropped and checked like we did in the above exercise.

## Trying All Possible Combination

```makefile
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
```

Combination ['popularity', 'duration_ms', 'explicit', 'danceability', 'energy', 'key', 'loudness'] gives 19% accuracy which is excellent considering that overall model accuracy is 25.84% at max for k=25.
Combination ['popularity', 'duration_ms', 'explicit', 'danceability', 'energy', 'loudness', 'instrumentalness'] gives 22.4% accuracy.

Running all combinations will take 2^15 order of time, hence I have run only till combinations of size of. All the results are present in 'knn_drop_effect.txt'.

### Inference Times Across Models

Time is measured for k = 3 and Manhattan distance for all models. Batch size is considered as 50 for Best and Optimized KNN.

![inference_vs_time.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/inference_vs_time.png)

```makefile
Values precisely are:
InitialKNN - 2755.7223 seconds
BestKNN - 150.1650
OptimizedKNN - 167.3441
DefaultKNN - 17.3412
```

## Inference Time versus Train Data Size

![inference_vs_train_size.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/inference_vs_train_size.png)

The BestKNN and OptimizedKNN overlap each other since BestKNN is the same as OptimizedKNN only with the k,distance metric tuned to an optimal value.

From the above graph it is clear that the initialKNN model which is characterized by linear processing of test and train samples is very inefficient in comparison to OptimizedKNN and Default sklearnKNN. The simple technique of batching has increased the efficiency to manifolds. Another remarkable feature is that as the train size increases, initialKNN starts performing worse in comparision to other knn models. Thus clearly performance of initialKNN is a function of the training set size. Other models’ performances are fairly independent of the size of training dataset.

# Spotify-2

```makefile
k = 125, Distance metric: 'manhattan'  
Accuracy: 0.2542852094009542
Precision: 0.24680140155923586
Recall: 0.25556586430964323
F1 Score: 0.22794865683056226
```

Data Exploration On This Dataset shows that the distribution of data is almost the same as the Spotify1 dataset.

![heatmap.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/heatmap%201.png)

![heatmap.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/heatmap%202.png)

Figure1: HeatMap for Spotify                                       Figure2: Heatmap for Spotify2

Both of the heatmaps have nearly same values.

![violin_plots.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/violin_plots%201.png)

![box_plots.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/box_plots%201.png)

Violin and Box plots also reveal that both datasets have the same distribution of features.

![track_genre_distribution.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/track_genre_distribution.png)

The track genre distribution is Spotify2 dataset is also very uniform same as in case of Spotify which had 1000 tracks of each genre.

Plotting the track genre vs feature violin plots also resemble to Spotify dataset.

For example: Acousticness of Spotify2. It is very similar to Spotify1.

![acousticness_vs_track_genre.png](kNN%20Classification%20Report%20c4269e34e082425eb8247d79c29ff15b/acousticness_vs_track_genre%201.png)

Considering all the above observations, our model should perform equally well on this dataset as well.

However, running the model on default sklearn as well as out own BestKNN gives 12-13% accuracy only. Since sklearn is also giving this same accuracy, the changing factor might be the preprocessing. There are 2 ways to go about preprocessing. One is to preprocess train,test and val separately or we can concatenate them and then preprocess. Preprocessing separately will change label encodings in all 3 files and give faulty results in testing. Hence concatenating and then preprocessing is important.

# Linear Regression Report

# Linear Regression

## Simple Regression

Visualization of Train, Test and Val Split of Regression Dataset

![regression_data_split.png](figures/lin_reg/data_vis/regression_data_split.png)

### Degree 1 Fitting

$$
y=b_0+b_1x
$$

```python
For Train Set
MSE:0.3736248020441241
Standard Deviation:0.6112485599525974
Variance:0.3736247915669485
For Test Set
MSE:0.2547211913555295
Standard Deviation:0.5046991097233375
Variance:0.25329067109435227
For Val Set
MSE:0.2702814558531246
Standard Deviation:0.5198860027478376
Variance:0.24662696400179224
```

![lin_reg_result.png](figures/lin_reg/lin_reg_result.png)

### Experimenting With Learning Rates

```python
			Learning Rate, MSE, Standard Deviation, Varaince
Train	1e-06,1.8486488255632725,1.3596502585456571,1.2500982672076684
Test	1e-06,1.3295162793460054,1.1530465208941074,0.8470981959843062
Val		1e-06,1.245917269600652,1.1162066428760635,0.8348806087229242
Train	0.0001,1.564061573305364,1.2506244733353669,1.1528405068436758
Test	0.0001,1.0837473929308925,1.0410318885273844,0.7601584133477898
Val		0.0001,1.0200922706797229,1.009996173596575,0.7625316261158572
Train	0.01,**0.3736248020441241**,0.6112485599525974,0.3736247915669485
Test	0.01,**0.2547211913555295**,0.5046991097233375,0.25329067109435227
Val   0.01,**0.2702814558531246**,0.5198860027478376,0.24662696400179224
Train	0.1,0.37362317896448816,0.6112472322755238,0.3736231789640875
Test	0.1,0.25525198312548963,0.5052246857839486,0.25381722629770687
Val		0.1,0.2704978757677125,0.5200941028003611,0.24680320554448265
Train	1,2.5153306770484268e+22,158597940624.9787,1.623586056909792e+20
Test	1,2.5679354017958804e+22,160247789432.36255,1.825035796788742e+20
Val		1,2.503231273227047e+22,158216031843.3959,1.3333534180293276e+20
```

From above data, it can be seen that model performs best for learning rate **0.01**.

### Degree > 1

### Comparing With Different Learning Rates and k

Given the data, the best learning rate and k combination is **0.01** and **21**.

![poly_reg_result.png](figures/lin_reg/poly_reg_result.png)

```python
  		Degree,Learning Rate, MSE, Standard Deviation, Variance
Train 21,0.01,0.020381203448210976,0.14276275231379848,0.020357753690851136
Test  21,0.01,0.010948071033896637,0.10463303031976393,0.010504445581171366
Val   21,0.01,0.01603041675852949,0.12661128211391548,0.015510431843222571
```

### Parameters of Best Model

```python
k: 21
Learning Rate: 0.01
Coefficients: [ 0.49996866  1.00792893  0.90220559  0.66515019  0.69068787  0.47229698
  0.50420579  0.35015198  0.36309359  0.26961701  0.25702165  0.21614995
  0.17576727  0.18143438  0.11176582  0.16034958  0.05961761  0.1496133
  0.01543162  0.14708853 -0.02366152  0.15139597]
```

### Initialization Matters

If we start with a completely opposite curve, convergence takes longer than if we start with a curve somewhat shaped like our train dataset. This can be demonstrated by comparing the MSE after a certain number of epochs in the good and bad initialization.

$$
y = x^5
-5x^4-10x^3+4x^2+3x-2
$$

![iteration_0060.png](figures/lin_reg/iteration_0060.png)

$$
y=x^5
$$

![iteration_0060.png](figures/lin_reg/iteration_0060%201.png)

For the bad initialization, MSE is 8 after 60 epochs while for the good initialization it is less than 0.6 after 60 epochs. This clearly shows that the good initialization is closer to convergence.

## Regularization

### Visualizing Training Dataset

![regularisation_data_split.png](figures/lin_reg/data_vis/regularisation_data_split.png)

### Without Regularization

![all_degrees_plot.png](figures/lin_reg/regularisation/without_reg/all_degrees_plot.png)

![overfit_demo.png](figures/lin_reg/regularisation/without_reg/overfit_demo.png)

### With L1 Regularization

![all_degrees_plot.png](figures/lin_reg/regularisation/L1_reg/all_degrees_plot.png)

![overfit_demo.png](figures/lin_reg/regularisation/L1_reg/overfit_demo.png)

### With L2 Regularization

![all_degrees_plot.png](figures/lin_reg/regularisation/L2_reg/all_degrees_plot.png)

![overfit_demo.png](figures/lin_reg/regularisation/L2_reg/overfit_demo.png)

From the MSE versus Degree Curve, we can see that L1 regularization does a better job for this dataset to reduce overfitting. However both the regularization techniques clearly do reduce overfitting in above case.

# Assignment 4 Report

# Classification Using CNN

Task: Use CNN to predict the number of digits in a given image using both classification and regression techniques

## Data Loading and Preprocessing

**`load_mnist_data()`**: Designed to load the MNIST dataset from a specified directory containing separate folders for training, validation, and test sets.The function defines an inner helper function, `load_split_data`, to load image data and labels for a given split (such as training, validation, or test) based on the folder structure. Processing steps are:

- Initializes empty lists `images` and `labels` to store the data.
- Iterates through each subfolder within `split_dir`. Each subfolder name represents a digit label (e.g., '0', '1', etc.).
- For each subfolder:
    - Converts the subfolder name to a label.
        - The `label` is the length of the subfolder name.
        - To handle the digit `0` correctly, if the folder name is '0' and `label` is calculated as 1, it resets `label` to 0.
    - Reads each image within the subfolder:
        - Uses OpenCV (`cv2.imread`) to load images in grayscale mode.
        - Appends each valid image and its corresponding label to the `images` and `labels` lists.
- Converts the lists `images` and `labels` to numpy arrays for easier manipulation and returns them.

**`MultiMNISTDataset`:** This class enables PyTorch data loaders to retrieve image-label pairs from the Multi-MNIST dataset in a format suitable for deep learning models. This custom structure allows flexibility with transformations, making it straightforward to handle preprocessing before feeding data into a model.

The output from this class is used by **DataLoader** module ****to create dataloaders for training and evaluation purposes.

### Preprocessing Workflow

```python
# Load data
train_data, val_data, test_data = load_mnist_data('../../data/external/double_mnist')

# Create dataset instances
train_dataset = MultiMNISTDataset(train_data[0], train_data[1])
val_dataset = MultiMNISTDataset(val_data[0], val_data[1])
test_dataset = MultiMNISTDataset(test_data[0], test_data[1])

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
```

As we can see above, first the dataset is processed to create images and label pair for model training and testing purposes. After that it is organized to a format suitable for deep learning models using the MultiMNISTDataset class which also converts the data into tensors and adds a channel dimension for feature maps which the CNN will produce. Finally this dataset is fed into Dataloader which will load the dataset for training, validation and testing purposes in batches of 32.

Note that ***shuffle=True*** for train and ***shuffle=False*** for test and validation. This is because we want to shuffle the training data for every epoch so that model doesn’t rely on specific ordering of samples. It is false for validation and testing so that we get consistent evaluation.

## Implement the CNN Class

The CNN class has been implemented for a maximum of 3 convolutional layers. The workflow of the CNN network is as follows:

For 1 convolutional layer:

```markdown
Conv2D → BatchNorm -> ReLU → MaxPool → Dropout → Fully Connected Layer → Softmax
```

For 2 convolutional layers:

```markdown
Conv2D -> BatchNorm → ReLU → MaxPool → Conv2D -> BatchNorm → ReLU → MaxPool → Fully Connected Layer → Softmax
```

For 3 convolutional layers:

```markdown
Conv2D -> BatchNorm → ReLU → MaxPool → Conv2D -> BatchNorm → ReLU → MaxPool -> Conv2D -> BatchNorm → ReLU → MaxPool → Fully Connected Layer → Softmax
```

For each convolutional layer, the number of feature maps is doubled and the dimensionality of image is halved due to maxpool.

For classification, a final softmax is added while for regression this step is omitted.

Moreover for regression, the number of outputs after fully connected layer is 1 as opposed to number of classes in case of classification.

### Classification

```python
batch_size = 32
num_epochs = 10
learning_rate = 0.0001

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Training on {device}')

model = CNN(num_conv_layers=3).to(device)
criteria = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

for epoch in range(num_epochs):
    train_loss, train_acc, _, _ = train(model, train_loader, optimizer, criteria, device)
    val_loss, val_acc, _, _ = validate(model, val_loader, criteria, device)
    print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
```

```python
Training on cuda
Epoch 1/10, Train Loss: 0.8796, Train Acc: 87.08%, Val Loss: 0.8056, Val Acc: 94.10%
Epoch 2/10, Train Loss: 0.8183, Train Acc: 92.63%, Val Loss: 0.8030, Val Acc: 94.17%
Epoch 3/10, Train Loss: 0.8153, Train Acc: 92.75%, Val Loss: 0.8007, Val Acc: 94.40%
Epoch 4/10, Train Loss: 0.8136, Train Acc: 92.88%, Val Loss: 0.7996, Val Acc: 94.53%
Epoch 5/10, Train Loss: 0.8126, Train Acc: 92.98%, Val Loss: 0.7987, Val Acc: 94.53%
Epoch 6/10, Train Loss: 0.8112, Train Acc: 93.12%, Val Loss: 0.7937, Val Acc: 95.03%
Epoch 7/10, Train Loss: 0.7605, Train Acc: 98.75%, Val Loss: 0.7464, Val Acc: 99.97%
Epoch 8/10, Train Loss: 0.7483, Train Acc: 99.80%, Val Loss: 0.7448, Val Acc: 99.97%
Epoch 9/10, Train Loss: 0.7473, Train Acc: 99.79%, Val Loss: 0.7446, Val Acc: 99.97%
Epoch 10/10, Train Loss: 0.7460, Train Acc: 99.90%, Val Loss: 0.7445, Val Acc: 99.97%
```

### Regression

```python
batch_size = 32
num_epochs = 10
learning_rate = 0.001

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Training on {device}')

model = CNN(task='regression',num_conv_layers=1).to(device)
criteria = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

for epoch in range(num_epochs):
    train_loss, _, _ = train_regression(model, train_loader, optimizer, criteria, device)
    val_loss, _, _ = validate_regression(model, val_loader, criteria, device)
    print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
```

```python
Training on cuda
Epoch 1/10, Train Loss: 4.5451, Val Loss: 0.2159
Epoch 2/10, Train Loss: 1.0616, Val Loss: 0.0705
Epoch 3/10, Train Loss: 0.4550, Val Loss: 0.0400
Epoch 4/10, Train Loss: 0.2284, Val Loss: 0.0247
Epoch 5/10, Train Loss: 0.1487, Val Loss: 0.0194
Epoch 6/10, Train Loss: 0.1073, Val Loss: 0.0171
Epoch 7/10, Train Loss: 0.0857, Val Loss: 0.0148
Epoch 8/10, Train Loss: 0.0740, Val Loss: 0.0154
Epoch 9/10, Train Loss: 0.0647, Val Loss: 0.0129
Epoch 10/10, Train Loss: 0.0599, Val Loss: 0.0144
```

## Hyperparameter Tuning

### Classification

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%201.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%202.png)

### Top 5 Models

```python
Name,dropout_rate,epochs,learning_rate,num_conv_layers,optimizer,epoch,train_accuracy,train_loss,val_accuracy,val_loss

lr_0.0001_dropout_0.2_conv_3_opt_adam,0.2,10,0.0001,3,adam,10,0.9999206349206348,0.7449201799286198,0.9996666666666668,0.7446240833465089
lr_0.0001_dropout_0.5_conv_3_opt_adam,0.5,10,0.0001,3,adam,10,0.9996825396825396,0.7457039147464152,0.9996666666666668,0.7445680752713629
lr_0.0001_dropout_0.2_conv_2_opt_adam,0.2,10,0.0001,2,adam,10,0.9992063492063492,0.7458695415312868,0.9986666666666668,0.7463370054326159
lr_0.001_dropout_0.5_conv_3_opt_adam,0.5,10,0.001,3,adam,10,0.9584920634920636,0.7852382511656901,0.9663333333333334,0.7772923314825018
lr_0.001_dropout_0.2_conv_2_opt_adam,0.2,10,0.001,2,adam,10,0.9536507936507936,0.7898462030488222,0.9653333333333334,0.7781982840375697
```

### Best Model

```python
Hyperparameters
	Learning Rate: 0.0001
	Dropout: 0.2
	Convolutional Layers: 3
	Optimizer: Adam
	
Results
	Train accuracy: 0.9999206349206348
	Train loss: 0.7449201799286198
	
	Val accuracy: 0.9996666666666668
	Val loss: 0.7446240833465089
	
	Test Loss: 0.7450
	Test Acc: 1.0
```

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%203.png)

The accuracy as can be seen above is very high indicating that the CNN model has properly learned the underlying features for predicting the number of digits in an image and excels at this task. This excellence is understood as for predicting the number of digits, we only need to identify distinct regions of white pixels in a black background, which is not a complicated task compared to the potential of CNNs.

### Regression

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%204.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%205.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%206.png)

### Top 5 Models

```python
Name,dropout_rate,epochs,learning_rate,num_conv_layers,optimizer,epoch,train_loss,val_loss

lr_0.001_dropout_0.2_conv_3_opt_adam,0.2,10,0.001,3,adam,10,0.0215401308242288,0.0092583451648564
lr_0.0001_dropout_0.5_conv_3_opt_adam,0.5,10,0.0001,3,adam,10,0.0431169020153846,0.0144700982924947
lr_0.0001_dropout_0.2_conv_3_opt_adam,0.2,10,0.0001,3,adam,10,0.0334095092736146,0.0184673776830288
lr_0.001_dropout_0.5_conv_2_opt_sgd,0.5,10,0.001,2,sgd,10,0.0463907195699547,0.0253007330911907
lr_0.0001_dropout_0.5_conv_2_opt_adam,0.5,10,0.0001,2,adam,10,0.064409441848848,0.0351593662845961
```

### Best Model

```python
Hyperparameters
	Learning Rate: 0.001
	Dropout: 0.2
	Convolutional Layers: 3
	Optimizer: Adam
	
Results
	Train loss: 0.0215401308242288
	Val loss: 0.0092583451648564
	Test Loss: 0.0027
```

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%207.png)

Similar to classification, regression also performs very well on the given data.

```python
y_true_test = np.array(y_true_test)
y_pred_test = np.array(y_pred_test)
y_true_val = np.array(y_true_val)
y_pred_val = np.array(y_pred_val)

# Print actual predictions
print("Test True Labels:", y_true_test)
print("Test Predicted Labels:", y_pred_test)

print("Validation True Labels:", y_true_val)
print("Validation Predicted Labels:", y_pred_val)

# Round the predictions to the nearest integer
y_pred_test = np.round(y_pred_test)
y_pred_val = np.round(y_pred_val)

# Calculate accuracy by matching labels exactly
test_accuracy = np.mean(y_true_test == y_pred_test)
val_accuracy = np.mean(y_true_val == y_pred_val)

print(f"Test Accuracy: {test_accuracy:.2f}")
print(f"Validation Accuracy: {val_accuracy:.2f}")
```

```python
Test True Labels: [2. 2. 2. ... 3. 3. 3.]
Test Predicted Labels: [2.2291343 1.9980315 2.078712  ... 3.2852194 3.254818  3.3602045]
Validation True Labels: [3. 3. 3. ... 3. 3. 3.]
Validation Predicted Labels: [3.228376  3.1063166 3.341656  ... 3.2780056 3.3092694 3.2199354]
Test Accuracy: 1.00
Validation Accuracy: 1.00
```

As can be seen above, on taking the predictions from regression and rounding it to the nearest integer, we get a 100% accuracy similar to classification results.

## Feature map Visualization

The feature maps have been captured after every block of the CNN model where one block comprises of [conv2d → BatchNorm → ReLU → MaxPool]. The CNN network I have used comprises of 3 blocks, giving 16,32 and 64 feature maps respectively. The feature maps after every block have been plotted for 3 images( with 1,2 and 3 digits).

### Image 1

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%208.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%209.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2010.png)

### Image 2

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2011.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2012.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2013.png)

### Image 3

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2014.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2015.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2016.png)

### Inference

Understanding what each block learns and within that what each feature map learns can be challenging to decipher. However the following can still be inferred (with reference to feature maps of last image):

- Layer 1
    1. **Edge Detectors (1, 2, 3, 7, 10, 11, 14, 16):** Several maps seem to be detecting edges at various orientations, including horizontal, vertical, and diagonal edges. These maps form the foundation for recognizing shapes and patterns in subsequent layers.
    2. **Corner/Junction Detectors (4, 12):** Some maps appear to be sensitive to corners or junctions of lines, indicating the network's ability to identify spatial relationships between edges.
    
    **Overall, layer 1 feature maps suggest that the network is learning to extract basic low-level features like edges and corners. These features will be combined and processed by subsequent layers to form more complex representations.**
    
- Layer 2
    1. **Edge Detectors:** Several maps seem to be detecting edges at various orientations, including horizontal, vertical, and diagonal edges. These maps likely build upon the edge detection capabilities of layer 1.
    2. **Corner/Junction Detectors:** Some maps appear to be sensitive to corners or junctions of lines, indicating the network's ability to recognize spatial relationships between edges.
    3. **Pattern Detectors:** A few maps seem to respond to specific patterns, such as crosses, squares, or more complex arrangements of lines. These maps might be starting to capture the structural characteristics of digits.
    
    **Overall, layer 2 feature maps suggest that the network is learning to extract more sophisticated features, which are crucial for accurately recognizing and counting digits in the input images.**
    
- Layer 3
    1. **Digit-Specific Detectors:** Some maps might be highly sensitive to specific digits or parts of digits, such as loops, lines, or curves.
    2. **Spatial Relationship Detectors:** Other maps could be detecting spatial relationships between features learned in previous layers, helping the network understand the overall structure of the digit.
    3. **Abstract Feature Detectors:** Some maps might be capturing more abstract features that are difficult to interpret visually, but are crucial for accurate classification.
    
    **Overall, layer 3 feature maps demonstrate the network's ability to learn highly complex and abstract representations of digits. These representations are essential for making accurate predictions about the number of digits in the input image.**
    

# Multi Label Classification

## Data Loading and Preprocessing

**`load_mnist_data()`:** Does the same function as before but this time the label is the digits present in the subfolder name. These labels are further one-hot-encoded for training purposes.

### Preprocessing Workflow

```python
# Load data
train_data_multi, val_data_multi, test_data_multi = load_mnist_data_multi('../../data/external/double_mnist')

# One hot encoding of labels
train_labels_multi = one_hot_encode_labels(train_data_multi[1])
val_labels_multi = one_hot_encode_labels(val_data_multi[1])
test_labels_multi = one_hot_encode_labels(test_data_multi[1])

# Create dataset instances
train_dataset_multi = MultiMNISTDataset(train_data[0], train_labels_multi)
val_dataset_multi = MultiMNISTDataset(val_data[0], val_labels_multi)
test_dataset_multi = MultiMNISTDataset(test_data[0], test_labels_multi)

# Create DataLoaders
train_loader_multi = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader_multi = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader_multi = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
```

## Implement the MultiLabelCNN Class

CNN designed for multi-label classification follows the same pipeline as single label classification.

The major differences include:

- `Number of target labels`: In case of single label, there were 4 possible outputs for number of digits out of which only one label was to be decided. For multi-label there are 10 possible outputs for presence of each digit of which multiple labels could be assigned.
- `Activation Function`: For single label at the end we had softmax activation to ensure all probabilities sum to 1 and we choose the maximum to assign the label. For multi-label we use sigmoid activation instead which assigns probability for presence of each class. Any digit with probability>0.5 will be marked as 1 or present in the image.
- `Loss Function`: For single label we use `CrossEntropyLoss` which for multi-label we use `BCELoss`.

Q. Would this model require an additional activation function after the last linear layer, unlike the previous CNN classifier? Why or why not? If yes, justify your choice of function in the report.

- Each output node represents the probability of the presence or absence of each label, independent of the others.
- Therefore, a **sigmoid activation** function is applied to each output to convert the raw logits into probabilities between 0 and 1 for each class. This allows the model to predict a probability for each label independently, as each class can be “on” or “off” without affecting the others.
- In single-label classification, the **softmax** function is commonly used to normalize the output into probabilities that sum to 1 across classes, effectively choosing one dominant class per instance. This is inappropriate for multi-label classification because it enforces exclusivity among classes, which isn’t suitable when multiple labels can be correct for each input.

## Hyperparameter Tuning

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2017.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2018.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2019.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2020.png)

### Top 5 Models

```python
Name,dropout_rate,epochs,learning_rate,num_conv_layers,optimizer,epoch,train_exact_match_acc,train_hamming_acc,train_loss,val_exact_match_acc,val_hamming_acc,val_loss

lr_0.001_dropout_0.5_conv_2_opt_adam_epochs_20,0.5,20,0.001,2,adam,20,0.7475,0.9707,0.0802,0.6023,0.9487,0.0023
lr_0.001_dropout_0.2_conv_2_opt_adam_epochs_20,0.2,20,0.001,2,adam,20,0.9109,0.9906,0.0285,0.581,0.9473,0.0029
lr_0.001_dropout_0.5_conv_3_opt_adam_epochs_20,0.5,20,0.001,3,adam,20,0.7217,0.9664,0.0889,0.5763,0.9458,0.0024
lr_0.001_dropout_0.2_conv_1_opt_adam_epochs_20,0.2,20,0.001,1,adam,20,0.8958,0.9888,0.0326,0.551,0.9398,0.0031
lr_0.001_dropout_0.5_conv_1_opt_adam_epochs_20,0.5,20,0.001,1,adam,20,0.7357,0.9687,0.0837,0.5503,0.9407,0.0027
```

### Best Model

```python
Hyperparameters:
	Epochs: 20
	Learning Rate: 0.001
	Num Conv Layers: 3
	Optimizer: adam
	Dropout Rate: 0.2

Results
	Exact Match Accuracy (Train): 0.8929
	Hamming Accuracy (Train): 0.9884
	Train Loss: 0.0335
	
	Exact Match Accuracy (Val): 0.5410
	Hamming Accuracy (Val): 0.9386
	Val Loss: 0.2001
	
	Exact Match Accuracy (Test): 0.5185
	Hamming Accuracy (Test): 0.9340
	Test Loss: 0.2106
```

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2021.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2022.png)

The exact match accuracy for test data is around 50% (varies from 50-54%) which is pretty good. The exact train accuracy goes up to 89.29% with val accuracy reaching 54.10%. The plot for the training of this model is shown above from wandb. Though there are certain ups and downs, the accuracy in increasing and loss is decreasing broadly.

# AutoEncoder: Comparative Analysis

## CNN AutoEncoder

### Dataset Analysis and Preprocessing

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2023.png)

After analyzing the images and the labels, following seems to be the categories:

```python
0: T-shirt/top
1: Trouser
2: Pullover
3: Dress
4: Coat
5: Sandal
6: Shirt
7: Sneaker
8: Bag
9: Ankle boot
```

### Implement the CnnAutoencoder class

The CNN autoencoder has an encoder and a decoder block. The encoder block reduces the dimensions of the input image through the following pipeline.

Conv2D→BatchNorm→ReLU→MaxPool→Conv2D→BatchNorm→ReLU→MaxPool→Conv2D→BatchNorm→ReLU→MaxPool

The decoder reconstructs this image as follows:

ConvTranspose → ReLU → ConvTranspose → ReLU → ConvTranspose → Sigmoid

Sigmoid is added in the end to keep the pixel values between 0 to 1 which is then normalized to between 0 and 255.

A single forward pass calls the encoder to construct the latent image followed by a call to the decoder to reconstruct the image.

The loss function used for training the autoencoder is MSELoss.

### Plots and Visualizations

Visualizing 10 images and their reconstructed versions from the test dataset

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2024.png)

**Evaluating the model’s performance**

- **Overall Structure**: The autoencoder has successfully captured the general shape and outline of each clothing item. For instance, the jackets, shoes, and bags are recognizable in both the original and reconstructed images.
- **Detail Loss**: While the overall structure is preserved, there is some blurring in the reconstructed images, particularly in areas with finer details. This is typical of simpler autoencoder architectures, as they tend to capture more prominent features but lose some smaller details.

**Plot of the encoded representations in the latent space**

Explained variance ratio: [0.32305458 0.13536534]

label_names = [ "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot" ]

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2025.png)

**Analysis:**

- **Cluster Formation**: We can see distinct clusters in the plot, suggesting that the autoencoder has learned some separation between different classes. Items like shoes, bags, and clothing have likely formed their own groupings.
- **Overlapping Classes**: Some clusters show overlap, which could indicate that certain classes, such as "T-shirt/top" and "Shirt," share similar features in the latent space. This is expected, as these categories may have similar structural characteristics, making them harder to differentiate fully.
- **Compactness of Clusters**: Certain clusters, such as "Ankle boot" or "Bag," appear more compact, suggesting that the features extracted for these classes are more distinct and consistent. This compactness may imply that the autoencoder effectively captures and compresses the defining features for these items.
- **Spread of Latent Representations**: There is a visible spread in the latent space, especially along the primary PCA component, which may represent a general gradient from clothing to accessories like shoes or bags.

**3D**

Explained variance ratio: [0.32305458 0.13536534 0.09877288]

label_names = [ "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot" ]

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2026.png)

3D PCA visualization provides an enhanced perspective of the latent space, allowing for a deeper understanding of how the autoencoder has encoded the Fashion-MNIST data.

- **Improved Class Separation**: Compared to a 2D plot, the third component in the 3D plot allows for better separation in some classes. We can observe distinct clusters for certain categories like "Bag" and "Ankle boot," indicating that the third component may capture additional variance helpful in distinguishing these items.
- **Inter-Class Proximity**: Similar classes, such as clothing items (e.g., "T-shirt/top," "Pullover," and "Shirt"), still show some overlap, which could be attributed to shared visual characteristics. The addition of a third component improves separation but doesn't completely distinguish these similar categories.
- **Compact Clusters for Accessories**: Accessories like "Sandal" and "Bag" appear more compact and well-separated from other clusters, reinforcing that these categories are easier to encode and represent in latent space due to their unique features.

**Observations**

- **Clothing items** (like "T-shirt/top," "Pullover," "Dress," "Coat," and "Shirt") generally form a more continuous and overlapping region in latent space. **Footwear items** (like "Sneaker," "Sandal," and "Ankle boot") tend to form more distinct, compact clusters.
- **Bag** has a very tight, well-defined cluster that is somewhat isolated from both clothing and footwear clusters. This is likely because the bag’s shape and features are visually unique (rectangular or rounded with straps), making it easier for the autoencoder to distinguish from other items.
- Items like **"Shirt," "Pullover," and "T-shirt/top"** show significant overlap, indicating that these items have more in common visually. These clusters are likely close to each other because they are often defined by similar attributes like fabric appearance, rectangular shapes, and sleeve structures.
- **"Dress" and "Coat"** also tend to overlap with other clothing items. This suggests that the network has difficulty distinguishing between these categories.
- "Sneaker" and "Sandal" clusters are closer to each other than to "Ankle boot," likely due to shared low-top structures in their shapes. In contrast, "Ankle boot" appears more isolated due to its taller, more distinct silhouette. This suggests that the autoencoder has learned to pick up on features like ankle coverage and sole height, which contribute to distinguishing boots from other footwear.
- Interestingly, **"Sandal" and "Bag"** clusters are somewhat close to each other, even though they belong to different categories (footwear vs. accessories). This could indicate that the network has learned features common to open structures (like straps in sandals and handles or open tops in bags), leading to some similarity in encoded features.

### Hyperparameter Tuning

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2027.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2028.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2029.png)

### Top 5 Models

```python
Name,epochs,kernel_size,learning_rate,num_filters,optimizer,epoch,train_loss,val_loss

"lr_0.001_kernel_5_filters_[32, 64, 128]_opt_adam",10,5,0.001,"[32,64,128]",adam,10,0.0034,0.0034
"lr_0.001_kernel_7_filters_[32, 64, 128]_opt_adam",10,7,0.001,"[32,64,128]",adam,10,0.004,0.004
"lr_0.0001_kernel_5_filters_[32, 64, 128]_opt_adam",10,5,0.0001,"[32,64,128]",adam,10,0.0057,0.0057
"lr_0.0001_kernel_7_filters_[32, 64, 128]_opt_adam",10,7,0.0001,"[32,64,128]",adam,10,0.0058,0.006
"lr_0.001_kernel_5_filters_[8, 16, 32]_opt_adam",10,5,0.001,"[8,16,32]",adam,10,0.008,0.0078
```

### Best Model

```python
Hyperparameters:
	Kernel Size: 5
	Learning Rate: 0.001
	Num Filters: [32,64,128]
	Optimizer: Adam

Results:
	Train Loss: 0.0034
	Val Loss: 0.0034
	Test Loss: 0.0032
```

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2030.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2031.png)

### Experimenting With Depth Of Model

### 1-layer CNN Autoenocder

```python
Training on cuda
Epoch [1/10], Train Loss: 0.0856, Validation Loss: 0.0563
Epoch [2/10], Train Loss: 0.0496, Validation Loss: 0.0448
Epoch [3/10], Train Loss: 0.0422, Validation Loss: 0.0402
Epoch [4/10], Train Loss: 0.0388, Validation Loss: 0.0377
Epoch [5/10], Train Loss: 0.0369, Validation Loss: 0.0363
Epoch [6/10], Train Loss: 0.0359, Validation Loss: 0.0356
Epoch [7/10], Train Loss: 0.0353, Validation Loss: 0.0352
Epoch [8/10], Train Loss: 0.0350, Validation Loss: 0.0349
Epoch [9/10], Train Loss: 0.0348, Validation Loss: 0.0348
Epoch [10/10], Train Loss: 0.0347, Validation Loss: 0.0347
```

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2032.png)

### 2-Layer CNN Autoencoder

```python
Training on cuda
Epoch [1/10], Train Loss: 0.0548, Validation Loss: 0.0308
Epoch [2/10], Train Loss: 0.0255, Validation Loss: 0.0205
Epoch [3/10], Train Loss: 0.0182, Validation Loss: 0.0163
Epoch [4/10], Train Loss: 0.0152, Validation Loss: 0.0142
Epoch [5/10], Train Loss: 0.0137, Validation Loss: 0.0130
Epoch [6/10], Train Loss: 0.0128, Validation Loss: 0.0123
Epoch [7/10], Train Loss: 0.0122, Validation Loss: 0.0118
Epoch [8/10], Train Loss: 0.0118, Validation Loss: 0.0114
Epoch [9/10], Train Loss: 0.0115, Validation Loss: 0.0112
Epoch [10/10], Train Loss: 0.0113, Validation Loss: 0.0113
```

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2033.png)

### 3-Layer Autoencoder

```python
Training on cuda
Epoch [1/10], Train Loss: 0.0348, Validation Loss: 0.0163
Epoch [2/10], Train Loss: 0.0143, Validation Loss: 0.0131
Epoch [3/10], Train Loss: 0.0126, Validation Loss: 0.0120
Epoch [4/10], Train Loss: 0.0117, Validation Loss: 0.0113
Epoch [5/10], Train Loss: 0.0112, Validation Loss: 0.0115
Epoch [6/10], Train Loss: 0.0109, Validation Loss: 0.0107
Epoch [7/10], Train Loss: 0.0106, Validation Loss: 0.0106
Epoch [8/10], Train Loss: 0.0104, Validation Loss: 0.0103
Epoch [9/10], Train Loss: 0.0102, Validation Loss: 0.0104
Epoch [10/10], Train Loss: 0.0101, Validation Loss: 0.0100
```

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2034.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2035.png)

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2036.png)

From the above graphs, we can see that as we increase the number of layers, the reconstruction loss decreases as more feature maps are learnt with every layer thus making the reconstruction better as is evident from the visualizations as well.

## MLP Autoencoder

### Training Phase

```python
Cost at epoch 0: 0.4988660855821255
Cost at epoch 10: 0.2842447528921256
Cost at epoch 20: 0.24203580107934267
Cost at epoch 30: 0.22383218206459005
Cost at epoch 40: 0.20735141595987536
Cost at epoch 50: 0.19966232348703578

```

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2037.png)

### Comparison With CNN Autoencoder Model

During training phase, loss of MLP Autoencoder goes upto 0.20 while for CNN autoencoder it was 0.0034. Thus clearly, the CNN autoencoder does much better learning compared to MLP autoencoder.

### MLP Autoencoder on Test Set

**`Reconstruction error: 0.3393`**

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2038.png)

### CNN Autoencoder On Test Set

**`Reconstruction Error: 0.0032`**

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2039.png)

Clearly the CNN autoencoder performs much better preserving all finer details as compared to MLP autoencoder.

## PCA Autoencoder

### Implement the PcaAutoencoder Class

The PCA Autoencoder class is implemented as follows:

- In the `fit` function, first the data is centered to its mean (in this case mean intensity of pixel values). Then the covariance matrix is calculated. Next the eigenvalues and eigenvectors are computed and highest n are chosen where n is the number of components we want to reduce the image to.
- In `encode`, we take the dot product of centered input with the eigenvectors.
- In `forward`, the image is reconstructed by taking dot product of latent image with transpose of eigenvectors and adding back the mean.

Reducing to 32 pixels and reconstructing back gives the following results:

**Reconstruction error: 0.2152**

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2040.png)

### Estimate optimal number of components

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2041.png)

From above elbow plot, $k_{optimal} = 9$ with reconstruction error 0.3913.

### Results with $k_{optimal}$

**`Reconstruction error: 0.3557`**

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2042.png)

### From MLP Autoencoder

**`Reconstruction error: 0.3474`**

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2043.png)

### From CNN Autoencoder

**`Reconstruction Error: 0.0032`**

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2039.png)

As can be seen above, MLP and PCA perform at a similar level, losing some important details in the images during reconstruction. CNN clearly outperforms both of them.

## KNN Classification

### MLP Autoencoder

```python
Training Accuracy: 79.64%
Test Accuracy: 76.79%

Confusion Matrix - Test Set:
[[ 928    7   27   99   20    3   96    0   13    0]
 [  18 1047   10  101    6    0   15    0    0    0]
 [  11    1  770   10  198    0  208    0   14    0]
 [  59   45    7  951   66    0   39    0    8    0]
 [   4    4  165   80  823    0  146    0    9    0]
 [   0    0    0    1    0  971    0  122    5   63]
 [ 232    1  205   66  176    1  506    0   28    0]
 [   0    0    0    0    0  148    0 1009    0   76]
 [   6    0   14    9   18   10    9    5 1105    2]
 [   0    0    0    1    0   48    0   50    0 1105]]

```

### PCA Autoencoder

```python
Training Accuracy: 81.80%
Test Accuracy: 79.57%

Confusion Matrix - Test Set:
[[ 945    3   19   90   20    1   98    0   17    0]
 [   5 1065   11   99    6    0   11    0    0    0]
 [  10    2  791   19  171    0  207    0   12    0]
 [  46   48    6  975   62    0   34    0    3    1]
 [   4    2  134   88  844    0  151    0    8    0]
 [   0    0    0    0    0  998    0   99    3   62]
 [ 216    0  171   68  144    1  592    0   23    0]
 [   0    0    0    0    0   67    0 1089    0   77]
 [   4    0    6    9    8    9   12    7 1120    3]
 [   1    0    0    0    0   27    0   46    0 1130]]

```

### CNN Autoencoder

```python
Training Accuracy: 81.02%
Test Accuracy: 79.32%

Confusion Matrix - Test Set:
[[ 930    5   20  100   15    1   85    0   12    2]
 [   7 1062   13   93    8    0   14    0    1    2]
 [  15    4  780   18  190    1  220    0   16    1]
 [  58   60    5  955   75    0   42    1   10    2]
 [   6    4  160   95  828    0  140    1   12    0]
 [   0    0    1    0    0  970    0  105    6    5]
 [ 210    1  170   75  150    2  512    1   19    0]
 [   0    0    0    1    0  130    0 1002    1   72]
 [   9    1   10   11   15   15   15   10 1108    6]
 [   2    1    0    2    0   52    0   60    3 1104]]

```

### Accuracy on train and test set across models

![image.png](Assignment%204%20Report%201245bb6852b5806b9f37cd307a65321f/image%2044.png)

### Analysis:

```python
0: T-shirt/top
1: Trouser
2: Pullover
3: Dress
4: Coat
5: Sandal
6: Shirt
7: Sneaker
8: Bag
9: Ankle boot
```

- **"Trouser" (class 1)**: Both confusion matrices for the test set show that the model consistently predicts this class accurately, with only a few misclassifications. Trousers in Fashion-MNIST have distinct visual features (long, narrow shapes) that make them easier to distinguish.
- **"Ankle boot" (class 9)**: Similar to "Trouser," "Ankle boot" also has a high accuracy, showing minimal confusion with other classes. This suggests that classes with very distinct shapes are easier for the model to classify correctly.
- **"Shirt" (class 6)**: This class shows a high level of confusion with other classes, especially "Pullover" (class 2) and "Coat" (class 4). Shirts, pullovers, and coats share similar textures and shapes, which may contribute to the difficulty in differentiating between them.
- **"Pullover" (class 2) and "Coat" (class 4)**: These are also frequently confused with each other. Both classes represent upper-body clothing with similar silhouettes, which may not be distinct enough for the model to separate accurately in the latent space. This confusion is typical in image classification tasks involving similar items.
- **"Sandal" (class 5)** and **"Sneaker" (class 7)**: The confusion matrices reveal instances where sandals and sneakers are misclassified as each other or as other classes. These two classes might have overlapping features (e.g., similar sole shapes), which might confuse the model in the latent space.
- **"Bag" (class 8)**: The model performs reasonably well on this class but shows minor misclassifications with "Sneaker" and "Ankle boot," likely because bags and footwear items can have similar rectangular outlines.
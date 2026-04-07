## Table of Contents

- [[#Part 1 - CNN Theory - How Convolutional Neural Networks Work]]
    - [[#Pixel Representation of Images]]
    - [[#Step 1 - Convolution]]
    - [[#Step 2 - ReLU on the Feature Map]]
    - [[#Step 3 - Pooling]]
- [[#Part 2 - LSTM Recap]]
    - [[#Time Series and Forecasting]]
    - [[#RNN Limitations - Exploding and Vanishing Gradients]]
    - [[#LSTM Architecture]]
    - [[#LSTM Gates]]
    - [[#LSTM Applied Example]]
- [[#Part 3 - Tutorial - Cat vs Dog Image Classification with CNN]]
    - [[#Problem Description]]
    - [[#The Dataset]]
    - [[#Installing TensorFlow and Importing Packages]]
    - [[#Uploading Image Data to Google Colab via Google Drive]]
    - [[#Loading the Data]]
    - [[#Understanding and Reshaping Data Dimensions]]
    - [[#Normalising Pixel Values]]
    - [[#Displaying Images]]
    - [[#Building the CNN Architecture]]
    - [[#CNN Architecture Breakdown]]
    - [[#Compiling the Model]]
    - [[#Training the Model]]
    - [[#Evaluating on the Test Set]]
    - [[#Making Predictions on Unseen Images]]
    - [[#Translating Probability to Class Label]]

---

# Part 1 - CNN Theory - How Convolutional Neural Networks Work

---

## Pixel Representation of Images

Every image or frame of a video is just a **matrix of numbers**. Every pixel can be represented by a number:

- **Black and white:** Each pixel has a value from **0-255** (0 = black, 255 = white)
- **Colour (RGB):** Each pixel has **3 values** --- Red, Green, and Blue --- all ranging from 0-255

This means that any image can be converted into a numerical matrix that a neural network can process.

---

## Step 1 - Convolution

A **filter** (also called a kernel) is chosen (initially randomised) and moves pixel by pixel from **left to right** and **top to bottom** across the image. Before each move, a **matrix dot product** (convolution) is performed on the pixels that the filter covers. After each convolution, the filter slides over by one pixel (or more, depending on the stride).

The result of each matrix convolution is added into a **feature map** (also called a convolved feature), which is an entirely new, smaller image.

Many different filters can be used for things like **edge detection, sharpening, blurring**, and more. In practice, CNNs "learn" the values of all filters during training, but we still need to specify the **filter size**, the **number of filters**, and the **network architecture**.

Different filters create different feature maps and identify different features. Over the course of training, the filters learn to detect features like edges and textures.

---

## Step 2 - ReLU on the Feature Map

ReLU (Rectified Linear Unit) is an activation function that introduces **non-linearity** to the model. Without activation functions like ReLU, the model can only learn linear relationships.

ReLU is an **element-wise operation** applied per pixel: it replaces all **negative values** in the feature map with **zero**.

$$f(x) = \max(0, x)$$

After ReLU, the rectified feature map contains no negative values (no black pixels from negative values).

---

## Step 3 - Pooling

Pooling **reduces the dimensionality** of each feature map while retaining the most important information. Variations include:

|Pooling Type|Operation|Description|
|---|---|---|
|**Max Pooling**|Takes the **largest** element in each window|Most common and effective; retains the strongest activations|
|**Sum Pooling**|Takes the **sum** of elements in each window|Retains more information about overall intensity|
|**Average Pooling**|Takes the **mean** of elements in each window|Smooths the feature map|

**Max Pooling** works by defining a spatial window (e.g., 2x2) and taking the largest element from the feature map within that window. The window slides by its own size (e.g., 2 cells) so there is **no overlap**.

Max pooling reduces spatial dimensions while Sum pooling retains more information about the overall intensity of the region. Both reduce dimensionality, making the feature map simpler for the model.

```mermaid
flowchart LR
    A["Input Image<br/>(pixel matrix)"] -->|"Convolution<br/>(learned filters)"| B["Feature Map"]
    B -->|"ReLU<br/>(remove negatives)"| C["Rectified<br/>Feature Map"]
    C -->|"Max Pooling<br/>(reduce dimensions)"| D["Pooled<br/>Feature Map"]
    D --> E["Flattened<br/>to 1D Vector"]
    E --> F["Dense Layers<br/>(Classification)"]
    F --> G["Output<br/>(Class Prediction)"]
```

---

# Part 2 - LSTM Recap

This section recaps the LSTM content from the lecture slides (originally covered in Week 08). Refer to [[Week 08 Complete Reference - MLnDM]] for full detail including all worked examples.

---

## Time Series and Forecasting

A **Time Series** is a collection of observations obtained through repeated measurements over time --- a sequence of data points indexed in time order.

Applications: financial analysis (sales forecasting, stock market, price estimation), weather analysis (temperature estimation, climate change, seasonal shifts).

---

## RNN Limitations - Exploding and Vanishing Gradients

RNNs handle sequential data through a **feedback loop** that carries information from one time step to the next. The weights and biases are **shared** (inherited) across all unfolded time steps.

When scaling up to long sequences, two problems arise:

- **Exploding Gradient** ($w_2 > 1$): Gradients grow exponentially, causing gradient descent to diverge. E.g., $w_2 = 2$ over 50 steps = $2^{50}$ amplification.
- **Vanishing Gradient** ($w_2 < 1$): Gradients shrink exponentially towards zero, so early layers never update. E.g., $w_2 = 0.5$ over 50 steps = $2^{-50}$ decay.

---

## LSTM Architecture

LSTM solves the gradient problems using **two separate memory paths**:

- **Long-Term Memory (Cell State)** --- Green path, **no weights or biases**. This is why it avoids gradient problems when scaled up.
- **Short-Term Memory (Hidden State)** --- Pink path, **has weights** that modify it.

LSTM uses **Sigmoid** (output 0-1, acts as gates) and **Tanh** (output -1 to 1, creates potential memory values) activation functions rather than ReLU.

---

## LSTM Gates

|Gate|Function|
|---|---|
|**Forget Gate**|Determines what percentage of Long-Term Memory to retain (Sigmoid output multiplied by Cell State)|
|**Input Gate**|Constructs new Long-Term Memory: Sigmoid decides % to remember, Tanh creates potential memory, multiplied together and summed with Forget Gate output|
|**Output Gate**|Updates Short-Term Memory: Tanh of new Long-Term Memory multiplied by Sigmoid gate. This is also the LSTM unit's output|

---

## LSTM Applied Example

Predicting BaaBaa Company share prices for Day 5 given Days 1-4 (normalised 0-1). Initial LTM = 0, STM = 0.

|Step|Input|Updated LTM|Updated STM|
|---|---|---|---|
|Day 1 (0)|0|-0.2|-0.13|
|Day 2 (0.5)|0.5|-0.2|-0.13|
|Day 3 (0.25)|0.25|-0.3|-0.2|
|Day 4 (1)|1|0.0|0.0|

**Predicted Day 5 = 0.0 (Low)**. LSTM handles longer sequences than RNNs by avoiding gradient explosion/vanishing through its weight-free Long-Term Memory path.

---

# Part 3 - Tutorial - Cat vs Dog Image Classification with CNN

---

## Problem Description

Build an image recognition model that can correctly distinguish between images of **cats** and **dogs** using CNNs with TensorFlow/Keras.

---

## The Dataset

|Dataset|Images|Shape per Image|Flattened Size|
|---|---|---|---|
|**Training (input.csv)**|2,000|100 x 100 x 3 (RGB)|30,000 values per image|
|**Training labels (labels.csv)**|2,000|Binary: 0 = Dog, 1 = Cat||
|**Test (input_test.csv)**|400|100 x 100 x 3 (RGB)|30,000 values per image|
|**Test labels (labels_test.csv)**|400|Binary: 0 = Dog, 1 = Cat||

Each image is 100x100 pixels with 3 colour channels (RGB). Each pixel value ranges from 0-255. The data is stored as flattened CSV files (each row = one image as 30,000 comma-separated values).

---

## Installing TensorFlow and Importing Packages

```python
!pip install tensorflow
```

```python
import numpy as np
import tensorflow
from tensorflow.keras.layers import Conv2D, Activation, MaxPooling2D, Dense, Flatten
from tensorflow.keras import Sequential
```

The **Sequential** constructor takes an array of Keras Layers. The key layer types used:

- **Conv2D** --- Convolutional layer for 2D images (Conv3D is used for videos)
- **MaxPooling2D** --- Max pooling layer for dimensionality reduction
- **Flatten** --- Converts multi-dimensional features into a 1D vector
- **Dense** --- Fully connected layer for classification

The first layer must specify `input_shape`. Keras automatically infers shapes for later layers.

The `filters` argument sets the number of convolutional filters. These filters are initialised to small random values and during training, they are updated to minimise the loss, learning to detect features like edges and textures.

---

## Uploading Image Data to Google Colab via Google Drive

The image datasets are large files (input.csv is ~1.5GB). Traditional session storage upload is too slow. Instead:

1. Download datasets from Blackboard to your local machine
2. Create/log into a free Google Drive account (15GB capacity)
3. Upload datasets from local machine to Google Drive using "New" then "File upload"
4. In Google Colab, mount Google Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

5. Grant permission to share your drive with Google Colab

---

## Loading the Data

Use NumPy `loadtxt` to load the CSV files:

```python
X_train = np.loadtxt('/content/drive/MyDrive/input.csv', delimiter=',')
Y_train = np.loadtxt('/content/drive/MyDrive/labels.csv', delimiter=',')
X_test = np.loadtxt('/content/drive/MyDrive/input_test.csv', delimiter=',')
Y_test = np.loadtxt('/content/drive/MyDrive/labels_test.csv', delimiter=',')
```

---

## Understanding and Reshaping Data Dimensions

Check the initial data shapes:

```python
print("Shape of X_train: ", X_train.shape)   # (2000, 30000)
print("Shape of Y_train: ", Y_train.shape)   # (2000,)
print("Shape of X_test: ", X_test.shape)      # (400, 30000)
print("Shape of Y_test: ", Y_test.shape)      # (400,)
```

Each image is currently a flat row of 30,000 values. We need to reshape into the actual image dimensions: **100 x 100 pixels x 3 colour channels** (RGB).

```python
X_train = X_train.reshape(len(X_train), 100, 100, 3)
Y_train = Y_train.reshape(len(Y_train), 1)
X_test = X_test.reshape(len(X_test), 100, 100, 3)
Y_test = Y_test.reshape(len(Y_test), 1)

print("Shape of X_train: ", X_train.shape)   # (2000, 100, 100, 3)
print("Shape of Y_train: ", Y_train.shape)   # (2000, 1)
print("Shape of X_test: ", X_test.shape)      # (400, 100, 100, 3)
print("Shape of Y_test: ", Y_test.shape)      # (400, 1)
```

---

## Normalising Pixel Values

Inspecting raw pixel values shows a maximum of 255 (RGB intensity scale 0-255). We normalise to the range **0-1** by dividing by 255 (maximum normalisation, since minimum is already 0):

```python
X_train = X_train / 255.0
X_test = X_test / 255.0
```

After normalisation, all values are between 0 and 1 instead of 0 and 255.

---

## Displaying Images

```python
import matplotlib.pyplot as plt
import random

idx = random.randint(0, len(X_train))
plt.imshow(X_train[idx, :])
```

---

## Building the CNN Architecture

The Sequential model means CNN layers are stacked in a defined sequence. There are two equivalent ways to define the architecture:

**Method 1 --- Inline:**

```python
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(100,100,3)),
    MaxPooling2D((2,2)),
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    # Above layers: feature extraction
    # Below layers: classification
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])
```

**Method 2 --- Sequential add:**

```python
model = Sequential()
model.add(Conv2D(32, (3,3), activation='relu', input_shape=(100,100,3)))
model.add(MaxPooling2D((2,2)))
model.add(Conv2D(32, (3,3), activation='relu'))
model.add(MaxPooling2D((2,2)))
model.add(Flatten())
# Above layers: feature extraction
# Below layers: classification
model.add(Dense(64, activation='relu'))
model.add(Dense(1, activation='sigmoid'))
```

---

## CNN Architecture Breakdown

```mermaid
flowchart TD
    subgraph FE ["Stage 1: Feature Extraction"]
        A["Conv2D: 32 filters, 3x3, ReLU<br/>input_shape=(100,100,3)"] --> B["MaxPooling2D: 2x2"]
        B --> C["Conv2D: 32 filters, 3x3, ReLU"]
        C --> D["MaxPooling2D: 2x2"]
        D --> E["Flatten<br/>(multi-dim to 1D vector)"]
    end
    subgraph CL ["Stage 2: Classification"]
        E --> F["Dense: 64 neurons, ReLU<br/>(hidden layer)"]
        F --> G["Dense: 1 neuron, Sigmoid<br/>(output layer)"]
    end
    G --> H["Output: probability<br/>0 = Dog, 1 = Cat"]
```

|Layer|Purpose|Details|
|---|---|---|
|`Conv2D(32, (3,3), activation='relu', input_shape=(100,100,3))`|First convolutional layer|32 filters of size 3x3, ReLU activation, expects 100x100 RGB images|
|`MaxPooling2D((2,2))`|First pooling layer|2x2 window, reduces spatial dimensions by half|
|`Conv2D(32, (3,3), activation='relu')`|Second convolutional layer|32 more filters, no need to specify input shape (inferred)|
|`MaxPooling2D((2,2))`|Second pooling layer|Further reduces dimensions|
|`Flatten()`|Converts to 1D|Flattens multi-dimensional features into a vector for the dense layers|
|`Dense(64, activation='relu')`|Hidden classification layer|64 fully connected neurons with ReLU|
|`Dense(1, activation='sigmoid')`|Output layer|Single neuron with sigmoid for binary classification (probability between 0 and 1)|

---

## Compiling the Model

The `compile` function sets up the cost function for backpropagation:

```python
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
```

|Parameter|Value|Explanation|
|---|---|---|
|`loss`|`'binary_crossentropy'`|Appropriate cost function for binary classification tasks|
|`optimizer`|`'adam'`|Adaptive optimiser that incorporates momentum and adaptive learning rates; often converges faster than SGD|
|`metrics`|`['accuracy']`|Performance metric to track during training|

**Alternative optimisers:**

- **SGD** --- Simple but effective; you can specify learning rate: `keras.optimizers.SGD(learning_rate=0.001)`
- **Adam** --- More computationally intensive but often converges faster
- **RMSprop** --- Also a strong default choice, makes use of decay and momentum; considered one of the best for image classification

The `compile` function also allows you to **stop and resume training** rather than starting from scratch each time.

---

## Training the Model

```python
model.fit(X_train, Y_train, epochs=5, batch_size=64)
```

**Batch Size** is an important hyperparameter that defines the **number of samples (images) to work through before updating** the internal model parameters. It can be crucial for hitting peak performance.

During training, observe that as the **loss decreases**, the **accuracy increases**. Running `model.fit` again **resumes training** from where it left off --- the loss continues to decrease and accuracy improves further.

Example training output:

```
Epoch 1/5 - loss: 0.6932 - accuracy: 0.5015
Epoch 2/5 - loss: 0.6541 - accuracy: 0.6055
...
Epoch 5/5 - loss: 0.2674 - accuracy: 0.9100
```

---

## Evaluating on the Test Set

```python
model.evaluate(X_test, Y_test, batch_size=40, verbose=0)
# Returns: [loss, accuracy]  e.g., [0.89, 0.66]
```

A test accuracy of 0.66 is quite low. This may be due to training the model to 0.91 training accuracy, which suggests **overfitting** the training data. The model memorised training patterns that don't generalise to new images.

> [!warning] A large gap between training accuracy (0.91) and test accuracy (0.66) is a classic sign of overfitting. Potential remedies include: more training data, data augmentation, dropout layers, early stopping, or reducing model complexity.

---

## Making Predictions on Unseen Images

Select a random test image, display it for visual verification, then predict:

```python
idx2 = random.randint(0, len(Y_test))
plt.imshow(X_test[idx2, :])
plt.show()

y_pred = model.predict(X_test[idx2, :].reshape(1, 100, 100, 3))
print(y_pred)
```

The prediction must be reshaped to `(1, 100, 100, 3)` because the model expects a batch dimension --- even for a single image.

The output is a **probability** due to the Sigmoid output function:

- **Close to 0** = more likely a **Dog** (Class 0)
- **Close to 1** = more likely a **Cat** (Class 1)

Examples:

- Dog image: `[[0.05446606]]` --- very close to 0, correctly classified as Dog
- Cat image: `[[0.93890935]]` --- very close to 1, correctly classified as Cat

---

## Translating Probability to Class Label

Define a prediction probability threshold of **0.5** to convert the raw probability into a class label:

```python
idx2 = random.randint(0, len(Y_test))
plt.imshow(X_test[idx2, :])
plt.show()

y_pred = model.predict(X_test[idx2, :].reshape(1, 100, 100, 3))

if (y_pred > 0.5):
    pred = 'Cat'
else:
    pred = 'Dog'

print("The model prediction is a ", pred)
```

> [!note] The model will not always be correct. With 66% test accuracy, roughly 1 in 3 predictions on unseen data will be wrong. For example, one test showed a dog image being classified as "Cat" --- a misclassification caused by the model's limited accuracy.

---

> [!summary] Week 09 Key Concepts
> 
> - **Image recognition** works because images are just matrices of numbers --- pixels with values 0-255 (greyscale) or 3 channels of 0-255 (RGB)
> - **CNN pipeline:** Convolution (learned filters detect features) --> ReLU (remove negatives) --> Pooling (reduce dimensions) --> Flatten --> Dense layers (classification)
> - **Convolution** is the dot product of a filter and overlapping image pixels, slid across the entire image to produce a feature map
> - **Max Pooling** takes the maximum value in each window region, reducing dimensionality while keeping the strongest activations
> - **TensorFlow/Keras** implementation: use `Sequential` model with `Conv2D`, `MaxPooling2D`, `Flatten`, `Dense` layers
> - For binary classification: use `sigmoid` output activation and `binary_crossentropy` loss
> - **Normalise** pixel values to 0-1 by dividing by 255 before training
> - **Batch size** controls how many images are processed before each weight update
> - **Overfitting** is indicated by high training accuracy but low test accuracy --- a common issue when training data is limited (only 2,000 images here)
> - LSTM (recap): uses two memory paths (Cell State with no weights, Hidden State with weights) and three gates (Forget, Input, Output) to handle long time sequences without gradient problems
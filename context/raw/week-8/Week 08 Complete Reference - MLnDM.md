## Table of Contents

- [[#Part 1 - Deep Learning]]
    - [[#What is Deep Learning]]
    - [[#Deep Learning vs Traditional Machine Learning]]
    - [[#Activation Functions with Formulas]]
    - [[#ReLU Worked Example]]
- [[#Part 2 - Convolutional Neural Networks CNN]]
    - [[#Image Classification Fundamentals]]
    - [[#Challenges with Standard ANNs for Image Data]]
    - [[#Why CNN]]
    - [[#CNN Step 1 - Apply a Convolution Filter]]
    - [[#CNN Step 2 - Compute the Dot Product]]
    - [[#CNN Step 3 - Create the Feature Map]]
    - [[#CNN Step 4 - Max Pooling]]
    - [[#CNN Full Pipeline - Feature Extraction then Classification]]
- [[#Part 3 - Recurrent Neural Networks RNN]]
    - [[#Time Series Data]]
    - [[#Why MLP and CNN are Not Suited for Time Series]]
    - [[#RNN - The Feedback Loop]]
    - [[#RNN Sequential Processing Walkthrough]]
    - [[#RNN with More Historical Data]]
    - [[#Scaling Up RNN - The Exploding Gradient Problem]]
    - [[#Scaling Up RNN - The Vanishing Gradient Problem]]
- [[#Part 4 - Long Short-Term Memory LSTM]]
    - [[#LSTM Overview]]
    - [[#LSTM Two Memory Paths]]
    - [[#LSTM Activation Functions - Sigmoid and Tanh]]
    - [[#The Forget Gate]]
    - [[#The Input Gate]]
    - [[#The Output Gate]]
    - [[#LSTM Applied Example - BaaBaa Share Prices]]
- [[#Part 5 - Tutorial - MLP Regression with House Prices]]
    - [[#MLP Theory Recap]]
    - [[#Forward Propagation]]
    - [[#Loss Functions]]
    - [[#Backpropagation and Optimisation]]
    - [[#House Prices Dataset]]
    - [[#MLP Regressor Implementation]]
- [[#Part 6 - Tutorial - MLP Classification with Wine Data]]
    - [[#Wine Dataset]]
    - [[#MLP Classifier with GridSearchCV]]
    - [[#Predictions and Evaluation]]

---

# Part 1 - Deep Learning

---

## What is Deep Learning

Deep learning is a specialised form of machine learning that teaches machines to do what humans are naturally born with: learn by example.

Neural network architectures are widely used in most deep learning methods, which is why deep learning models are often called **deep neural networks**.

The term "deep" usually refers to the **number of hidden layers** in the neural network. Traditional neural networks may contain around **2-3 hidden layers**, while deep networks can have as many as **100-200 hidden layers**.

Deep neural networks can learn directly from the data **without manual feature extraction**, which can help achieve incredible accuracy, sometimes more than human-level performance.

---

## Deep Learning vs Traditional Machine Learning

|Aspect|Traditional ML|Deep Learning|
|---|---|---|
|**Feature extraction**|Manual (human does it)|Automatic (network learns it)|
|**Hidden layers**|2-3|100-200+|
|**Training time**|Faster|Much longer|
|**Hardware**|Standard CPU|Requires GPUs|
|**Data requirements**|Works with small data|Needs large datasets|
|**Interpretability**|Superior --- easier to explain|Black box|
|**When to use**|Small data, interpretability needed|Image recognition, NLP, final outcome matters most|

```mermaid
flowchart LR
    subgraph ML ["Traditional Machine Learning"]
        A["Raw Data"] --> B["Manual Feature<br/>Extraction"]
        B --> C["Classification<br/>Model"]
        C --> D["Output"]
    end
    subgraph DL ["Deep Learning"]
        E["Raw Data"] --> F["Feature Extraction +<br/>Classification<br/>(learned together)"]
        F --> G["Output"]
    end
```

---

## Activation Functions with Formulas

|Activation|Formula|Output Range|Used In|
|---|---|---|---|
|**Softplus**|$f(x) = \ln(1 + e^x)$|$(0, \infty)$|Hidden layers|
|**ReLU**|$f(x) = \max(0, x)$|$[0, \infty)$|Most popular in deep learning hidden layers, CNN|
|**Sigmoid**|$f(x) = \frac{1}{1 + e^{-x}}$|$(0, 1)$|LSTM gates, binary classification output|
|**Tanh**|$f(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$|$(-1, 1)$|LSTM memory construction|

---

## ReLU Worked Example

Predict the dosage efficiency for a portion of 0 with a ReLU activation function, given fitted weights: $w_1 = -1.7$, $b_1 = -0.85$, $w_2 = 12.6$, $b_2 = 0$, $w_3 = -40.8$, $w_4 = 2.70$, $b_{out} = -16$.

$$R_1 = f(-1.7 \times 0 - 0.85) = \max(0, -0.85) = 0$$

$$R_2 = f(12.6 \times 0 + 0) = \max(0, 0) = 0$$

$$Output = f(0 \times (-40.8) + 0 \times 2.70 + (-16)) = \max(0, -16) = 0$$

The predicted efficiency is **0**, which matches the expected result for zero dosage.

---

# Part 2 - Convolutional Neural Networks CNN

---

## Image Classification Fundamentals

A **pixel** is a tiny area of illumination on a display screen, one of many from which an image is composed. Images are represented as grids of pixel values. For a black and white image, each pixel is either 0 (white) or 1 (black).

A 6x6 pixel image is flattened into a 1D vector of **36 input features** (reading row by row) to feed into a neural network.

---

## Challenges with Standard ANNs for Image Data

**Challenge 1 --- Scalability:** For a small 6x6 pixel B&W image, a single hidden node needs 36 weights. For a 100x100 pixel B&W image, that becomes **10,000 weights** per hidden node. HD images (1280x720) would require **921,600 weights** per node --- completely impractical.

**Challenge 2 --- Spatial Invariance:** If the image is shifted (e.g., an "O" moved slightly to the right), 50% of pixel values change compared to the training data. The standard ANN may fail to recognise the same object in a different position.

**Challenge 3 --- Pixel Correlation:** In complex images, neighbouring pixels are correlated (a dark pixel tends to be near other dark pixels forming an edge). Standard ANNs treat each pixel independently and cannot capture these spatial relationships.

---

## Why CNN

Convolutional Neural Networks solve all three challenges:

1. **Reduce the number of inputs** to the neural network --- fewer weights to estimate, less training time (mitigates Challenge 1)
2. **Tolerate small shifts** in the placement of pixels in the image (mitigates Challenge 2)
3. **Make use of correlations** in more complex images by processing groups of neighbouring pixels together (mitigates Challenge 3)

---

## CNN Step 1 - Apply a Convolution Filter

CNN applies a **filter** (also called a **Kernel**) to the input image. This filter is a smaller frame (e.g., 3x3 pixels).

The intensity of each pixel in the filter is determined by **backpropagation**. The pixel values in the filter are initialised **randomly** before training and learned during training.

The filter is **overlayed** onto the training image at a starting position.

> [!note] What does "convolute" mean? To convolute two objects means rolling, folding, or twisting two objects together. Here, with the dot product, we tangle the filter pixels with the input pixel values. This is the **convolutional** term of the image recognition process.

---

## CNN Step 2 - Compute the Dot Product

Compute the **dot product** between the input and the filter by **summing the multiplication** of the overlapping pixel values:

$$(Filter\ pixel\ vector) \cdot (Input\ pixel\ vector)$$

Example with a 3x3 filter overlaid on the top-left corner of a 6x6 "O" image:

$$\text{Filter} = (0,0,1,0,1,0,1,0,0),\quad \text{Input} = (0,0,1,0,1,0,1,0,0)$$

$$(0 \times 0) + (0 \times 0) + (1 \times 1) + (0 \times 0) + (1 \times 1) + (0 \times 0) + (1 \times 1) + (0 \times 0) + (0 \times 0) = 3$$

---

## CNN Step 3 - Create the Feature Map

The convolution value is used to create a new table called the **Feature Map**. To create it, the filter is slid across the image by 1 pixel at a time (some CNNs may shift by more than 1 pixel --- this is called the **stride**).

Each position produces one convolution value, filling the feature map cell by cell. The feature map is then processed:

1. A **bias** is added to each value (e.g., bias = -2)
2. The result is passed through the **ReLU activation function**: $f(x) = \max(0, x)$
3. This produces the **Feature Map post-ReLU**

Since the feature map cells correspond to **groups of neighbouring pixels**, the feature map inherently considers **correlations** among close pixels.

```mermaid
flowchart LR
    A["Input Image<br/>6x6"] -->|"Slide 3x3 Filter"| B["Convolution Values"]
    B -->|"+ Bias"| C["Sum Node"]
    C -->|"ReLU"| D["Feature Map<br/>post-ReLU<br/>4x4"]
```

---

## CNN Step 4 - Max Pooling

Apply a second filter to the feature map **without overlapping itself**. This filter records the **maximum value** from each region of the feature map.

The input region from the image that **best matches** the convolution filter results in the **highest feature map cell value**, leading to selecting the highest maximum pooling for the spots best matching the input image.

**Mean Max Pooling** can also be calculated by taking the **average** of cell values per max pool filter region.

Max pooling serves two purposes:

- **Reduces dimensionality** further (fewer inputs to the classification network)
- **Provides translation invariance** (small shifts in the input don't change the max pooled output much)

---

## CNN Full Pipeline - Feature Extraction then Classification

A CNN operates in two stages:

```mermaid
flowchart TD
    subgraph Stage1 ["Stage 1: Feature Extraction"]
        A["Input Image"] -->|"Convolution Filter"| B["Convolution Values"]
        B -->|"+ Bias + ReLU"| C["Feature Map"]
        C -->|"Max Pooling"| D["Reduced Features"]
    end
    subgraph Stage2 ["Stage 2: Classification"]
        D -->|"Flatten to 1D"| E["Input Layer"]
        E --> F["Hidden Layer<br/>(weights, bias, ReLU)"]
        F --> G["Output Layer<br/>(e.g., O=0.998, X=0.002)"]
    end
```

The output layer produces a probability for each class. In the "O" vs "X" example, after processing the max pooled features (1, 0, 0, 1) through a hidden layer with ReLU and output nodes, the network outputs 0.998 for "O" and 0.002 for "X", correctly classifying the image.

---

# Part 3 - Recurrent Neural Networks RNN

---

## Time Series Data

A **Time Series** is a collection of observations of well-defined data items obtained through **repeated measurements over time**. For example, measuring the value of retail sales each month of the year.

Applications of time series:

- **Financial Analysis** --- sales forecasting, inventory analysis, stock market analysis, price estimation
- **Weather Analysis** --- temperature estimation, climate change, seasonal shift recognition, weather forecasting

Time series data has a **sequential data nature**: it is a sequence of data points indexed in time order, consisting of successive measurements made from the same source over a fixed time interval.

---

## Why MLP and CNN are Not Suited for Time Series

Three key considerations for time series neural networks:

1. **Variable-length history** --- Company A may have 9 days of data while Company B has only 5. The network must be flexible to handle different sequence lengths.
2. **Sequential processing** --- The data must be processed in time order, with each value influenced by the preceding values.
3. **MLP and CNN are not suited** for this task due to the sequential nature of the data --- they process all inputs simultaneously without considering temporal ordering.

---

## RNN - The Feedback Loop

The **feedback loop** is what makes RNNs special. It allows the traditional neural network to handle **sequential input values** (i.e., time series data).

```mermaid
flowchart LR
    X["Input x1"] -->|"w1"| H["Hidden Node<br/>Sum + Activation"]
    H -->|"w3 * R1"| O["Output Node<br/>Sum"]
    O --> Y["Predicted Output"]
    H -->|"w2 * R1<br/>(Feedback Loop)"| H
```

The feedback loop feeds the output of the hidden node ($R_1$) back into itself, weighted by $w_2$. This means when the next input arrives, the hidden node receives both the new input AND the memory of what it computed from the previous input.

---

## RNN Sequential Processing Walkthrough

To predict tomorrow's share price using yesterday's and today's values:

**Step 1:** Feed **yesterday's actual value** into the RNN as input. This produces $R_1$ (the result of processing yesterday's value). The predicted "today" output at this step is ignored since we already know today's actual value.

**Step 2:** Feed **today's actual value** as input, combined with $R_1$ from the feedback loop. The hidden node now computes using both today's value AND the memory of yesterday's value. The output is the **predicted tomorrow**.

The feedback loop allows both yesterday and today values to **influence the prediction of tomorrow's values**.

It is common to **normalise** time series data before feeding it to an RNN (e.g., min-max scaling between 0 and 1, where 0 = Low, 0.5 = Medium, 1 = High).

---

## RNN with More Historical Data

If we have more past data (e.g., day before yesterday, yesterday, and today), we simply add more unfolding steps:

- **Step 1:** Process day before yesterday --> produces $R_1$ --> feedback
- **Step 2:** Process yesterday (with $R_1$) --> produces $R_2$ --> feedback
- **Step 3:** Process today (with $R_2$) --> produces **predicted tomorrow**

> [!important] No matter how many past steps you decompose the RNN for, the **weights and biases are always the same** --- inherited (shared) from one copy to the next. This weight sharing is fundamental to how RNNs work.

---

## Scaling Up RNN - The Exploding Gradient Problem

The more data we have, the harder it is to train an RNN. Too many RNN unfolds copy the weights and biases. The copies **amplify** the weights, causing two problems that affect backpropagation.

**The Exploding Gradient:** The gradients keep getting **larger and larger** as backpropagation progresses. This causes very large weight updates and makes gradient descent **diverge**.

When the feedback weight $w_2 > 1$ (e.g., $w_2 = 2$):

- After 4 unfolds: amplification = $w_2^4 = 2^4 = 16$ times
- After 50 unfolds: amplification = $w_2^{50} = 2^{50} = 1,125,899,906,842,624$ (huge)

Instead of gradient descent taking smaller steps near the optimal loss, it takes **very large steps**, bouncing back and forth away from the optimum. The solution appears to be limiting $w_2 < 1$, but this causes the opposite problem.

---

## Scaling Up RNN - The Vanishing Gradient Problem

**The Vanishing Gradient:** As backpropagation advances backward from the output layer towards the input layer, the gradients get **smaller and smaller** and approach zero. The weights of the initial layers remain nearly unchanged. Gradient descent **never converges** to the optimum.

When $w_2 < 1$ (e.g., $w_2 = 0.5 = 2^{-1}$):

- After 4 unfolds: attenuation = $w_2^4 = 2^{-4} = 0.0625$ times
- After 50 unfolds: attenuation = $w_2^{-50} = 2^{-50}$ (tiny, close to zero)

Gradient descent takes **extremely small steps** towards the optimal loss but never reaches it because the maximum number of iterations is hit first.

This is the fundamental dilemma of RNNs: $w_2 > 1$ causes explosion, $w_2 < 1$ causes vanishing. **LSTM** was designed to solve this.

---

# Part 4 - Long Short-Term Memory LSTM

---

## LSTM Overview

Long Short-Term Memory (LSTM) is a network that **avoids the vanishing and exploding gradient problems** in RNNs.

Unlike RNNs, which use just a **single feedback loop** for events that took place a long time ago, LSTM uses **two separate feedback loops** to reach future predictions from the long past. LSTM is a much more complex network than traditional MLP and RNNs.

Unlike RNNs and CNNs that use ReLU activation functions, LSTM uses a combination of **Sigmoid and Tanh** activation functions.

---

## LSTM Two Memory Paths

|Path|Name|Has Weights?|Role|
|---|---|---|---|
|**Long-Term Memory**|Cell State (green path)|**No weights or biases**|Carries information over long sequences without gradient problems|
|**Short-Term Memory**|Hidden State (pink path)|**Has weights** that modify it|Carries recent context, modified at each step|

> [!important] Having **no weights** in the Long-Term Memory path (Cell State) is precisely what avoids the vanishing and exploding gradient problem when scaled up. Without weights to multiply, there is no exponential amplification or decay.

---

## LSTM Activation Functions - Sigmoid and Tanh

**Sigmoid** takes any $x$ value and outputs a $y$ value between **0 and 1**. It acts as a **gate** --- determining what percentage of information to keep (1 = keep everything, 0 = forget everything).

$$f(x) = \frac{1}{1 + e^{-x}}$$

Examples: $f(10) = 0.99995$, $f(-10) = 0.00005$

**Tanh** takes any $x$ value and outputs a $y$ value between **-1 and 1**. It is used to create **potential memory** values that can be positive or negative.

$$f(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$

Examples: $f(2) = 0.96$, $f(-5) = -1$

---

## The Forget Gate

The first part of the LSTM is the **Forget Gate**. It determines the **percentage of the Long-Term Memory that should be remembered**.

Process:

1. Combine the Short-Term Memory (weighted) + Input (weighted) + Bias
2. Pass through **Sigmoid** activation function (output between 0 and 1)
3. **Multiply** the result by the current Long-Term Memory (Cell State)

Since sigmoid outputs between 0 and 1, the output determines how much of the long-term memory is retained. A value close to 1 means "remember almost everything". A value close to 0 means "forget almost everything".

**Worked Example (Remembered):** With Cell State = 2, Hidden State = 1, Input = 1:

$$(1 \times 2.70) + (1 \times 1.63) + 1.62 = 5.95$$

$$\sigma(5.95) = 0.997$$

$$0.997 \times 2 = 1.99 \quad \text{(Long-Term Memory barely reduced)}$$

**Worked Example (Forgotten):** With Cell State = 2, Hidden State = 1, Input = -10:

The large negative input drives the sigmoid output close to **0**, so $0 \times 2 = 0$. The Long-Term Memory is wiped to zero.

---

## The Input Gate

The second part of the LSTM **constructs new Long-Term Memory**. It has two parallel sub-components:

**Sub-component 1 --- % of potential memory to remember:**

1. Combine Short-Term Memory (weighted) + Input (weighted) + Bias
2. Pass through **Sigmoid** (determines what percentage of new memory to keep)

**Sub-component 2 --- Potential new Long-Term Memory:**

1. Combine Short-Term Memory (weighted) + Input (weighted) + Bias
2. Pass through **Tanh** (creates potential memory value between -1 and 1)

The two outputs are **multiplied** together (percentage x potential memory) to produce the **Potential Long-Term Memory Retained**. This is then **summed** with the output of the Forget Gate to produce the **New Long-Term Memory**.

**Worked Example:** With the forget gate output of 1.99:

$$\text{Sigmoid sub-component: } (1 \times 2) + (1 \times 1.65) + 0.62 = 4.27 \Rightarrow \sigma(4.27) = 1$$

$$\text{Tanh sub-component: } (1 \times 1.41) + (1 \times 0.94) - 0.32 = 2.03 \Rightarrow \tanh(2.03) = 0.97$$

$$\text{Retained: } 1 \times 0.97 = 0.97$$

$$\text{New Long-Term Memory: } 1.99 + 0.97 = 2.96$$

---

## The Output Gate

The final part of the LSTM **updates the Short-Term Memory**. Two steps:

**Step 1 --- Compute Potential Short-Term Memory:** The New Long-Term Memory (2.96) is passed through **Tanh**:

$$\tanh(2.96) = 0.99 \quad \text{(Potential Short-Term Memory)}$$

**Step 2 --- Compute % of Potential Short-Term Memory to Retain:**

1. Combine Short-Term Memory (weighted) + Input (weighted) + Bias
2. Pass through **Sigmoid**

$$(1 \times 4.38) + (1 \times -0.19) + 0.59 = 4.78 \Rightarrow \sigma(4.78) = 0.99$$

**New Short-Term Memory** = $0.99 \times 0.99 = 0.98$. This is also the **output of the LSTM unit**.

```mermaid
flowchart LR
    subgraph FG ["Forget Gate"]
        F1["Sigmoid"] -->|"% to keep"| F2["x Cell State"]
    end
    subgraph IG ["Input Gate"]
        I1["Sigmoid: % to remember"]
        I2["Tanh: Potential Memory"]
        I1 -->|"x"| I3["Retained Memory"]
        I2 --> I3
    end
    subgraph OG ["Output Gate"]
        O1["Tanh(New LTM)"]
        O2["Sigmoid: % to output"]
        O1 -->|"x"| O3["New Short-Term Memory<br/>(= LSTM Output)"]
        O2 --> O3
    end
    F2 -->|"+"| NewLTM["New Long-Term Memory"]
    I3 --> NewLTM
    NewLTM --> O1
```

---

## LSTM Applied Example - BaaBaa Share Prices

Using LSTM to predict Day 5 share price given Days 1-4 data (normalised: 0=Low, 0.5=Medium, 1=High). Initial Long-Term Memory = 0, Initial Short-Term Memory = 0.

|Step|Input (Day)|Value|Updated LTM|Updated STM|
|---|---|---|---|---|
|1|Day 1|0|-0.2|-0.13|
|2|Day 2|0.5|-0.2|-0.13|
|3|Day 3|0.25|-0.3|-0.2|
|4|Day 4|1|0.0|0.0|

**Predicted Day 5 = 0.0 (Low)**

Using two paths (Long-Term and Short-Term Memory), LSTM avoids the Exploding/Vanishing gradient problem and can handle **longer sequential input data** than RNNs.

---

# Part 5 - Tutorial - MLP Regression with House Prices

---

## MLP Theory Recap

The **Multi-Layer Perceptron (MLP)** is an artificial neural network widely used for classification and regression. MLP consists of fully connected dense layers that transform input data from one dimension to another. It is called "multi-layer" because it contains an input layer, one or more hidden layers, and an output layer.

The **McCulloch-Pitts neuron (Perceptron)** has one or more inputs, a bias, an activation function, and a single output. It receives inputs, multiplies them by weights, adds a bias, and passes the result through an activation function.

Once we have the output, we compare it to a known label and adjust the weights accordingly (weights usually start with random initialisation values) with backpropagation. This repeats until we reach maximum iterations or acceptable error.

> [!note] Neural networks tend to work better on GPUs than CPUs. Scikit-learn's MLP is not GPU-optimised. For GPU training, consider frameworks like TensorFlow or PyTorch.

---

## Forward Propagation

Data flows from input to output, with each neuron computing:

1. **Weighted Sum:** $z = \sum_i w_i x_i + b$
2. **Activation Function:** The weighted sum $z$ is passed through an activation function to introduce non-linearity (Sigmoid, ReLU, or Tanh)

---

## Loss Functions

**For classification** --- Binary Cross-Entropy:

$$L = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i \log(\hat{y}_i) + (1 - y_i)\log(1 - \hat{y}_i)\right]$$

**For regression** --- Mean Squared Error:

$$MSE = \frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2$$

---

## Backpropagation and Optimisation

**Backpropagation** minimises the loss by adjusting weights and biases:

1. Calculate gradients of the loss with respect to each weight using the chain rule
2. Propagate the error back through the network, layer by layer
3. Update weights using gradient descent: $w = w - \eta \cdot \frac{\partial L}{\partial w}$

**Optimisation algorithms:**

- **SGD** --- Updates weights based on a single sample or small batch
- **Adam** --- Incorporates momentum and adaptive learning rates for more efficient training
- **lbfgs** --- Quasi-Newton method, works well on smaller datasets

**hidden_layer_sizes** is a hyperparameter that accepts a tuple of integers specifying sizes of hidden layers. According to the size of the tuple, that many layers will be created. Default is `(100,)`.

---

## House Prices Dataset

This dataset contains U.S. Census Service housing information (21,613 records, 15 columns). Target variable: `price`.

Features include: id, bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront, view, condition, grade, sqft_above, sqft_basement, sqft_living15, sqft_lot15.

---

## MLP Regressor Implementation

**1) Load libraries:**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.neural_network import MLPRegressor
from sklearn import metrics
from sklearn.model_selection import GridSearchCV
```

**2) Load and explore dataset:**

```python
pd.set_option('display.float_format', '{:.2f}'.format)
df = pd.read_csv('/content/house_prices.csv')
df.describe(include="all").transpose()
```

**3) Preprocess --- StandardScaler:**

> [!warning] MLP is **sensitive to feature scaling**. You must apply the same scaling to the test set for meaningful results. Always fit the scaler on training data only, then transform both train and test.

The StandardScaler applies z-score standardisation:

$$z = \frac{x - \mu}{\sigma}$$

```python
# Assign input and output features
x = df.drop(['price', 'id'], axis=1)
y = df['price']

# Split data
trainX, testX, trainY, testY = train_test_split(x, y, test_size=0.5)

# Scale dataset with standard scaler
sc = StandardScaler()
scaler = sc.fit(trainX)
trainX_scaled = scaler.transform(trainX)
testX_scaled = scaler.transform(testX)
```

**4) Initiate and fit the MLP Regressor:**

```python
mlp_reg = MLPRegressor(hidden_layer_sizes=(150,100,50),
                       max_iter=300,
                       activation='relu',
                       solver='adam')
mlp_reg.fit(trainX_scaled, trainY)
```

This creates a network with 3 hidden layers containing 150, 100, and 50 neurons respectively, using ReLU activation and the Adam optimiser for up to 300 epochs.

**5) Evaluate the regression model:**

```python
y_pred = mlp_reg.predict(testX_scaled)

prediction_table = pd.DataFrame({'Actual': testY, 'Predicted': y_pred})
prediction_table.head(10)

print('Mean Absolute Error:', metrics.mean_absolute_error(testY, y_pred))
print('Mean Absolute Percentage Error MAPE:', metrics.mean_absolute_percentage_error(testY, y_pred))
print('Mean Squared Error:', metrics.mean_squared_error(testY, y_pred))
print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(testY, y_pred)))
print('Mean R-Square:', metrics.r2_score(testY, y_pred))
```

---

# Part 6 - Tutorial - MLP Classification with Wine Data

---

## Wine Dataset

This dataset contains results of chemical analysis of wines grown in the same region in Italy but derived from three different cultivars. The analysis determined the quantities of 13 constituents found in each of the three types of wines. The target variable `Wine` has three classes: **{1: Excellent, 2: Normal, 3: Poor}**. There are many more normal wines than excellent or poor ones.

178 records, 14 columns: Wine (target), Alcohol, Malic.acid, Ash, Acl, Mg, Phenols, Flavanoids, Nonflavanoid.phenols, Proanth, Color.int, Hue, OD, Proline.

**1) Load and explore:**

```python
df = pd.read_csv('/content/wine.csv')
df.info()
print(df.shape)
df.describe().transpose()

# Check distinct classes
df['Wine'].unique()
# Output: array([1, 2, 3])
```

**2) Preprocess --- define inputs, split, and scale:**

```python
X = df.drop('Wine', axis=1)
y = df['Wine']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
scaler.fit(X_train)  # Fit only on training data

X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)
```

---

## MLP Classifier with GridSearchCV

Use GridSearchCV to find optimal hyperparameters across activation functions, hidden layer architectures, solvers, and learning rate schedules:

```python
%%time
from sklearn.model_selection import GridSearchCV

params = {
    'activation': ['relu', 'tanh', 'logistic', 'identity'],
    'hidden_layer_sizes': [(13,), (50,100,), (50,75,100,)],
    'solver': ['adam', 'sgd', 'lbfgs'],
    'learning_rate': ['constant', 'adaptive', 'invscaling'],
    'max_iter': [500]
}

mlp_classif_grid = GridSearchCV(MLPClassifier(random_state=123),
                                 param_grid=params, n_jobs=-1, cv=5, verbose=5)
mlp_classif_grid.fit(X_train, y_train)

print('Train Accuracy : %.3f' % mlp_classif_grid.best_estimator_.score(X_train, y_train))
print('Test Accuracy : %.3f' % mlp_classif_grid.best_estimator_.score(X_test, y_test))
print('Best Accuracy Through Grid Search : %.3f' % mlp_classif_grid.best_score_)
print('Best Parameters : ', mlp_classif_grid.best_params_)
```

Then retrain with the best parameters found:

```python
mlp = MLPClassifier(activation='relu', hidden_layer_sizes=(50,100),
                    learning_rate='constant', solver='adam', max_iter=500)
mlp.fit(X_train, y_train)
```

---

## Predictions and Evaluation

```python
predictions = mlp.predict(X_test)

from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# Confusion matrix
mlp_cm_test = confusion_matrix(y_test, predictions, labels=mlp.classes_)
disp = ConfusionMatrixDisplay(mlp_cm_test, display_labels=mlp.classes_)
disp.plot()

# Classification report
print(classification_report(y_test, predictions))
```

---

> [!summary] Week 08 Key Concepts
> 
> - **Deep Learning** uses many hidden layers (100-200) and learns features automatically from data, unlike traditional ML which requires manual feature extraction
> - **CNNs** solve image recognition challenges through convolution filters (learn spatial patterns), feature maps (capture pixel correlations), and max pooling (reduce dimensionality and provide shift invariance)
> - **RNNs** handle sequential/time series data through a feedback loop, but suffer from **exploding gradient** ($w > 1$) and **vanishing gradient** ($w < 1$) when sequences are long
> - **LSTMs** solve gradient problems using two paths: Long-Term Memory (Cell State, no weights) and Short-Term Memory (Hidden State, with weights), managed through three gates: Forget Gate, Input Gate, Output Gate
> - **MLP in Scikit-learn**: always StandardScale your data, use `MLPRegressor` for regression and `MLPClassifier` for classification, tune with `GridSearchCV` over activation functions, hidden layer sizes, solvers, and learning rates
## Table of Contents

- [[#Part 1 - Artificial Neural Networks]]
    - [[#Biological Inspiration]]
    - [[#ANN Structure]]
    - [[#Determining the Number of Hidden Nodes and Layers]]
    - [[#How a Simple ANN Works - Drug Dosage Example]]
    - [[#Weight Initialisation Techniques]]
    - [[#The Role of Weights and Biases]]
    - [[#Activation Functions]]
    - [[#The Perceptron and McCulloch-Pitts Neuron]]
    - [[#Hidden Node Processing Walkthrough]]
    - [[#Making Predictions with the Fitted ANN]]
    - [[#ANN Fitting Complex Data]]
    - [[#Multi-Layer Perceptron MLP]]
    - [[#The Chain Rule]]
    - [[#The Cost Function (Loss Function)]]
    - [[#Applying the Chain Rule to the Loss Function]]
    - [[#The Gradient Descent Algorithm]]
    - [[#The Learning Rate]]
    - [[#Gradient Descent vs Stochastic Gradient Descent]]
    - [[#Other Optimisers]]
    - [[#Training ANN with Back Propagation]]
    - [[#Epochs and Overfitting]]
    - [[#Advantages of ANNs]]
    - [[#Disadvantages of ANNs]]
- [[#Part 2 - Tutorial - Ensemble Learning with Python]]
    - [[#The Dataset - Impact of Mobile Phone on Students Academic Performance]]
    - [[#Data Loading and Preprocessing]]
    - [[#Building Base Learners]]
        - [[#Naive Bayes Base Learner]]
        - [[#Logistic Regression Base Learner]]
        - [[#Decision Tree Base Learner]]
    - [[#Voting Ensembles]]
        - [[#Hard Voting]]
        - [[#Soft Voting]]
    - [[#Bootstrap Aggregation BAGGING]]
        - [[#Random Forest Implementation]]
        - [[#Random Forest Hyperparameters]]
    - [[#Boosting]]
        - [[#AdaBoost Implementation]]
        - [[#AdaBoost Hyperparameters]]
    - [[#Predicting Your Own Academic Performance]]
- [[#Part 3 - Machine Learning Ethical Concerns]]
    - [[#Bias and Fairness]]
    - [[#Transparency and Explainability]]
    - [[#Accountability]]
    - [[#Privacy]]
    - [[#Economic Impact]]
    - [[#Other Ethical Considerations]]

---

# Part 1 - Artificial Neural Networks

---

## Biological Inspiration

Human brain cells, called neurons, form a complex, highly interconnected network and send electrical signals to each other to help humans process information. Similarly, an artificial neural network is made of artificial neurons that work together to solve a problem.

---

## ANN Structure

An ANN consists of three types of layers:

```mermaid
flowchart LR
    subgraph Input_Layer ["Input Layer"]
        I1["Input Node 1"]
        I2["Input Node 2"]
        I3["Input Node N"]
    end
    subgraph Hidden_Layer ["Hidden Layer(s)"]
        H1["Hidden Node 1"]
        H2["Hidden Node 2"]
    end
    subgraph Output_Layer ["Output Layer"]
        O1["Output Node"]
    end
    I1 --> H1
    I1 --> H2
    I2 --> H1
    I2 --> H2
    I3 --> H1
    I3 --> H2
    H1 --> O1
    H2 --> O1
```

- **Input Layer** --- Receives the raw input features
- **Hidden Layer(s)** --- Performs intermediate computations; where the learning happens
- **Output Layer** --- Produces the final prediction

---

## Determining the Number of Hidden Nodes and Layers

There are several rule-of-thumb methods for determining the number of neurons in hidden layers:

- The number of hidden neurons should be **between the size of the input layer and the size of the output layer**
- The number of hidden neurons should be **2/3 the size of the input layer, plus the size of the output layer**
- The number of hidden neurons should be **less than twice the size of the input layer**

The number of neurons and layers also depends on: training cases, amount of outliers, the complexity of the data to be learned, and the type of activation functions used.

Most problems can be solved by using a **single hidden layer** with the number of neurons equal to the **mean of the input and output layers**. If too few neurons are chosen, it may lead to **underfitting (high bias)**. If too many neurons are chosen, it may lead to **overfitting (high variance)** and increases training time.

---

## How a Simple ANN Works - Drug Dosage Example

When a new drug is available for trial, the treatment is sometimes fractioned. Different participants may be given the drug dose in portions (percentages) over a period of time.

During a drug trial, participants were given 3 levels of doses: Low, Medium, and High. The highest dosage portion is 100% and the lowest is 0%, scaled to 0 to 1.

The key observation: you **cannot fit a straight line** to fit all the three groups to predict the effectiveness of the three dosages. The effectiveness is close to 0 for low dose, close to 1 for medium doses, and then close to 0 again for high dosages. This is a **non-linear** relationship that a simple linear model cannot capture --- but an ANN can.

---

## Weight Initialisation Techniques

The neural network starts with **unknown parameter values**, and these are estimated when the NN is fitted to the data. Before training begins, the weights must be initialised. There are different approaches:

**Zero Initialisation (all weights set to 0):** All weights have the same value in subsequent iterations. This makes hidden layers symmetric, and this process continues for all iterations. Initialising weights with zero makes the network **no better than a linear model**. This is not recommended.

**Random Initialisation (weights set to random values):** This addresses the problems of zero initialisation since it prevents neurons from learning the same features of their inputs. The goal is to make each neuron learn **different functions** of its input. This technique gives much better accuracy than zero initialisation. It is used to **break the symmetry**. It is better to assign random values except 0 to weights.

**Heuristic-based Initialisation:** Some methods incorporate the type of activation function used with extra scaling (multiplication) to the random weight. Examples include:

- **He-et-al Initialisation** --- designed for ReLU activation functions
- **Xavier Initialisation** --- designed for sigmoid/tanh activation functions

---

## The Role of Weights and Biases

Each connection in an ANN has an associated **weight (w)** and each node has a **bias (b)**. These are the learnable parameters of the network.

The weights and biases on the connections **slice, flip, squeeze or stretch** the activation function shape to form new shapes. This is how the network learns to fit complex data patterns.

In the drug dosage example, after fitting the network, the estimated parameters were:

- Weight from input to hidden node 1: **+2.14**
- Weight from input to hidden node 2: **+1.29**
- Weight from hidden to output: **-0.58**
- Plus bias values at each node

These parameters were estimated during the training process using **back propagation**.

---

## Activation Functions

The activation function in an ANN is like a fabric that will be **reshaped by the parameter values** to fit the data. It introduces non-linearity into the network, allowing it to learn complex patterns.

Common activation functions include:

|Activation Function|Description|Use Case|
|---|---|---|
|**Sigmoid**|S-shaped curve, outputs between 0 and 1|Binary classification output layer|
|**ReLU** (Rectified Linear Unit)|Outputs 0 for negative inputs, linear for positive|Most common in hidden layers|
|**Softplus**|Smooth approximation of ReLU|Hidden layers|
|**Tanh**|S-shaped curve, outputs between -1 and 1|Hidden layers|
|**Softmax**|Outputs probability distribution across classes|Multi-class classification output layer|

---

## The Perceptron and McCulloch-Pitts Neuron

A single artificial neuron (perceptron) computes:

$$output = f\left(\sum_{i=1}^{n} w_i \cdot x_i + b\right)$$

Where:

- $x_i$ are the inputs
- $w_i$ are the weights
- $b$ is the bias
- $f$ is the activation function
- The $\sum$ represents the weighted sum of inputs plus bias

The neuron first computes the **weighted sum** of its inputs, adds the **bias**, then passes the result through an **activation function** to produce the output.

---

## Hidden Node Processing Walkthrough

Each hidden node processes data in the same way:

**Hidden Node #1:**

1. Compute the input: $w_1 \cdot x_1 + b_1$ (weighted input plus bias)
2. Pass through the activation function to get $R_1$
3. Multiply by the output weight: $w_3 \cdot R_1$

**Hidden Node #2:**

1. Compute the input: $w_2 \cdot x_1 + b_2$ (weighted input plus bias)
2. Pass through the activation function to get $R_2$
3. Multiply by the output weight: $w_4 \cdot R_2$

**Output Node:**

1. Sum the contributions from all hidden nodes: $w_3 \cdot R_1 + w_4 \cdot R_2 + b_{output}$
2. Pass through the output activation function to produce the final prediction

```mermaid
flowchart LR
    X["Input: x"] -->|"w1"| H1["Hidden 1: sum + activation = R1"]
    X -->|"w2"| H2["Hidden 2: sum + activation = R2"]
    H1 -->|"w3"| O["Output: w3*R1 + w4*R2 + b"]
    H2 -->|"w4"| O
    O --> P["Final Prediction"]
```

---

## Making Predictions with the Fitted ANN

Using the drug dosage example with the fitted parameters, to predict the dosage efficiency for a portion of 0.5:

The input value 0.5 is fed through the network, processed by each hidden node using the estimated weights and biases, and the output node combines the results to produce a prediction of **Efficiency = 1.03**.

---

## ANN Fitting Complex Data

ANN is very good at fitting a line to given data by **adding more hidden nodes**. This is especially true for data that is complex with high variations, including non-linear data. By adding more nodes and layers, the network can approximate increasingly complex functions.

---

## Multi-Layer Perceptron MLP

A Multi-Layer Perceptron (MLP) contains **one or more hidden layers** (apart from one input and one output layer). This is the most common form of ANN used in practice.

```mermaid
flowchart LR
    subgraph IL ["Input Layer"]
        I1["x1"]
        I2["x2"]
        I3["x3"]
    end
    subgraph HL1 ["Hidden Layer 1"]
        H1["h1"]
        H2["h2"]
        H3["h3"]
        H4["h4"]
    end
    subgraph HL2 ["Hidden Layer 2"]
        H5["h5"]
        H6["h6"]
        H7["h7"]
    end
    subgraph OL ["Output Layer"]
        O1["y"]
    end
    I1 --> H1 & H2 & H3 & H4
    I2 --> H1 & H2 & H3 & H4
    I3 --> H1 & H2 & H3 & H4
    H1 --> H5 & H6 & H7
    H2 --> H5 & H6 & H7
    H3 --> H5 & H6 & H7
    H4 --> H5 & H6 & H7
    H5 --> O1
    H6 --> O1
    H7 --> O1
```

---

## The Chain Rule

Derivatives are used to find the **slope of the tangent line** at any point along a curve. The chain rule allows us to compute derivatives of **composite functions** --- functions that are composed of other functions.

Consider a chain of relationships:

- IQ affects Hours of Study
- Hours of Study affects Grade

The chain rule tells us: how fast does **Grade** change with respect to **IQ**?

$$\frac{dGrade}{dIQ} = \frac{dGrade}{dHours} \times \frac{dHours}{dIQ}$$

This chain derivative shows how fast or slow Grade changes with respect to IQ. The chain rule is fundamental to how neural networks learn because the network is itself a chain of composed functions (layers).

---

## The Cost Function (Loss Function)

The Cost Function, also known as the **Loss Function**, is the technique of evaluating the **performance of the algorithm/model**. It takes both predicted outputs by the model and actual outputs and calculates **how much wrong** the model was in its prediction. It outputs a **higher number** if predictions differ a lot from the actual values.

A commonly used cost function is the **Sum of Squared Residuals (SSR)**:

$$SSR = \sum (Observed - Predicted)^2 = \sum Residual^2$$

Where each residual is:

$$Residual = Observed - Predicted$$

To fit the line closer to the actual data points, we adjust the parameters (weights and biases). As we adjust the parameters to get closer to the actual data points, the residuals shrink and the SSR decreases towards zero.

---

## Applying the Chain Rule to the Loss Function

The chain rule is applied to compute how the loss function changes with respect to each parameter in the network. For example, to find how the SSR changes when we adjust the intercept (bias):

$$\frac{dSSR}{dIntercept} = \frac{dSSR}{dResidual^2} \times \frac{dResidual^2}{dResidual} \times \frac{dResidual}{dIntercept}$$

This chain derivative shows how fast or slow the Loss Function changes with respect to the intercept. This same principle extends to every weight and bias in the entire network.

---

## The Gradient Descent Algorithm

Finding the best parameter values by trial and error (plugging in many values to find the minimal SSR) is a resource-consuming process. **Gradient Descent** solves this problem efficiently.

How Gradient Descent works:

1. Start from a **random value** for the parameter (e.g., intercept)
2. Compute the derivative (slope) of the loss function at that point
3. Take a **big step** when far from the optimal solution (steep slope)
4. Take **smaller steps** as it gets closer to the optimal solution (flatter slope)
5. The closer the Gradient Descent gets to the optimal value, the slope approaches **zero** --- this is where it takes smaller and smaller steps

```mermaid
flowchart TD
    A["Start: Random Parameter Value"] --> B["Calculate Loss (SSR)"]
    B --> C["Calculate Derivative<br/>(slope of loss curve)"]
    C --> D{"Slope close<br/>to zero?"}
    D -->|"No: steep slope"| E["Take BIG step<br/>in direction of steepest descent"]
    E --> B
    D -->|"Yes: flat slope"| F["Take small step"]
    F --> G{"Converged?"}
    G -->|"No"| B
    G -->|"Yes"| H["Optimal Parameter Found"]
```

The derivative of the SSR function with respect to the parameter is calculated using the **chain rule**. The gradient descent uses these derivatives to navigate towards the lowest SSR.

---

## The Learning Rate

To ensure that Gradient Descent does not start with a random step that is too big, the step size is multiplied by a small number called the **Learning Rate**.

The Learning Rate is a **hyperparameter** that defines the adjustment in the weights of a neural network with respect to the loss gradient descent. It determines **how fast or slow** we move towards the optimal weights.

- The learning rate is a configurable hyperparameter with a **small positive value**, often in the range between **0.0 and 1.0**
- It controls how quickly the model adapts to the problem (the adjustment in weights and biases)
- **Too large:** The model may overshoot the optimal value and diverge
- **Too small:** The model will take too long to converge and may get stuck in local minima

To optimise both the intercept (bias) and the slope (weight) simultaneously, we need a **3D graph** showing the loss surface. Gradient descent navigates this multi-dimensional surface to find the global minimum.

---

## Gradient Descent vs Stochastic Gradient Descent

|Aspect|Gradient Descent (GD)|Stochastic Gradient Descent (SGD)|
|---|---|---|
|**Data used per update**|Runs through **ALL** samples in the training set for a single parameter update|Uses **ONLY A SUBSET** of training samples for each parameter update|
|**Speed**|Slower for large datasets|**Faster** --- starts improving from the first subsample|
|**Convergence**|Converges to a better minimum|Converges **much faster** but error is not as well minimised|
|**When to use**|Smaller datasets where precision matters|Very large datasets where GD would take too long|

If the number of training samples is very large, GD may take too long because in every iteration it runs through the complete training dataset. SGD is faster because it uses only one training subsample and starts improving immediately.

---

## Other Optimisers

Besides SGD and GD, there are several other solvers (optimisers) used in neural network training:

- **Momentum** --- Accelerates SGD by adding a fraction of the previous update
- **Nesterov Accelerated Gradient** --- A variant of momentum with look-ahead
- **Adagrad** --- Adapts learning rate per-parameter based on history
- **AdaDelta** --- Extension of Adagrad that reduces its aggressive decay
- **Adam** --- Combines ideas from Momentum and RMSprop; very popular default choice
- **RMSprop** --- Adapts per-parameter learning rates using a moving average of squared gradients

---

## Training ANN with Back Propagation

The full training process of an ANN (MLP) using back propagation:

**Step 1 --- Initialisation:** Initialise weights and biases (using one of the initialisation techniques described above).

**Step 2 --- Forward Propagation:** Using the given input X, weights W, and biases b, for every layer compute a linear combination of inputs and weights and then apply the activation function. At the final layer, this gives the prediction.

**Step 3 --- Calculate Loss:** Compare the prediction to the actual value using the cost function (e.g., SSR).

**Step 4 --- Back Propagation:** Using the chain rule, compute the gradient of the loss with respect to every weight and bias in the network, propagating backwards from the output layer to the input layer.

**Step 5 --- Update Parameters:** Adjust the weights and biases using the computed gradients and the learning rate.

**Step 6 --- Repeat** steps 2--5 for **n epochs** until the loss function is minimised, without overfitting the training data.

```mermaid
flowchart LR
    A["1. Initialise<br/>Weights & Biases"] --> B["2. Forward<br/>Propagation"]
    B --> C["3. Calculate<br/>Loss"]
    C --> D["4. Back<br/>Propagation<br/>(Chain Rule)"]
    D --> E["5. Update<br/>Parameters"]
    E --> F{"Converged or<br/>max epochs?"}
    F -->|"No"| B
    F -->|"Yes"| G["Trained Model"]
```

---

## Epochs and Overfitting

An **epoch** is one complete pass through the entire training dataset. Training proceeds over multiple epochs.

The relationship between epochs and overfitting:

- **More epochs = More training = Risk of overfitting**
- Initially, random weights produce poor predictions
- As training progresses (more epochs), the model learns the underlying patterns
- Eventually, with too many epochs, the model starts memorising the training data instead of learning generalisable patterns

This is why monitoring training and validation loss over epochs is critical --- training should stop when the validation loss begins to increase (early stopping).

---

## Advantages of ANNs

- **Non-linearity:** Can model non-linear complex data sets
- **Input-Output Mapping:** Can derive a relationship between a set of input and output responses, and is capable of capturing interactions between predictors
- **Adaptivity:** The ability to learn allows the network to adapt to changes in the surrounding environment
- **Evidential Response:** Can provide a confidence level to a given solution

---

## Disadvantages of ANNs

- **Resource Expensive:** Can take a very long time to train a model
- **Black-box Nature:** Can be very hard to interpret how an ANN reached a decision on predictions
- **Easy Overfitting:** Quality predictions need a large amount of data
- **Trial and Error Design:** The selection of hidden nodes and training parameters is a heuristic. Few guidelines exist to determine the best network structure

---

# Part 2 - Tutorial - Ensemble Learning with Python

---

Ensemble learning is a machine learning technique that enhances accuracy and resilience in forecasting by merging predictions from multiple models. It aims to mitigate errors or biases that may exist in individual models by leveraging the collective intelligence of the ensemble.

The underlying concept is to combine the outputs of diverse models to create a more precise prediction. By considering multiple perspectives and utilising the strengths of different models, ensemble learning improves the overall performance of the learning system.

---

## The Dataset - Impact of Mobile Phone on Students Academic Performance

This dataset explores the relationship between students' health and use of mobile phone and their academic performance. It contains 563 records, each representing a student.

All variables are categorical in nature (encoded numerically). The target variable is `Academic performance`.

|Variable|Description|Encoding|
|---|---|---|
|`Names`|Student names|Dropped (irrelevant)|
|`Age`|Age range|0: 16-21, 1: 21-25, 2: 26-30, 3: 31-35|
|`Gender`|Gender|0: Female, 1: Male|
|`Mobile Phone`|Owns a mobile phone|0: No, 1: Yes (Dropped --- no variance)|
|`Mobile Operating System`|OS type|0: Android, 1: iOS|
|`Mobile phone use for education`|Educational use frequency|0: Frequently, 1: Rarely, 2: Sometimes|
|`Mobile phone activities`|Educational activities|0: All, 1: Messaging, 2: Social media, 3: Web-browsing|
|`Helpful for studying`|Helpful?|0: No, 1: Yes|
|`Educational Apps`|Apps used|0: Ed. videos, 1: Language, 2: Productivity, 3: Study planner|
|`Daily usages`|Daily hours for education|0: <2, 1: 2-4, 2: 4-6, 3: >6|
|`Performance impact`|Belief about impact|1: Strongly disagree ... 5: Strongly agree|
|`Usage distraction`|Distraction context|0: During Class, 1: During Exams, 2: Not Distracting, 3: While Studying|
|`Attention span`|Affected?|0: No, 1: Yes|
|`Useful features`|Most useful feature|0: Calculator, 1: Camera, 2: Internet, 3: Notes App|
|`Health Risks`|Awareness|0: No, 1: Only Partially, 2: Yes|
|`Beneficial subject`|Best subject for phone use|0: Browsing Material, 1: Coding, 2: Research|
|`Usage symptoms`|Symptoms experienced|0: All, 1: Anxiety/Stress, 2: Headaches, 3: None, 4: Sleep disturbance|
|`Symptom frequency`|Frequency|0: Frequently, 1: Never, 2: Rarely, 3: Sometimes|
|`Health precautions`|Precautions taken|0: Limiting Screen Time, 1: None, 2: Taking Breaks, 3: Blue Light Filter|
|`Academic performance`|**TARGET**|0: Fair (50-69%), 1: Good (>70%), 2: Poor (0-49%)|

---

## Data Loading and Preprocessing

```python
import pandas as pd

# Load the dataset
df = pd.read_csv('/content/Impact_of_Mobile_Phone_on_Students_Performance.csv')
df.head()

# All variables are categorical, convert their type and display stats
df.astype('object').describe().transpose()
```

**Preprocessing steps:**

- Drop `Names` --- it is an unnecessary variable that neither affects the target nor any other input
- Drop `Mobile Phone` --- it is useless since it has no change of values (all students own one)
- Split into features (X) and target (y)

```python
# Split the data into inputs and targets
X = df.drop(columns = ['Names', 'Mobile Phone', 'Academic performance'])
y = df['Academic performance']

# Split data into train and test sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y)
```

---

## Building Base Learners

Every model has its strengths and weaknesses. Ensemble models can be beneficial by combining individual models to help hide the weaknesses of an individual model. We build three different base learners to compare performance before ensembling.

### Naive Bayes Base Learner

```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

nb = MultinomialNB()
nb = nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)

print("Classification report for NB")
print(classification_report(y_test, y_pred_nb))

nb_cm = confusion_matrix(y_test, y_pred_nb)
disp = ConfusionMatrixDisplay(confusion_matrix=nb_cm, display_labels=nb.classes_)
disp.plot()
```

### Logistic Regression Base Learner

```python
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression()
lr = lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("Classification report for LR")
print(classification_report(y_test, y_pred_lr))

lr_cm = confusion_matrix(y_test, y_pred_lr)
disp = ConfusionMatrixDisplay(confusion_matrix=lr_cm, display_labels=lr.classes_)
disp.plot()
```

### Decision Tree Base Learner

```python
from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier()
dt = dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

print("Classification report for DT")
print(classification_report(y_test, y_pred_dt))

dt_cm = confusion_matrix(y_test, y_pred_dt)
disp = ConfusionMatrixDisplay(confusion_matrix=dt_cm, display_labels=dt.classes_)
disp.plot()
```

---

## Voting Ensembles

A Voting Classifier is an ensemble model that makes the prediction by combining the predictions of multiple base learners. For example, if three models predict [1, 0, 1] for the target variable, the final prediction would be 1 since two out of three models predicted 1.

### Hard Voting

In hard voting, the ensemble outputs the **mode** of the base classifiers' predictions --- i.e., the class that received the most votes.

```python
from sklearn.ensemble import VotingClassifier

# Create a dictionary of our base learner models
base_learners = [('NB', nb), ('LR', lr)]

# Create our voting classifier, inputting our models
ensemble_learner = VotingClassifier(base_learners, voting='hard')

# Fit model to training data
ensemble_learner = ensemble_learner.fit(X_train, y_train)
y_pred_ensembler = ensemble_learner.predict(X_test)

# Evaluate
print("Classification report for Ensemble (Hard Voting)")
print(classification_report(y_test, y_pred_ensembler))

ensemble_learner_cm = confusion_matrix(y_test, y_pred_ensembler)
disp = ConfusionMatrixDisplay(confusion_matrix=ensemble_learner_cm,
                               display_labels=ensemble_learner.classes_)
disp.plot()
```

### Soft Voting

In soft voting, the base classifiers output **probabilities or numerical scores**. The ensemble calculates the **average probability** across all base learners and compares it to a threshold value, selecting the class with the highest average probability.

```python
from sklearn.ensemble import VotingClassifier

base_learners = [('NB', nb), ('LR', lr)]

# Note: voting='soft' instead of 'hard'
ensemble_learner = VotingClassifier(base_learners, voting='soft')

ensemble_learner = ensemble_learner.fit(X_train, y_train)
y_pred_ensembler = ensemble_learner.predict(X_test)

print("Classification report for Ensemble (Soft Voting)")
print(classification_report(y_test, y_pred_ensembler))

ensemble_learner_cm = confusion_matrix(y_test, y_pred_ensembler)
disp = ConfusionMatrixDisplay(confusion_matrix=ensemble_learner_cm,
                               display_labels=ensemble_learner.classes_)
disp.plot()
```

> [!note] Hard vs Soft Voting **Hard-voting** ensembles output the **mode** of the base classifiers' predictions. **Soft-voting** ensembles **average the predicted probabilities** (or scores) and select the class with the highest average. Soft voting generally performs better when the base classifiers can output well-calibrated probabilities.

---

## Bootstrap Aggregation BAGGING

The idea behind bagging is combining the results of multiple models to get a generalised result. If you create all the models on the same set of data and combine them, they will likely give the same result. The solution is **bootstrapping** --- a sampling technique that creates subsets of observations from the original dataset **with replacement**.

The bagging process:

1. Multiple subsets are created from the original dataset, selecting observations **with replacement**
2. A base model (weak model) is created on each of these subsets
3. The models run **in parallel** and are **independent** of each other
4. The final predictions are determined by **combining** the predictions from all the models

### Random Forest Hyperparameters

|Hyperparameter|Description|
|---|---|
|`n_estimators`|Number of decision trees. Higher = stronger but slower training|
|`criterion`|Function used for splitting. Measures quality of a split|
|`max_features`|Maximum features allowed per split. Higher = better performance but less diversity|
|`max_depth`|Maximum depth of each tree|
|`min_samples_split`|Minimum samples required to split an internal node|
|`min_samples_leaf`|Minimum samples required at a leaf node. Smaller = more prone to noise|
|`max_leaf_nodes`|Maximum number of leaf nodes per tree|
|`n_jobs`|Number of parallel jobs. Set to -1 to use all cores|
|`random_state`|Seed for reproducibility|

Random Forest **randomly** selects data points (bootstrapping) and features and builds **multiple trees** (Forest).

### Random Forest Implementation

```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier()

# Create a dictionary of all values we want to test for n_estimators
params_rf = {'n_estimators': [50, 100, 200]}

# Use gridsearch to test all values for n_estimators
rf_gs = GridSearchCV(rf, params_rf, cv=10)

# Fit model to training data
rf_gs.fit(X_train, y_train)

# Save best model
rf_best = rf_gs.best_estimator_

# Check best n_estimators value
print(rf_gs.best_params_)

# Make prediction on the test data
y_pred_rf = rf_best.predict(X_test)

# Evaluate
print("Classification report for RF")
print(classification_report(y_test, y_pred_rf))

rf_cm = confusion_matrix(y_test, y_pred_rf)
disp = ConfusionMatrixDisplay(confusion_matrix=rf_cm, display_labels=rf_best.classes_)
disp.plot()
```

The performance of the Random Forest is typically better than the performance of a single fully grown decision tree.

---

## Boosting

If a data point is incorrectly predicted by the first model, and then the next (probably all models), combining the predictions will not help. Boosting addresses this by training models **sequentially**, where each subsequent model attempts to correct the errors of the previous model.

The boosting process:

1. A subset is created from the original dataset
2. Initially, all data points are given **equal weights**
3. A base model is created on this subset
4. This model is used to make predictions on the whole dataset
5. Errors are calculated using actual values and predicted values
6. Observations that are **incorrectly predicted are given higher weights**
7. Another model is created and predictions are made (this model tries to **correct the errors** from the previous model)
8. Multiple models are created, each correcting the errors of the previous model
9. The final model (strong learner) is the **weighted mean** of all the models (weak learners)

### AdaBoost Hyperparameters

|Hyperparameter|Description|
|---|---|
|`estimator`|Type of base estimator. Default: `DecisionTreeClassifier(max_depth=1)` --- a decision stump|
|`n_estimators`|Number of base estimators. Default: 10. Higher values generally improve performance|
|`max_depth`|Maximum depth of each individual estimator|
|`random_state`|Seed for reproducibility|

### AdaBoost Implementation

```python
from sklearn.ensemble import AdaBoostClassifier

# Specify the type of weak learner you want to boost (base model)
base_model = DecisionTreeClassifier(max_depth=1)
AdaBoost = AdaBoostClassifier(estimator=base_model)

# Create a dictionary of all values we want to test for n_estimators
params_AdaBoost = {'n_estimators': [50, 100, 200, 500, 1000]}

# Use gridsearch to test all values for n_estimators
AdaBoost_gs = GridSearchCV(AdaBoost, params_AdaBoost, cv=10)

# Fit model to training data
AdaBoost_gs.fit(X_train, y_train)

# Save best model
AdaBoost_best = AdaBoost_gs.best_estimator_

# Check best n_estimators value
print(AdaBoost_gs.best_params_)

# Make prediction on the test data
y_pred_AdaBoost = AdaBoost_best.predict(X_test)

# Evaluate
print("Classification report for AdaBoost")
print(classification_report(y_test, y_pred_AdaBoost))

AdaBoost_cm = confusion_matrix(y_test, y_pred_AdaBoost)
disp = ConfusionMatrixDisplay(confusion_matrix=AdaBoost_cm,
                               display_labels=AdaBoost_best.classes_)
disp.plot()
```

---

## Predicting Your Own Academic Performance

You can use your best machine learning classifier to predict your own academic performance by filling in the survey data and creating a new DataFrame:

```python
# Create a new DataFrame from scratch to predict Academic performance
data = []
data.append({"Age": value,
             "Gender": value,
             "Mobile Operating System": value,
             "Mobile phone use for education": value,
             "Mobile phone activities": value,
             "Helpful for studying": value,
             "Educational Apps": value,
             "Daily usages": value,
             "Performance impact": value,
             "Usage distraction": value,
             "Attention span": value,
             "Useful features": value,
             "Health Risks": value,
             "Beneficial subject": value,
             "Usage symptoms": value,
             "Symptom frequency": value,
             "Health precautions": value})

df2 = pd.DataFrame(data)

# Add a new column with the predicted academic performance
# Replace 'model' with your best model variable (e.g., rf_best, AdaBoost_best, etc.)
df2["Predicted academic performance"] = model.predict(df2)
df2.head()
```

Replace `value` with your own encoded answers from the survey, and replace `model` with whichever classifier performed best (e.g., `rf_best`, `AdaBoost_best`, `ensemble_learner`, etc.).

---

# Part 3 - Machine Learning Ethical Concerns

Ethical issues with machine learning classification arise from the potential for bias, lack of transparency, and accountability, particularly when algorithms are used in high-stakes decision-making.

---

## Bias and Fairness

Machine learning models are trained on data, and if that data reflects existing societal biases, the models can **perpetuate and even amplify** those biases, leading to unfair or discriminatory outcomes. For example, a loan application system trained on biased data might unfairly deny loans to certain demographic groups.

**Mitigation:** Careful data collection and preprocessing, bias detection and mitigation techniques, and ongoing monitoring are crucial.

---

## Transparency and Explainability

"Black box" algorithms, where the decision-making process is opaque, can raise ethical concerns, especially in areas like criminal justice or healthcare. Stakeholders need to understand **why** a model made a particular decision.

**Mitigation:** Developing **Explainable AI (XAI)** techniques that can provide insights into how models make decisions is important.

---

## Accountability

When algorithms make decisions with real-world consequences, it is essential to establish **who is accountable** for those decisions and how to address errors or harms.

**Mitigation:** Clear lines of responsibility and mechanisms for redress are needed.

---

## Privacy

Machine learning models often rely on large datasets, which can include **sensitive personal information**. The collection, storage, and use of this data raises significant privacy concerns.

**Mitigation:** Data anonymisation, differential privacy techniques, and robust data governance frameworks are necessary.

---

## Economic Impact

The deployment of AI and ML can have significant economic consequences, potentially leading to **job displacement** or **exacerbating inequality**.

**Mitigation:** Addressing the economic impact of AI through retraining programs, social safety nets, and other policies is crucial.

---

## Other Ethical Considerations

- **Data quality and quantity:** Ensuring that the data used to train ML models is accurate, representative, and sufficient is essential
- **Human oversight:** Maintaining human oversight and control over AI systems, especially in critical applications, is important
- **Informed consent:** Users should be aware when AI is being used to make decisions that affect them
- **Dual use:** ML techniques developed for beneficial purposes could be repurposed for harmful applications
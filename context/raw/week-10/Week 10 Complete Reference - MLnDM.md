## Table of Contents

- [[#Part 1 - Supervised vs Unsupervised Learning]]
- [[#Part 2 - Clustering Fundamentals]]
    - [[#What is Clustering]]
    - [[#Clustering Types]]
    - [[#What Does Good Clustering Look Like]]
    - [[#The Silhouette Score]]
    - [[#Desirable Properties of a Clustering Algorithm]]
- [[#Part 3 - K-Means Clustering (Partitioning)]]
    - [[#K-Means Algorithm Step by Step]]
    - [[#K-Means Quality Assessment - Total Variation Within Clusters]]
    - [[#K-Means Multiple Iterations]]
    - [[#Choosing the Best K - The Elbow Method]]
    - [[#Euclidean Distance in Multiple Dimensions]]
- [[#Part 4 - Hierarchical Clustering]]
    - [[#Agglomerative vs Divisive]]
    - [[#Agglomerative Clustering Step by Step]]
    - [[#Linkage Methods]]
    - [[#Dendrograms]]
    - [[#Reading a Dendrogram]]
    - [[#Heatmap Dendrograms]]
    - [[#Determining the Best Number of Clusters from a Dendrogram]]
    - [[#Hierarchical vs Partitioning Comparison]]
- [[#Part 5 - Tutorial - K-Means on Wholesale Customer Data]]
    - [[#Wholesale Dataset]]
    - [[#Exploratory Data Analysis with ydata-profiling]]
    - [[#Data Preparation and Scaling]]
    - [[#Fitting K-Means]]
    - [[#Evaluating with Inertia]]
    - [[#Finding Optimal K with the Elbow Method]]
    - [[#Building the Final K-Means Model]]
    - [[#Labelling Data with Cluster Assignments]]
- [[#Part 6 - Tutorial - Agglomerative Clustering on Customer Shopping Data]]
    - [[#Customer Shopping Dataset]]
    - [[#Creating a Dendrogram with SciPy]]
    - [[#Building the Agglomerative Clustering Model]]
    - [[#Labelling and Visualising Customer Segments]]

---

# Part 1 - Supervised vs Unsupervised Learning

---

**Supervised Learning:** A supervisor (the class/target variable) is responsible for guiding the learning process. A model's development is led by the class variable in a **labelled** dataset. The supervisor governs the estimation of the algorithm's parameters and guides the evaluation of performance metrics. The class label could have nominal (categorical) values or numeric values.

**Unsupervised Learning:** No supervisor is responsible for guiding the learning process. A model's development is **not led by any class variable**, thus the dataset is **unlabelled**. The algorithm self-learns from the data to estimate its parameters and its evaluation of performance. If there is a class variable in the data, it is ignored in the process.

|Aspect|Supervised|Unsupervised|
|---|---|---|
|**Data**|Labelled (has target variable)|Unlabelled (no target variable)|
|**Goal**|Predict a known output|Discover hidden structure/patterns|
|**Guidance**|Target variable guides learning|Algorithm self-learns from data|
|**Evaluation**|Compare predictions to known labels|Internal metrics (e.g., silhouette score, inertia)|
|**Examples**|Classification, Regression|Clustering, Dimensionality Reduction|

---

# Part 2 - Clustering Fundamentals

---

## What is Clustering

The clustering machine-learning algorithm is an algorithm that **organises similar instances (subjects) into groups**.

Clustering is done by **scanning the unlabelled data points** in a dataset by setting measurements for specific data point features, resulting in a machine learning model.

Once the data points have been grouped together, each group is assigned a **cluster ID number** to help identify the group characteristics.

---

## Clustering Types

```mermaid
flowchart TD
    A["Clustering Types"] --> B["Partitioning Methods<br/>e.g., K-Means"]
    A --> C["Hierarchical Methods<br/>e.g., Agglomerative Dendrograms"]
    A --> D["Density-Based Methods<br/>e.g., DBSCAN"]
    A --> E["Other Methods"]
    E --> F["Hybrid Methods"]
    E --> G["Fuzzy Methods"]
    E --> H["Model-Based Methods"]
```

---

## What Does Good Clustering Look Like

A good clustering method will produce clusters with:

- **High Intra-class similarity** (Intra means inside relationship) --- the points **within** a cluster should be closer to each other, indicating high similarity among the points. Intra-cluster distances are **minimised**.
    
- **Low Inter-class similarity** (Inter means outside relationship) --- each cluster of data points should be **farther away** from other clusters, indicating low similarity among clusters. Inter-cluster distances are **maximised**.
    

---

## The Silhouette Score

The silhouette value measures how similar an object is to its own cluster (**cohesion**) compared to other clusters (**separation**).

To calculate the silhouette value for a data point:

- **a** = Calculate the **mean distance** between the data point and all other data points **in the same cluster**
- **b** = Calculate the **mean distance** between the data point and all other data points **of the next nearest cluster**

The Silhouette score $S$ for each sample:

$$S = \frac{b - a}{\max(a, b)}$$

|Silhouette Range|Interpretation|
|---|---|
|**Close to +1**|Object is well-matched to its own cluster and poorly matched to neighbours|
|**Near 0**|Overlapping clusters; sample is close to the decision boundary|
|**Negative [-1, 0]**|Samples might have been assigned to the wrong cluster|

---

## Desirable Properties of a Clustering Algorithm

- Scalability (in terms of both time and space)
- Ability to deal with different data types
- Minimal requirements for domain knowledge to determine input parameters
- Able to deal with noise and outliers
- Insensitive to order of input records
- Incorporation of user-specified constraints

---

# Part 3 - K-Means Clustering (Partitioning)

---

## K-Means Algorithm Step by Step

**Step 1:** Select the number of clusters (**K**) you want the algorithm to discover in the data.

**Step 2:** Randomly select K data points to identify the initial K cluster centres (centroids).

**Step 3:** Measure the distance between each data point and every centroid. Assign each point to the **nearest** centroid.

**Step 4:** Calculate the **mean** of each cluster (new cluster centres/centroids).

**Step 5:** Measure the distance between the new cluster means and each point again. Reassign points to the nearest centroid.

**Step 6:** Repeat Steps 4-5 until the clusters **no longer change** (convergence).

```mermaid
flowchart TD
    A["Select K clusters"] --> B["Randomly select K<br/>initial centroids"]
    B --> C["Assign each point<br/>to nearest centroid"]
    C --> D["Calculate mean<br/>of each cluster<br/>(new centroids)"]
    D --> E["Reassign points<br/>to nearest centroid"]
    E --> F{"Clusters<br/>changed?"}
    F -->|"Yes"| D
    F -->|"No"| G["Clustering Complete"]
```

---

## K-Means Quality Assessment - Total Variation Within Clusters

The quality of K-Means clustering is assessed by **summing the total variation within the clusters**. The closer the points are to their centres (means), the smaller the variations and the more similar the points are to each other.

**Inertia** is the metric that measures this: it is calculated by measuring the distance between each data point and its centroid, squaring this distance, and summing these squares across one cluster. A good model has **low inertia AND a low number of clusters (K)**.

---

## K-Means Multiple Iterations

K-Means cannot "see" the best clustering like a human. It keeps track of the clusters and their total variance across **multiple cycles (retries)** with different initialisation data points.

K-Means won't know which clustering iteration is best until it finishes all iterations it was initialised to do. Then it recommends the attempt with the **lowest total variation** as the best clustering overall.

---

## Choosing the Best K - The Elbow Method

When data is in 1, 2, or 3 dimensions, you can visualise it and decide K by eye. In higher dimensions, this is impossible.

The approach: try different values of K (e.g., K = 1 through 12). Each time a new cluster is added, the total variation within each cluster gets smaller, until there is only one point per cluster (variation = zero).

By plotting the total variation against K, you notice a **large (quick) drop** at a certain K value, after which the variation does not drop as quickly. This point is called the **Elbow**. The K at the elbow is the optimal number of clusters.

---

## Euclidean Distance in Multiple Dimensions

K-Means uses distance to assign points to clusters. The most common distance measure is **Euclidean Distance**.

**2 Dimensions** (Height and Weight):

$$d = \sqrt{(X_H - H_1)^2 + (X_W - W_1)^2}$$

**3 Dimensions** (Height, Weight, and Age):

$$d = \sqrt{(X_H - H_1)^2 + (X_W - W_1)^2 + (X_A - A_1)^2}$$

**N Dimensions** (generalised):

$$d(\mathbf{a}, \mathbf{b}) = \sqrt{\sum_{i=1}^{n}(b_i - a_i)^2}$$

Where $H_1, W_1, A_1$ are the centroid values and $X_H, X_W, X_A$ are the observation values for each variable.

---

# Part 4 - Hierarchical Clustering

---

## Agglomerative vs Divisive

|Approach|Direction|Process|
|---|---|---|
|**Bottom-Up (Agglomerative)**|Each item starts as its own cluster|Find the best pair to merge into a new cluster. Repeat until all clusters are fused together. **Most commonly used.**|
|**Top-Down (Divisive)**|All data starts in a single cluster|Consider every possible way to divide the cluster into two. Choose the best division and recursively operate on both sides. **Rarely used** due to complexity.|

```mermaid
flowchart LR
    subgraph Agg ["Agglomerative (Bottom-Up)"]
        direction LR
        A1["Each point<br/>= 1 cluster"] --> A2["Merge closest<br/>pairs"] --> A3["Larger<br/>clusters"] --> A4["Single<br/>cluster"]
    end
    subgraph Div ["Divisive (Top-Down)"]
        direction LR
        D1["All points<br/>= 1 cluster"] --> D2["Split into<br/>two groups"] --> D3["Continue<br/>splitting"] --> D4["Individual<br/>points"]
    end
```

---

## Agglomerative Clustering Step by Step

**Step 1:** Treat each data point as a single cluster at the beginning.

**Step 2:** Merge (agglomerate) the two most similar items into a new cluster.

**Step 3:** The pairing process continues --- at each step, the two most similar clusters are merged.

**Step 4:** Repeat until all items merge into a single cluster.

The number of possible dendrograms grows explosively: 2 leaves = 1, 3 leaves = 3, 5 leaves = 105, 10 leaves = 34,459,425 possible merge orderings.

---

## Linkage Methods

Merging pairs involves calculating a **dissimilarity (distance)** between each merged pair and the other samples. Popular linkage options:

|Linkage Method|How Distance is Measured|Notes|
|---|---|---|
|**Centroid**|Distance between the **central points** of two clusters|Simple but can cause inversions|
|**Single**|Distance of the **two closest objects** (nearest neighbours) in different clusters|Can cause **premature merging** of groups with close pairs|
|**Complete**|Distance of the **two farthest objects** (furthest neighbours) in different clusters|**Outliers** can cause suboptimal merging|
|**Group Average**|**Average distance** between all pairs of objects in the two clusters|Balanced approach|
|**Ward's**|Minimises the **within-cluster variance** when merging; uses squared Euclidean distance to cluster means|Produces compact, well-separated clusters; **most commonly used**|

---

## Dendrograms

Clusters are visually represented in a hierarchical tree called a **dendrogram**. A dendrogram can be a column graph or a row graph. The basic components:

- **Clade** --- a branch in the dendrogram (labelled with Greek letters, e.g., alpha, beta, delta)
- **Leaves** --- the individual data points at the bottom of each clade. A clade can have one leaf (simplicifolius), two (bifolius), three (trifolious), or more

---

## Reading a Dendrogram

The clades are arranged according to how similar (or dissimilar) they are:

- Clades at the **same height** are **similar** to each other
- Clades at **different heights** are **dissimilar** --- the greater the difference in height, the more dissimilarity

For example, in a dendrogram with leaves A-F: leaves A, B, and C (joined at a low height) are more similar to each other than they are to D, E, or F. Leaves D and E are more similar to each other than to A, B, C, or F. Leaf F (joined only at the top) is substantially different from all others.

---

## Heatmap Dendrograms

A heatmap dendrogram combines a colour-coded data matrix with a dendrogram. Each row represents an observation, each column a variable, and the colour intensity represents the normalised value. The dendrogram alongside reorders the rows (or columns) so that similar observations are adjacent.

The minimarket example demonstrates this: customer spending across departments (Confectionary, Ambient, Wines & Spirits) is colour-coded. The dendrogram groups customers with similar spending patterns together. The Euclidean distance between spending vectors determines similarity:

$$d_1(Patel, Wang) = \sqrt{(0.8-0.9)^2 + (0.05-0.07)^2 + (-0.3-(-0.6))^2} = 0.32$$

$$d_2(Portman, Nour) = \sqrt{(-0.4-0.04)^2 + (-1.0-(-0.7))^2 + (1.0-0.1)^2} = 1.05$$

Since $d_1 < d_2$, Patel and Wang are more similar (merged first, shortest clade) than Portman and Nour (merged second, longer clade).

---

## Determining the Best Number of Clusters from a Dendrogram

Draw a horizontal line through the **longest vertical distance** (clade) without crossing any horizontal line. The number of vertical lines that the horizontal line crosses is the optimal number of clusters.

The longer the clade (distance), the more dissimilar (far away or different) the clusters from each other. The largest gap between successive merge distances indicates the best cut point.

---

## Hierarchical vs Partitioning Comparison

|Aspect|Partitioning (K-Means)|Hierarchical (Agglomerative)|
|---|---|---|
|**Usage**|More common|Less common|
|**Speed**|Typically faster|Typically slower|
|**Requirements**|Requires number of clusters K and initial centres|Requires only a similarity measure|
|**Output**|Flat cluster assignments|Tree structure (dendrogram) showing merge hierarchy|
|**Flexibility**|Must re-run for different K|Can cut dendrogram at any level for different numbers of clusters|

---

# Part 5 - Tutorial - K-Means on Wholesale Customer Data

---

## Wholesale Dataset

The aim is to **segment clients of a wholesale distributor based on their annual spending** on diverse product categories. The dataset is from the UCI Machine Learning repository.

440 records, 8 columns: Channel, Region, Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicassen.

---

## Exploratory Data Analysis with ydata-profiling

```python
!pip install ydata-profiling

import pandas as pd
from ydata_profiling import ProfileReport

data = pd.read_csv('/content/Wholesale customers data.csv')

# Create and save a profile report
profile = ProfileReport(data, title="Profiling Report")
profile.to_file("Wholesale_Profile.html")
```

The profile report reveals a lot of variation in magnitude across variables --- Channel and Region have low magnitude, while Fresh, Milk, Grocery, etc. have much higher magnitude.

---

## Data Preparation and Scaling

Remove variables not relevant to clustering, then scale:

```python
list(data.columns)

# Exclude Region and Channel
df = data.drop(['Region', 'Channel'], axis=1)
df.head()
```

Since K-Means is a **distance-based algorithm**, scaling input features before clustering is essential --- magnitude differences will dominate distance calculations otherwise.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df_scaled = scaler.fit_transform(df)

# Convert back to DataFrame
df_scaled = pd.DataFrame(df_scaled, columns=df.columns)
df_scaled.head()
```

---

## Fitting K-Means

```python
from sklearn.cluster import KMeans

# Define kmeans with k=2, random initialisation
kmeans = KMeans(n_clusters=2, init='random')
kmeans.fit(df_scaled)
```

> [!note] The initialisation is random here. However, `k-means++` initialisation is known to produce better results and is the default in scikit-learn.

---

## Evaluating with Inertia

```python
kmeans.inertia_
# Output: ~2000
```

**Inertia** is the sum of squared distances of each point to its assigned centroid. Lower inertia = tighter clusters. But inertia alone is not enough --- we need to find the right K.

---

## Finding Optimal K with the Elbow Method

**Manual approach:**

```python
import matplotlib.pyplot as plt
import numpy as np

Total_variations = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, init='random').fit(df_scaled)
    Total_variations.append(kmeans.inertia_)

plt.plot(range(1, 11), Total_variations)
plt.title('Elbow method')
plt.xlabel('No of clusters K')
plt.ylabel('Total Variations')
plt.show()
```

**Using Yellowbrick:**

```python
!pip install yellowbrick

from yellowbrick.cluster import KElbowVisualizer

elbow_visualizer = KElbowVisualizer(kmeans, k=(1,11))
elbow_visualizer.fit(df_scaled)
elbow_visualizer.show()
```

The elbow plot shows K=5 is optimal for this dataset.

---

## Building the Final K-Means Model

```python
kmeans5 = KMeans(n_clusters=5, init='random')
kmeans5.fit(df_scaled)
```

---

## Labelling Data with Cluster Assignments

```python
# Predict cluster labels
y_kmeans5 = kmeans5.fit_predict(df_scaled)

# Add labels to original data
data['Cluster'] = y_kmeans5
data.head()

# Shuffle to see mixed labels
shuffled_data = data.sample(frac=1)
shuffled_data.head(10)

# Count instances per cluster
data['Cluster'].value_counts()
```

---

# Part 6 - Tutorial - Agglomerative Clustering on Customer Shopping Data

---

## Customer Shopping Dataset

Segment customers based on their shopping trends. 200 records, 5 columns: CustomerID, Genre, Age, Annual Income (k$), Spending Score (1-100).

We retain only **Annual Income** and **Spending Score** for 2D visualisation.

```python
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

customer_data = pd.read_csv('/content/Customer shopping data.csv')
customer_data.shape  # (200, 5)
customer_data.head()

# Keep only Annual Income and Spending Score
data = customer_data.drop(['CustomerID', 'Genre', 'Age'], axis=1)
data.head()
```

---

## Creating a Dendrogram with SciPy

We use **Ward's linkage** which minimises the increase in within-cluster variance when merging clusters, aiming for compact and well-separated clusters.

```python
import scipy.cluster.hierarchy as shc

plt.figure(figsize=(10, 10))
plt.title("Customer Dendograms")
dendrogram = shc.dendrogram(shc.linkage(data, method='ward'))
```

To determine the number of clusters: draw a horizontal line through the **longest vertical distance** without crossing a horizontal line. This yields **5 clusters**.

---

## Building the Agglomerative Clustering Model

```python
from sklearn.cluster import AgglomerativeClustering

cluster = AgglomerativeClustering(n_clusters=5, linkage='ward')
agglomerative_model = cluster.fit(data)
```

---

## Labelling and Visualising Customer Segments

```python
# Label each instance with its cluster
customers_labels = agglomerative_model.fit_predict(data)

# Add cluster column to data
data['Cluster'] = customers_labels
shuffled_data = data.sample(frac=1)
shuffled_data.head(10)

data['Cluster'].value_counts()
```

**Visualise the segments:**

```python
plt.figure(figsize=(10, 10))
plt.scatter(data['Annual Income (k$)'], data['Spending Score (1-100)'],
            c=cluster.labels_, cmap='coolwarm')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer segments')
plt.show()
```

The resulting scatter plot reveals five distinct customer segments:

- **Bottom right:** High salary, low spending --- careful spenders
- **Top right:** High salary, high spending --- the customers companies target
- **Centre:** Average income, average spending --- largest group; companies can also target these due to sheer volume
- **Top left:** Low income, high spending
- **Bottom left:** Low income, low spending

---

> [!summary] Week 10 Key Concepts
> 
> - **Unsupervised learning** has no target variable --- the algorithm discovers structure in unlabelled data
> - **Clustering** organises similar instances into groups, each assigned a cluster ID
> - **K-Means** is a partitioning method: select K, randomly initialise centroids, assign points to nearest centroid, recalculate means, repeat until convergence. Quality measured by **inertia** (total within-cluster variation)
> - **The Elbow Method** plots inertia vs K to find the optimal number of clusters at the "elbow" point
> - **Silhouette Score** ranges from -1 to +1: measures how well each point fits its cluster vs the nearest neighbouring cluster
> - **Euclidean Distance** is the standard distance measure, generalised to N dimensions
> - **Hierarchical Clustering** builds a tree (dendrogram) of merge operations. **Agglomerative** (bottom-up) is most common; **Divisive** (top-down) is rarely used
> - **Linkage methods** determine how inter-cluster distance is calculated: Ward's (minimise variance), Single (nearest neighbour), Complete (farthest neighbour), Average, Centroid
> - **Dendrograms** are read by height: clades at the same height are similar; the largest vertical gap indicates where to cut for optimal clusters
> - Always **scale features** before distance-based clustering (StandardScaler) because magnitude differences dominate distance calculations
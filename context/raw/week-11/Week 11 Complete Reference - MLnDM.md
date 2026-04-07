## Association Rule Mining & Market Basket Analysis

---

## What is Association Mining?

Association Mining is about finding **frequent patterns or causal structures** among sets of items in transactional databases, relational databases, or other repositories.

A **Frequent Pattern** is a set of items or sequences that frequently occur together in a database. A Frequent Pattern indicates features (dimensions) that occur together.

The goal is to find regularities in data -- which products were regularly (often) purchased together, and what are the subsequent purchases of a product.

A group of items that appear together is called a **Frequent Itemset**, for example `{Bread, Milk}`.

---

## Market Basket Analysis (MBA)

Market Basket Analysis is the **earliest form of frequent itemset mining**. MBA examines sets of products purchased by thousands of customers.

All combinations between `{ }` are called a **set** or **itemset**. In set theory, two sets are considered identical if and only if they have the same members, regardless of order:

- `{Bread, Milk}` $\equiv$ `{Milk, Bread}`
- `{Bread, Milk, Cereal}` $\equiv$ `{Milk, Bread, Cereal}`
- `{Bread, Milk, Sugar, Eggs}` $\equiv$ `{Eggs, Milk, Bread, Sugar}`

---

## Applications of Association Rule Mining Across Industries

**Retail Industry** -- Market Basket Analysis identifies products frequently purchased together (e.g., "Bread -> Butter"). This helps in optimising store layouts (placing related items closer), planning promotions and cross-selling campaigns, and designing combo offers to increase sales.

**Healthcare** -- Discovers relationships between symptoms and diseases (e.g., "High Fever & Rash -> Measles"). Assists in identifying comorbidities, developing personalised treatment plans, and enhancing disease prevention strategies.

**E-commerce** -- Suggests additional items based on purchase history (e.g., "Laptop -> Mouse & Keyboard"). Improves customer experience with personalised recommendations and average order value through upselling and cross-selling.

**Banking** -- Detects unusual transaction patterns (e.g., "High Transaction Amounts & Foreign Locations -> Fraud"). Strengthens fraud prevention mechanisms and reduces risks.

**Telecommunications** -- Identifies patterns leading to customer churn (e.g., "High Data Usage & Frequent Complaints -> Plan Change or Churn"). Enables designing targeted retention strategies and offering customised service plans.

**Education** -- Identifies complementary subjects frequently enrolled together (e.g., "Data Science -> Machine Learning"). Supports designing bundled programs and targeting resources to student needs.

**Logistics** -- Finds relationships between product demand and other factors (e.g., "Rainy Season -> High Umbrella Sales"). Benefits include inventory optimisation and streamlining supply chain management.

**Grocery Stores** -- Reveals customer purchasing behaviour and trends (e.g., "Weekend -> Snacks & Beverages"). Allows for tailoring promotions for peak times and enhancing customer satisfaction with targeted offers.

**Food Delivery Services** -- Identifies popular meal combinations (e.g., "Pizza -> Soft Drink & Dessert"). Boosts customer satisfaction through combo deals and revenue through strategic bundling.

---

## MBA in Merchandising -- Cross-Merchandise Planning

Stores can use MBA information to place products in the same area. This is called **cross-merchandise planning** -- placing items typically used or consumed together in the same area to promote a joint purchase. This strategy is used across all industries and can help drive **impulse buys**.

---

## MBA in Marketing and Replenishment

Information from MBA is used by direct marketers to determine which new products to promote to their customers.

Information from MBA can be used to enhance **inventory policies** by improving product reordering for complementary products on demand. You do not want a special offer that cannot be formed because of an item's unavailability.

In online purchases, MBA improves **product catalogues** and **product bundling**.

---

## MBA Approach

The **goal** is to identify items that are bought together by sufficiently many customers.

The **approach** is to analyse Point-of-Sale (PoS) data collected by scanning the products at the checkouts, to find dependencies among picked items.

---

## Association Rules -- Structure and Interpretation

The results from MBA analysis of transactions are portrayed as **percentages**. For example, 75% of people who buy Bread also buy Milk.

The extracted rules are written in the following form:

$$\{Bread\} \implies \{Milk\}$$

| Component | Name | Also Called |
|---|---|---|
| Left-Hand Side (LHS) | **Antecedent** | The "if" part |
| Right-Hand Side (RHS) | **Consequent** | The "then" part |

Rules can have multiple items on either side:
- `{Bread}` $\implies$ `{Milk}` -- If Bread is purchased, the chance of Milk being purchased under the same transaction ID is found.
- `{Bread, Eggs}` $\implies$ `{Milk}` -- If Bread and Eggs are purchased, the chance of Milk being purchased under the same transaction ID is found.

> **Important:** $X \cap Y = \emptyset$ -- The antecedent and consequent must not share any items.

---

## Key Metrics (Association Measures)

These three metrics answer the following business questions when considering linking items together in a promotion or same location:

1. **Which evidence supports our rule?** -> Support
2. **How confident are you that the sale of X will drive the sale of Y?** -> Confidence
3. **Is joining X and Y together in a rule better than selling them individually?** -> Lift

---

### Support

**Definition:** Support is the **percentage of baskets** where the rule (both LHS and RHS) were present.

$$Support(X, Y) = \frac{\text{Transactions containing } (X, Y)}{\text{Number of Transactions in } D}$$

**Business meaning:** The proportion (percentage) of transactions that show both items sold together. This evidence supports our rule (assumption) that implies if X is sold, Y will also be sold.

**Range:** $[0, 1]$

If item A appears in 30 out of 100 transactions, the support is 0.3 or 30%. Support is used as a measure of significance (importance) of an itemset. Since it uses the count of transactions, it is often called a **frequency constraint**. An itemset with support greater than a set minimum support threshold is called a **frequent or large itemset**.

**Worked Example** (using the 4-basket dataset from slides):

| Basket | Eggs | Bread | Milk | Butter | Cereal | Sugar |
|---|---|---|---|---|---|---|
| Basket 01 | | $\checkmark$ | $\checkmark$ | | $\checkmark$ | |
| Basket 02 | $\checkmark$ | $\checkmark$ | $\checkmark$ | | | $\checkmark$ |
| Basket 03 | | $\checkmark$ | $\checkmark$ | $\checkmark$ | | |
| Basket 04 | $\checkmark$ | | | | | $\checkmark$ |

$$Support(Bread, Milk) = \frac{Frequency\ of\ \{Bread, Milk\}}{Number\ of\ Transactions} = \frac{3}{4} = 0.75$$

---

### Confidence

**Definition:** Confidence is the **percentage of baskets** where the antecedent (LHS) also contained the consequent (RHS).

$$Confidence = \frac{Frequency(X, Y)}{Frequency(X)}$$

**Business meaning:** How confident are you that the sale of X is a driver to the sale of Y?

**Range:** $[0, 1]$

If 20 out of the 30 transactions containing item A also contain item B, the confidence is 0.67 or 67%. Support is first used to find frequent (significant) itemsets exploiting its downward closure property to prune the search space. Then, confidence is used in a second step to produce rules from the frequent itemsets that exceed a minimum confidence threshold.

**Worked Example:**

$$Confidence(Bread \implies Milk) = \frac{Frequency\ of\ \{Bread, Milk\}}{Frequency\ of\ \{Bread\}} = \frac{3}{3} = 1$$

Every single time Bread was bought, Milk was also bought.

---

### Lift

**Definition:** Lift measures how frequently the rule is found compared to LHS item and the RHS item being found independently.

$$Lift = \frac{Support(X, Y)}{Support(X) \times Support(Y)} = \frac{Confidence(X, Y)}{Support(Y)}$$

**Business meaning:** Will Milk and Bread sell together (say linked in a promotion or in same location) better than their sale individually (say unlinked or in separate locations), meaning assuming no relationship (association) between them? Will we see a lift in sales if we link them?

**Range:** $[0, \infty]$ where 1 means independence.

**Interpreting Lift:**

| Lift Value | Meaning |
|---|---|
| $= 1$ | Bundling X and Y does not add value compared to selling them individually. No association. |
| $> 1$ | Linking the antecedent and consequent is more significant than having them independently. The larger the lift ratio, the more significant the association. |
| $< 1$ | Negative association. Item B is unlikely to be bought together with item A. |

**Worked Example:**

$$Lift = \frac{\frac{3}{4}}{\frac{3}{4} \times \frac{3}{4}} = \frac{4}{3} = 1.33$$

A lift of 1.33 means that Bread and Milk sell better together than independently -- linking them is a smart business move.

---

## Supporting Metrics

### Leverage

**Definition:** Leverage measures the difference between the observed frequency of the itemset and the expected frequency if the items were independent. One first can use an algorithm to find all itemsets with min. support of 0.01% and then filter the found itemsets using the leverage constraint.

$$Leverage(X, Y) = Support(X, Y) - Support(X) \times Support(Y)$$

**Interpretation:** Higher leverage indicates a stronger association, useful for guiding marketing strategies. The rationale in a sales setting is to find out how many more units (items A and B together) are sold than expected from the independent sells (A alone) and (B alone).

**Range:** $[-1, 1]$ where 0 indicates independence.

---

### Conviction

**Definition:** Conviction measures the ratio of the expected frequency of the antecedent occurring without the consequent to the observed frequency of the antecedent occurring with the consequent.

$$Conviction(X \implies Y) = \frac{1 - Support(Y)}{1 - Confidence(X \implies Y)}$$

**Interpretation:** Higher conviction values indicate stronger rules, useful for confident decision-making in promotions. Conviction compares the probability that A appears without B if they were dependent on the actual frequency of the appearance of A without B. In that respect, it is similar to lift. However, in contrast to lift, it is a **directed measure** since it also uses the information of the absence of the consequent. Conviction is monotone in confidence and lift.

**Range:** $[0, \infty]$ where 1 indicates independence; rules that always hold have $\infty$.

---

### Jaccard

**Definition:** Jaccard similarity measures the overlap between the antecedent and consequent.

$$Jaccard(X, Y) = \frac{Support(X, Y)}{Support(X) + Support(Y) - Support(X, Y)}$$

**Interpretation:** Higher Jaccard similarity suggests a stronger overlap, useful for decisions on product placement and cross-promotion.

**Range:** $[0, 1]$

---

### Certainty Factor

**Definition:** Certainty factor quantifies how much more likely the consequent is given the antecedent compared to its baseline likelihood.

$$CF(X \implies Y) = \frac{Confidence(X \implies Y) - Support(Y)}{1 - Support(Y)}$$

**Interpretation:** High certainty factors suggest a robust relationship, helpful in deciding on confident marketing actions. An increasing CF means it is less probable that item B is NOT in a transaction that contains A. Negative CFs have a similar interpretation.

**Range:** $[-1, 1]$ where 0 indicates independence.

---

### Kulczynski

**Definition:** Kulczynski measures the average of the two confidence values (antecedent to consequent and consequent to antecedent).

$$Kulc(X, Y) = \frac{1}{2}\left(\frac{Support(X,Y)}{Support(X)} + \frac{Support(X,Y)}{Support(Y)}\right)$$

**Interpretation:** It quantifies the strength of the association between two itemsets, A and B. A Kulczynski value closer to 0 or 1 indicates a stronger relationship (positive or negative association), while a value closer to 0.5 suggests a weaker or uninteresting relationship. It helps identify "interesting" rules by considering both directions of the association (A->B and B->A).

**Range:** $[0, 1]$ where 0.5 means neutral and typically uninteresting.

---

## Algorithms Used in Association Rule Mining

- **Apriori Algorithm** -- The focus of this week
- **FP-Growth Algorithm** (Frequent Pattern Growth)
- **ECLAT Algorithm** (Equivalence Class Transformation)
- **AIS Algorithm** (Agrawal, Imielinski, and Swami)

---

## The Apriori Algorithm -- Detailed Walkthrough

The Apriori algorithm is a foundational data mining technique used to identify frequent itemsets and generate association rules. It operates on the principle that **all non-empty subsets of a frequent itemset must also be frequent**.

Apriori is a **two-step** approach:

### Step One: Frequent Itemset Generation

Generate all itemsets whose $Support \geq minimum\ Support$.

### Step Two: Rule Extraction

Generate high confidence rules from each frequent itemset, where each rule is a binary partitioning of a frequent itemset.

---

### Key Properties (Pruning Principles)

> **Downward Closure Property (Monotonicity):** If an itemset is frequent (has enough support), then **all of its subsets must also be frequent**.

> **Anti-Monotonicity:** If an itemset **does not** satisfy minimum support, **none of its supersets will either**. Meaning, if an itemset does not satisfy minimum support, it will be **discarded (pruned)**.

---

### Itemset Generation -- Complexity

Given $d$ number of items, the total number of possible combinations or itemsets (Groups) that can be generated is:

$$2^d - 1$$

The total number of possible rules that can be extracted among the generated itemsets is:

$$3^d - 2^{(d+1)} + 1$$

---

### Terminology

**Candidate Itemsets ($C_i$):** This item set contains all sets whose Support *might* be large. "Large" means meeting at least the minimum support.

**Large Itemsets ($L_k$):** This item set contains all sets whose Support *is actually* large (meets minimum support).

**Brute-force:** Trying all possible combinations.

**Prune:** Discard any unsatisfactory itemset (below minimum support or confidence).

---

### Full Worked Example (Apriori Algorithm)

The Marketing Team gave you the following transactions and requested that you extract Association Rules with:
- **Minimum Support for itemsets:** $\geq 60\%$
- **Minimum Confidence for rules:** $\geq 75\%$

**Transaction Data:**

| Basket | Items in Basket |
|---|---|
| Basket 01 | {Eggs, Bread, Milk, Cereal} |
| Basket 02 | {Eggs, Bread, Milk, Butter, Cereal} |
| Basket 03 | {Eggs, Bread, Milk, Tea} |
| Basket 04 | {Eggs, Milk, Sugar} |
| Basket 05 | {Eggs, Bread, Butter, Cereal, Sugar} |

**Binary Representation:**

| Basket | Eggs | Bread | Milk | Butter | Cereal | Sugar | Tea |
|---|---|---|---|---|---|---|---|
| Basket 01 | $\checkmark$ | $\checkmark$ | $\checkmark$ | | $\checkmark$ | | |
| Basket 02 | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ | | |
| Basket 03 | $\checkmark$ | $\checkmark$ | $\checkmark$ | | | | $\checkmark$ |
| Basket 04 | $\checkmark$ | | $\checkmark$ | | | $\checkmark$ | |
| Basket 05 | $\checkmark$ | $\checkmark$ | | $\checkmark$ | $\checkmark$ | $\checkmark$ | |

---

#### Step 1 -- Iteration 1: Single Items ($C_1$ to $L_1$)

**Candidate Itemsets $C_1$:**

| Item | Count | Support |
|---|---|---|
| {Eggs} | 5 | $5/5 = 1.0$ |
| {Bread} | 4 | $4/5 = 0.8$ |
| {Milk} | 4 | $4/5 = 0.8$ |
| {Butter} | 2 | $2/5 = 0.4$ |
| {Cereal} | 3 | $3/5 = 0.6$ |
| {Sugar} | 2 | $2/5 = 0.4$ |
| {Tea} | 1 | $1/5 = 0.2$ |

**Prune** (remove items with Support < 0.6):

**Large Itemsets $L_1$:**

| Item | Count | Support |
|---|---|---|
| {Eggs} | 5 | 1.0 |
| {Bread} | 4 | 0.8 |
| {Milk} | 4 | 0.8 |
| {Cereal} | 3 | 0.6 |

Butter (0.4), Sugar (0.4), and Tea (0.2) are pruned.

```mermaid
flowchart LR
    C1["C1: 7 candidates"] -->|Prune < 0.6| L1["L1: 4 items\nEggs, Bread, Milk, Cereal"]
```

---

#### Step 1 -- Iteration 2: Pairs ($L_1$ to $C_2$ to $L_2$)

Brute-force all pairs from $L_1$:

**Candidate Itemsets $C_2$:**

| Item | Count | Support |
|---|---|---|
| {Eggs, Bread} | 4 | 0.8 |
| {Eggs, Milk} | 4 | 0.8 |
| {Eggs, Cereal} | 3 | 0.6 |
| {Bread, Milk} | 3 | 0.6 |
| {Bread, Cereal} | 3 | 0.6 |
| {Milk, Cereal} | 2 | 0.4 |

**Prune** (remove items with Support < 0.6):

**Large Itemsets $L_2$:**

| Item | Count | Support |
|---|---|---|
| {Eggs, Bread} | 4 | 0.8 |
| {Eggs, Milk} | 4 | 0.8 |
| {Eggs, Cereal} | 3 | 0.6 |
| {Bread, Milk} | 3 | 0.6 |
| {Bread, Cereal} | 3 | 0.6 |

{Milk, Cereal} (0.4) is pruned.

```mermaid
flowchart LR
    L1["L1: 4 items"] -->|Brute-force pairs| C2["C2: 6 candidates"]
    C2 -->|Prune < 0.6| L2["L2: 5 pairs"]
```

---

#### Step 1 -- Iteration 3: Triples ($L_2$ to $C_3$ to $L_3$)

Brute-force all triples from $L_2$:

**Candidate Itemsets $C_3$:**

| Item | Count | Support |
|---|---|---|
| {Eggs, Bread, Milk} | 3 | 0.6 |
| {Eggs, Bread, Cereal} | 3 | 0.6 |
| {Eggs, Milk, Cereal} | 2 | 0.4 |
| {Bread, Milk, Cereal} | 2 | 0.4 |

> Note: {Eggs, Milk, Bread, Cereal} is **Not Generated** at this stage -- it would belong to $C_4$.

**Large Itemsets $L_3$:**

| Item | Count | Support |
|---|---|---|
| {Eggs, Bread, Milk} | 3 | 0.6 |
| {Eggs, Bread, Cereal} | 3 | 0.6 |

```mermaid
flowchart LR
    L2["L2: 5 pairs"] -->|Brute-force triples| C3["C3: 4 candidates"]
    C3 -->|Prune < 0.6| L3["L3: 2 triples"]
```

---

#### Step 1 -- Iteration 4: Quadruples ($L_3$ to $C_4$ to $L_4$)

**Candidate Itemsets $C_4$:**

| Item | Count | Support |
|---|---|---|
| {Eggs, Bread, Milk, Cereal} | 2 | 0.4 |

**Prune:** 0.4 < 0.6, so $L_4 = \emptyset$ (empty). **Algorithm stops.**

```mermaid
flowchart LR
    L3["L3: 2 triples"] -->|Brute-force| C4["C4: 1 candidate"]
    C4 -->|Prune < 0.6| L4["L4: Empty ∅"]
```

---

#### Complete Frequent Itemset Generation Flow

```mermaid
flowchart TD
    A["All 7 single items (C1)"] -->|Prune| B["L1: Eggs, Bread, Milk, Cereal"]
    B -->|Combine pairs| C["C2: 6 pairs"]
    C -->|Prune| D["L2: 5 pairs"]
    D -->|Combine triples| E["C3: 4 triples"]
    E -->|Prune| F["L3: 2 triples\n{Eggs,Bread,Milk}\n{Eggs,Bread,Cereal}"]
    F -->|Combine quads| G["C4: 1 quad"]
    G -->|Prune| H["L4: Empty - STOP"]
```

---

#### Step 2 -- Rule Extraction from $L_2$ (Confidence $\geq$ 75%)

From each large itemset in $L_2$, generate all possible rules and calculate confidence:

| Association Rule | Freq(Rule) | Support | Freq(LHS) | Confidence | Passes? |
|---|---|---|---|---|---|
| {Eggs} $\implies$ {Bread} | 4 | 0.8 | 5 | $4/5 = 0.8$ | $\checkmark$ |
| {Bread} $\implies$ {Eggs} | 4 | 0.8 | 4 | $4/4 = 1.0$ | $\checkmark$ |
| {Eggs} $\implies$ {Milk} | 4 | 0.8 | 5 | $4/5 = 0.8$ | $\checkmark$ |
| {Milk} $\implies$ {Eggs} | 4 | 0.8 | 4 | $4/4 = 1.0$ | $\checkmark$ |
| {Eggs} $\implies$ {Cereal} | 3 | 0.6 | 5 | $3/5 = 0.6$ | Pruned |
| {Cereal} $\implies$ {Eggs} | 3 | 0.6 | 3 | $3/3 = 1.0$ | $\checkmark$ |
| {Bread} $\implies$ {Milk} | 3 | 0.6 | 4 | $3/4 = 0.75$ | $\checkmark$ |
| {Milk} $\implies$ {Bread} | 3 | 0.6 | 4 | $3/4 = 0.75$ | $\checkmark$ |
| {Bread} $\implies$ {Cereal} | 3 | 0.6 | 4 | $3/4 = 0.75$ | $\checkmark$ |
| {Cereal} $\implies$ {Bread} | 3 | 0.6 | 3 | $3/3 = 1.0$ | $\checkmark$ |

---

#### Step 2 -- Rule Extraction from $L_3$ (Confidence $\geq$ 75%)

From `{Eggs, Bread, Milk}`:

| Association Rule | Freq(Rule) | Support | Freq(LHS) | Confidence | Passes? |
|---|---|---|---|---|---|
| {Eggs} $\implies$ {Bread, Milk} | 3 | 0.6 | 5 | $3/5 = 0.6$ | Pruned |
| {Milk} $\implies$ {Eggs, Bread} | 3 | 0.6 | 4 | $3/4 = 0.75$ | $\checkmark$ |
| {Bread} $\implies$ {Eggs, Milk} | 3 | 0.6 | 4 | $3/4 = 0.75$ | $\checkmark$ |
| {Bread, Milk} $\implies$ {Eggs} | 3 | 0.6 | 3 | $3/3 = 1.0$ | $\checkmark$ |
| {Eggs, Bread} $\implies$ {Milk} | 3 | 0.6 | 4 | $3/4 = 0.75$ | $\checkmark$ |
| {Eggs, Milk} $\implies$ {Bread} | 3 | 0.6 | 4 | $3/4 = 0.75$ | $\checkmark$ |

From `{Eggs, Bread, Cereal}`:

| Association Rule | Freq(Rule) | Support | Freq(LHS) | Confidence | Passes? |
|---|---|---|---|---|---|
| {Eggs} $\implies$ {Bread, Cereal} | 3 | 0.6 | 5 | $3/5 = 0.6$ | Pruned |
| {Bread} $\implies$ {Eggs, Cereal} | 3 | 0.6 | 4 | $3/4 = 0.75$ | $\checkmark$ |
| {Cereal} $\implies$ {Eggs, Bread} | 3 | 0.6 | 3 | $3/3 = 1.0$ | $\checkmark$ |
| {Bread, Cereal} $\implies$ {Eggs} | 3 | 0.6 | 3 | $3/3 = 1.0$ | $\checkmark$ |
| {Eggs, Cereal} $\implies$ {Bread} | 3 | 0.6 | 3 | $3/3 = 1.0$ | $\checkmark$ |
| {Eggs, Bread} $\implies$ {Cereal} | 3 | 0.6 | 4 | $3/4 = 0.75$ | $\checkmark$ |

---

#### All Extracted Association Rules (Support $\geq$ 60%, Confidence $\geq$ 75%)

**From $L_2$:**

| Association Rule | Support | Confidence |
|---|---|---|
| {Eggs} $\implies$ {Bread} | 0.8 | 0.8 |
| {Bread} $\implies$ {Eggs} | 0.8 | 1.0 |
| {Eggs} $\implies$ {Milk} | 0.8 | 0.8 |
| {Milk} $\implies$ {Eggs} | 0.8 | 1.0 |
| {Cereal} $\implies$ {Eggs} | 0.6 | 1.0 |
| {Bread} $\implies$ {Milk} | 0.6 | 0.75 |
| {Milk} $\implies$ {Bread} | 0.6 | 0.75 |
| {Bread} $\implies$ {Cereal} | 0.6 | 0.75 |
| {Cereal} $\implies$ {Bread} | 0.6 | 1.0 |

**From $L_3$:**

| Association Rule | Support | Confidence |
|---|---|---|
| {Milk} $\implies$ {Eggs, Bread} | 0.6 | 0.75 |
| {Bread} $\implies$ {Eggs, Milk} | 0.6 | 0.75 |
| {Bread, Milk} $\implies$ {Eggs} | 0.6 | 1.0 |
| {Eggs, Bread} $\implies$ {Milk} | 0.6 | 0.75 |
| {Eggs, Milk} $\implies$ {Bread} | 0.6 | 0.75 |
| {Bread} $\implies$ {Eggs, Cereal} | 0.6 | 0.75 |
| {Cereal} $\implies$ {Eggs, Bread} | 0.6 | 1.0 |
| {Bread, Cereal} $\implies$ {Eggs} | 0.6 | 1.0 |
| {Eggs, Cereal} $\implies$ {Bread} | 0.6 | 1.0 |
| {Eggs, Bread} $\implies$ {Cereal} | 0.6 | 0.75 |

---

#### Calculating Lift for the Extracted Rules

After extracting rules, we compute Lift to determine which are actually **interesting** from a business standpoint.

**Interesting Rules from $L_2$ (Lift > 1):**

| Association Rule | Support | Confidence | Lift |
|---|---|---|---|
| {Bread} $\implies$ {Cereal} | 0.6 | 0.75 | 1.25 |
| {Cereal} $\implies$ {Bread} | 0.6 | 1.0 | 1.25 |

All other $L_2$ rules had Lift $= 1.0$ (no added value from bundling).

**Interesting Rules from $L_3$ (Lift > 1):**

| Association Rule | Support | Confidence | Lift |
|---|---|---|---|
| {Bread} $\implies$ {Eggs, Cereal} | 0.6 | 0.75 | 1.25 |
| {Cereal} $\implies$ {Eggs, Bread} | 0.6 | 1.0 | 1.25 |
| {Eggs, Cereal} $\implies$ {Bread} | 0.6 | 1.0 | 1.25 |
| {Eggs, Bread} $\implies$ {Cereal} | 0.6 | 0.75 | 1.25 |

All other $L_3$ rules had Lift $\leq 1.0$.

**Detailed Lift calculations from $L_2$:**

| Rule | Support(Rule) | Freq(LHS) | Confidence | Freq(RHS) | Support(RHS) | Lift |
|---|---|---|---|---|---|---|
| {Eggs} $\implies$ {Bread} | 0.8 | 5 | 0.8 | 4 | 0.8 | $0.8/0.8 = 1.0$ |
| {Bread} $\implies$ {Eggs} | 0.8 | 4 | 1.0 | 5 | 1.0 | $1.0/1.0 = 1.0$ |
| {Eggs} $\implies$ {Milk} | 0.8 | 5 | 0.8 | 4 | 0.8 | $0.8/0.8 = 1.0$ |
| {Milk} $\implies$ {Eggs} | 0.8 | 4 | 1.0 | 5 | 1.0 | $1.0/1.0 = 1.0$ |
| {Cereal} $\implies$ {Eggs} | 0.6 | 3 | 1.0 | 5 | 1.0 | $1.0/1.0 = 1.0$ |
| {Bread} $\implies$ {Milk} | 0.6 | 4 | 0.75 | 4 | 0.8 | $0.75/0.8 = 0.93$ |
| {Milk} $\implies$ {Bread} | 0.6 | 4 | 0.75 | 4 | 0.8 | $0.75/0.8 = 0.93$ |
| {Bread} $\implies$ {Cereal} | 0.6 | 4 | 0.75 | 3 | 0.6 | $0.75/0.6 = 1.25$ |
| {Cereal} $\implies$ {Bread} | 0.6 | 3 | 1.0 | 4 | 0.8 | $1.0/0.8 = 1.25$ |

---

## Types of Interesting Extracted Association Rules

Not all rules may be useful. A rule may exceed the confidence level, but the itemsets are also high in probability, so not much new information is revealed (low lift).

There are **two types of relationships of interest:**

**High Lift Rules** -- Association rules that show a lift in product sales for a particular product where the lift in sales is the result of its association with one or more other products. Marketing may use this information for promotions and bundling.

**Low Confidence Rules** -- Association rules that show a lower than expected confidence for a particular association. This may conclude that the products involved in the rule are frequent because they are **competing for the same market** (substitutes rather than complements).

---

## Challenges of the Apriori Algorithm

**Huge computational burden** -- The scanning processing of itemsets (Brute-force) is resource intensive. As the number of transactions and items increase, candidate generation and pruning often generates a huge number of candidates.

**Choice of minimum support threshold** -- Lowering the support threshold results in more frequent itemsets. More frequent itemsets may increase the number of candidates and max length of frequent itemsets, further increasing computation.

---

## Applying the Apriori Algorithm with Python

By understanding and applying the Apriori Algorithm, retailers can uncover valuable insights into customer purchasing patterns and optimise their marketing and sales strategies accordingly. These insights can help retailers make informed decisions about product placement, promotions, and inventory management to optimise sales and enhance the customer shopping experience.

The following demonstrates how to produce a Market Basket Analysis with key and supporting metrics using a real supermarket dataset (`basket_analysis.csv` with 999 transactions, 16 product columns, all one-hot-encoded).

---

### 1) Load the Dataset

```python
import pandas as pd
Dataset = pd.read_csv('/content/basket_analysis.csv', index_col=0)
Dataset
```

The dataset is already one-hot-encoded and ready to use by the algorithm. In a real-world scenario, data preprocessing and transformation are necessary.

---

### 2) Generate the Frequent Itemsets

We use the `apriori` function from the `mlxtend` library to find frequent itemsets.

A `min_support` threshold of 0.02 means that an itemset must appear in at least 2% of the transactions to be considered frequent. For our 999-transaction dataset, this translates to approximately 20 transactions. This ensures we do not miss significant itemsets while keeping it computationally efficient.

```python
from mlxtend.frequent_patterns import apriori, association_rules

# Apply the apriori algorithm to find frequent itemsets
frequent_itemsets = apriori(Dataset, min_support=0.02, use_colnames=True)

# Display the frequent itemsets
frequent_itemsets
```

---

### 3) Generate the Association Rules

Generate association rules from the frequent itemsets. These rules must meet a minimum lift to demonstrate interestingness.

```python
# Generate association rules from the frequent itemsets
rules = association_rules(
    frequent_itemsets,
    metric="lift",
    min_threshold=1.01,
    num_itemsets=len(frequent_itemsets)
)

# Calculate itemset size as total number of items in both antecedents and consequents
rules['itemset_size'] = rules['antecedents'].apply(len) + rules['consequents'].apply(len)

# Display the association rules sorted by lift
rules.sort_values(by="lift", ascending=False)
```

---

### 4) Visualise the Strength of Association Rules

#### Support vs Lift by Itemset Size

```python
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(12, 8))
scatter = plt.scatter(
    rules['support'],
    rules['lift'],
    c=rules['itemset_size'],
    cmap='jet',
    alpha=0.2,
    s=50
)

cbar = plt.colorbar(scatter, label='Itemset Size')
cbar.set_ticks(list(range(2, rules['itemset_size'].max() + 1)))

plt.xlabel('support')
plt.ylabel('lift')
plt.title('Association Rules: Support vs lift, Colored by Itemset Size')
plt.grid(True, linestyle='--', alpha=0.4)
plt.show()
```

**Key observation from this plot:** 5 groups of rules emerge, characterised by itemset size. As the itemset size increases:
- **Support decreases** -- Larger itemsets (containing more items) are less frequent, as it is rarer for multiple specific items to be purchased together.
- **Lift increases** -- Larger itemsets often have higher lift, indicating stronger associations among the items within those sets when they do occur.

---

### 5) Filter the Association Rules

Filter to show the top rule with the highest lift and support for each itemset size (cluster):

```python
# Sort by itemset size, then by lift and support
rules_sorted = rules.sort_values(
    by=['itemset_size', 'lift', 'support'],
    ascending=[True, False, False]
)

# Group by itemset size and select the top itemset in each group
top_rules = rules_sorted.groupby('itemset_size').head(1).reset_index(drop=False)

# Display the filtered rules
top_rules
```

#### Average Confidence by Itemset Size

```python
avg_confidence = rules.groupby('itemset_size')['confidence'].mean().reset_index()

plt.figure(figsize=(10, 6))
plt.plot(
    avg_confidence['itemset_size'],
    avg_confidence['confidence'],
    marker='o', linestyle='-', color='b'
)
plt.xlabel('Itemset Size')
plt.ylabel('Average Confidence')
plt.title('Average Confidence by Itemset Size')
plt.grid(True, linestyle='--', alpha=0.4)
plt.show()
```

**Key observation:** As the itemset size decreases, the average confidence tends to increase. Smaller itemsets are likely to have higher confidence levels, as the likelihood of a smaller set of items being bought together is higher compared to larger itemsets.

---

### 6) Analysis by Itemset Size -- Insights and Business Recommendations

**Itemset Size 6** -- Support ~0.025, Lift up to ~3.5, Avg Confidence ~0.26. High lift but low support and confidence -- very strong when they occur but rare. **Strategy:** Niche marketing, targeted promotions. Create special bundles for targeted customer segments through loyalty programs or personalised offers.

**Itemset Size 5** -- Support ~0.025-0.05, Lift up to ~2.5, Lowest average confidence. More frequent than size 6 with relatively high lift. **Strategy:** Targeted marketing campaigns. Promote combos (e.g., breakfast combos) in loyalty programs or personalised email marketing.

**Itemset Size 4** -- Support ~0.025-0.075, Lift ~1.0-2.0, Moderately high confidence. **Strategy:** Regular promotions and bundling. Bundle items in promotional displays or online banners. Offer slight discounts for purchasing all items together.

**Itemset Size 3** -- Support ~0.075-0.125, Lift ~1.0-1.5, High confidence. Quite frequent. **Strategy:** General promotions or discounts. Feature in weekly flyers or general discount campaigns. Offer discounts or bundle deals to encourage bulk purchases.

**Itemset Size 2** -- Support ~0.125-0.2, Lift ~1.0-1.25, Very high confidence. Most frequent rules. **Strategy:** Everyday promotions, standard product placements. Place items together in high-traffic areas for impulse purchases. Feature in standard marketing materials and daily deals.

---

### 7) Summary of Business Strategies

```mermaid
flowchart TD
    A["Association Rules by Itemset Size"] --> B["Size 6: Niche Marketing\nRare but strong"]
    A --> C["Size 5: Loyalty Programs\nModerately frequent, high lift"]
    A --> D["Size 4: Regular Promotions\nModerate frequency and lift"]
    A --> E["Size 3: General Discounts\nFrequent, high confidence"]
    A --> F["Size 2: Standard Placements\nMost frequent, highest confidence"]
```

- **Niche Marketing** -- Focus on rare but strong associations (large itemsets) for targeted promotions.
- **Loyalty Programs** -- Use moderately frequent itemsets with high lift and moderate confidence to encourage repeat purchases.
- **Regular Promotions** -- Promote moderately frequent itemsets with moderate lift and confidence through regular marketing channels.
- **General Discounts** -- Feature frequent itemsets with high confidence but lower lift in general promotions to attract a broad audience.
- **Standard Placements** -- Use very frequent itemsets with very high confidence but the lowest lift for everyday promotions and product placements.
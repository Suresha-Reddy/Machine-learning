# Linear Regression, Logistic Regression & Classifiers — Fundamentals

## 1. Linear Regression

**What it does:** Predicts a *continuous* number by fitting a straight line through data.

**Formula:** `y = w1*x1 + w2*x2 + ... + b`

**Example:** Predicting exam score from hours studied.
- Data: (1hr → 9), (5hr → 15), (10hr → 25)
- Model learns: `score ≈ 2.2 * hours + 3.2`
- Predict for 7 hours: `2.2*7 + 3.2 ≈ 18.6`

![Linear Regression fit](linear_regression_chart.png)

**How it's trained:** Minimize *Mean Squared Error (MSE)* between predicted and actual y, usually via Gradient Descent or the Normal Equation.

### Remember
- Output is a **number**, not a category (e.g. price, temperature, score).
- Sensitive to outliers — one extreme point can skew the line a lot.
- Assumes a roughly linear relationship between inputs and output.
- Always check **R²** (goodness of fit) — closer to 1 is better.

---

## 2. Logistic Regression

**What it does:** Predicts a *probability* (0 to 1) for a binary outcome, using the **sigmoid function** to squash any number into that range.

**Formula:**
`z = w*x + b` → `p = 1 / (1 + e^-z)`

**Example:** Predicting if an email is spam (1) or not (0) from word count of "free".
- If `z > 0` → `p > 0.5` → predict **spam**
- If `z < 0` → `p < 0.5` → predict **not spam**

![Logistic Regression sigmoid](logistic_regression_chart.png)

**How it's trained:** Minimize *Log Loss (Binary Cross-Entropy)*, not MSE.

### Remember
- Despite the name, it's a **classification** algorithm, not regression.
- Output is a probability; a **threshold** (usually 0.5) turns it into a class.
- Works best when classes are (close to) linearly separable.
- For >2 classes, extend to **Softmax / Multinomial Logistic Regression**.

---

## 3. Classifiers (General Concept)

**What they do:** Any model that assigns inputs to discrete categories (spam/not spam, cat/dog/bird, disease/no disease). Logistic Regression is one example; others include Decision Trees, SVM, k-NN, Naive Bayes, Neural Nets.

**Example — decision boundary:** A classifier learns a boundary line/curve that separates classes in feature space.

![Classifier decision boundary](classifier_boundary_chart.png)

**Binary vs. Multi-class:**
- Binary: 2 classes (yes/no).
- Multi-class: 3+ classes (setosa/versicolor/virginica).

### Remember
- **Accuracy isn't everything** — for imbalanced data (e.g. 99% not-fraud), use **Precision, Recall, F1-score, ROC-AUC** instead.
- **Confusion Matrix** is the go-to tool to see True/False Positives & Negatives.
- Overfitting risk: a classifier that perfectly separates *training* data may fail on new data — always validate on a held-out test set.
- Feature scaling (standardization) usually improves classifier performance, especially for distance-based models (k-NN, SVM).

---

## Quick Comparison

| | Linear Regression | Logistic Regression |
|---|---|---|
| Output | Continuous number | Probability → class |
| Use case | Price, score, temperature prediction | Spam/not-spam, churn/no-churn |
| Loss function | MSE | Log Loss |
| Core function | Straight line | Sigmoid curve |

## Cheat Sheet — Top Things to Remember
1. Linear Regression → **numbers**; Logistic Regression → **probabilities/classes**.
2. Sigmoid squashes any value into (0, 1); 0.5 is the default decision threshold.
3. MSE for regression, Log Loss for logistic/classification.
4. Classifiers are evaluated with Accuracy, Precision, Recall, F1, and Confusion Matrix — not just accuracy.
5. Always scale features and validate on unseen data to avoid overfitting.

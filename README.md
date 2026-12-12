# Artificial Intelligence & Machine Learning Projects

A collection of Python-based Artificial Intelligence and Machine Learning projects exploring different algorithms, data preprocessing techniques, model training, evaluation and prediction.

This repository contains three machine learning projects:

1. K-Nearest Neighbors (KNN) – Phishing Website Detection
2. Logistic Regression – Customer Value Prediction
3. K-Means Clustering – Customer Segmentation

---

## Projects

### 1. K-Nearest Neighbors (KNN) – Phishing Website Detection

A supervised machine learning project that classifies websites as either phishing or legitimate based on their website characteristics.

**Dataset:** `phishing_dataset.csv`

**Target Labels:**

- `-1` – Phishing
- `1` – Legitimate

**Implementation:**

- Loaded and processed the phishing website dataset using Pandas.
- Separated input features from target labels.
- Split the dataset into training and testing sets using an 80/20 ratio.
- Applied feature standardisation using `StandardScaler`.
- Trained a K-Nearest Neighbors classifier.
- Selected K = 5 for the final model.
- Compared different K values: 1, 3, 5 and 7.

**Evaluation Metrics:**

- Accuracy
- Precision
- Recall
- F1-score

**Visualisations:**

- Phishing and legitimate website distribution.
- K-value accuracy comparison.

---

### 2. Logistic Regression – Customer Value Prediction

A supervised machine learning project that predicts whether a customer is likely to be a high-value or regular customer based on historical purchasing behaviour.

**Dataset:** `Online Retail.xlsx`

**Data Preprocessing:**

- Removed records with missing Customer IDs.
- Removed cancelled transactions and invalid records.
- Calculated total transaction prices.
- Separated historical and future transaction records.
- Aggregated transaction data into customer-level features.
- Created a binary target based on future customer spending.

**Input Features:**

- `TotalOrders`
- `TotalQuantity`
- `TotalSpending`
- `AverageOrderValue`
- `DaysSinceLastPurchase`

**Target Classes:**

- `0` – Regular-value customer
- `1` – High-value customer

**Model Configuration:**

- Algorithm: Logistic Regression
- Training/testing split: 80/20
- Feature scaling: StandardScaler
- Maximum iterations: 1000

**Model Performance:**

| Metric   | Result |
| -------- | -----: |
| Accuracy | 74.17% |
| ROC AUC  | 0.8191 |

**Additional Evaluation:**

- Precision
- Recall
- F1-score
- Confusion matrix
- ROC AUC

**Additional Feature:**

The project includes an example customer prediction that displays the predicted customer category and prediction confidence.

---

### 3. K-Means Clustering – Customer Segmentation

An unsupervised machine learning project that groups customers according to their purchasing behaviour.

**Dataset:** `Online Retail.xlsx`

**Data Preprocessing:**

- Removed missing Customer IDs.
- Removed cancelled transactions and invalid records.
- Calculated total transaction prices.
- Aggregated transaction records by customer.
- Created customer-level purchasing features.
- Standardised features before clustering.

**Customer Features:**

- `TotalOrders`
- `TotalQuantity`
- `TotalSpending`

**Model Configuration:**

- Algorithm: K-Means Clustering
- Number of clusters: 3
- Feature scaling: StandardScaler

**Implementation:**

- Applied K-Means clustering to customer purchasing data.
- Grouped customers into three clusters.
- Analysed differences in purchasing behaviour between clusters.
- Saved the trained model for reuse.

**Visualisations:**

- Customer cluster distribution.
- Cluster comparisons.
- Customer purchasing behaviour.

**Graphical Interface:**

The project also includes a Tkinter-based interface with:

- Dashboard
- Customer prediction and segmentation
- Cluster analysis
- Charts and customer comparisons

---

## Technologies Used

| Technology      | Purpose                           |
| --------------- | --------------------------------- |
| Python          | Main programming language         |
| Pandas          | Data processing and analysis      |
| NumPy           | Numerical operations              |
| Scikit-learn    | Machine learning algorithms       |
| Matplotlib      | Data visualisation                |
| Seaborn         | Statistical visualisation         |
| Tkinter         | Graphical user interface          |
| Joblib / Pickle | Saving and loading trained models |

---

## Repository Structure

```text
artificial_intelligence/
│
├── DATASET/
│   ├── Online Retail.xlsx
│   └── phishing_dataset.csv
│
├── K-MEANS CLUSTER/
│   ├── customer_gui.py
│   ├── customer_model.pkl
│   └── k_mean_cluster.py
│
├── K-nearest neighbors/
│   └── knn.py
│
├── LOGISTIC REGRESSION/
│   └── logistic_regression.py
|
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd artificial_intelligence
```

### 3. Install the required dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Projects

Run each project from its respective directory.

**K-Nearest Neighbors:**

```bash
python "K-nearest neighbors/knn.py"
```

**Logistic Regression:**

```bash
python "LOGISTIC REGRESSION/logistic_regression.py"
```

**K-Means Clustering:**

```bash
python "K-MEANS CLUSTER/k_mean_cluster.py"
```

**K-Means Graphical Interface:**

```bash
python "K-MEANS CLUSTER/customer_gui.py"
```

Ensure the datasets are placed inside the `DATASET` directory and that the scripts use the correct file paths.

---

## Learning Objectives

Through these projects, I explore:

- Supervised and unsupervised machine learning.
- Data cleaning and preprocessing.
- Feature selection and feature engineering.
- Training and testing machine learning models.
- Classification and clustering.
- Model evaluation and performance metrics.
- Data visualisation.
- Building graphical interfaces for machine learning applications.
- Saving and reusing trained models.

---

## Future Improvements

These projects are still being developed and improved.

Planned improvements include:

- Exploring additional machine learning algorithms.
- Improving model performance and evaluation.
- Developing more interactive graphical interfaces.
- Improving data visualisation.
- Exploring Artificial Neural Networks and Deep Learning.

---

## Project Status

**Ongoing Development**

This repository serves as a practical exploration of Artificial Intelligence and Machine Learning using Python and real-world datasets.

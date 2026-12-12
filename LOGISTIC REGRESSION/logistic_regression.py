import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
file_path = BASE_DIR / "DATASET" / "Online Retail.xlsx"

df = pd.read_excel(file_path)

print("Original Dataset:")
print(df.head())
print("\nOriginal Dataset Shape:")
print(df.shape)


# Data cleaning
df = df.dropna(subset=["CustomerID"])

df = df[
    ~df["InvoiceNo"].astype(str).str.startswith("C")
]

df = df[df["Quantity"] > 0]
df = df[df["UnitPrice"] > 0]

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
df["CustomerID"] = df["CustomerID"].astype(int)

print("\nCleaned Dataset:")
print(df.head())
print("\nCleaned Dataset Shape:")
print(df.shape)


# Separate historical and future transactions
cutoff_date = pd.Timestamp("2011-09-01")

historical = df[
    df["InvoiceDate"] < cutoff_date
]

future = df[
    df["InvoiceDate"] >= cutoff_date
]

print("\nHistorical Records:", len(historical))
print("Future Records:", len(future))


# Create customer features
customer_data = historical.groupby("CustomerID").agg(
    TotalOrders=("InvoiceNo", "nunique"),
    TotalQuantity=("Quantity", "sum"),
    TotalSpending=("TotalPrice", "sum"),
    LastPurchase=("InvoiceDate", "max")
)

customer_data["AverageOrderValue"] = (
    customer_data["TotalSpending"] /
    customer_data["TotalOrders"]
)

customer_data["DaysSinceLastPurchase"] = (
    cutoff_date - customer_data["LastPurchase"]
).dt.days

customer_data = customer_data.drop(
    columns=["LastPurchase"]
)


# Create target variable using future spending
future_spending = future.groupby("CustomerID").agg(
    FutureSpending=("TotalPrice", "sum")
)

customer_data = customer_data.join(
    future_spending,
    how="inner"
)

spending_median = customer_data["FutureSpending"].median()

customer_data["Target"] = (
    customer_data["FutureSpending"] >= spending_median
).astype(int)

print("\nCustomer Dataset:")
print(customer_data.head())

print("\nCustomer Dataset Shape:")
print(customer_data.shape)

print("\nTarget Distribution:")
print(customer_data["Target"].value_counts())


# Select features and target
X = customer_data[
    [
        "TotalOrders",
        "TotalQuantity",
        "TotalSpending",
        "AverageOrderValue",
        "DaysSinceLastPurchase"
    ]
]

y = customer_data["Target"]

print("\nInput Features:")
print(X.head())

print("\nTarget:")
print(y.head())


# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# Scale features to a common range
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Train Logistic Regression model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nLogistic Regression Training Completed!")


# Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)


# Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy * 100, "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Regular-value",
            "High-value"
        ],
        zero_division=0
    )
)

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

auc = roc_auc_score(y_test, y_prob[:, 1])

print("\nROC AUC Score:")
print(auc)


# Visualize confusion matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Regular-value",
        "High-value"
    ],
    yticklabels=[
        "Regular-value",
        "High-value"
    ]
)

plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.tight_layout()
plt.show()


# Visualize model accuracy
plt.figure(figsize=(6, 4))

plt.bar(
    ["Logistic Regression"],
    [accuracy * 100]
)

plt.title("Logistic Regression Accuracy")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

plt.tight_layout()
plt.show()


# Test a customer prediction
sample = X_test[0].reshape(1, -1)

prediction = model.predict(sample)
probability = model.predict_proba(sample)

print("\nCUSTOMER PREDICTION")

if prediction[0] == 1:
    print("Customer Category: High-value")
else:
    print("Customer Category: Regular-value")

print(
    "Prediction Confidence:",
    round(probability[0][prediction[0]] * 100, 2),
    "%"
)

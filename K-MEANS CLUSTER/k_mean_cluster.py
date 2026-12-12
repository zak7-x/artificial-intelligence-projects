
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.abspath(
    os.path.join(BASE_DIR, "..", "DATASET", "Online Retail.xlsx")
)

MODEL_PATH = os.path.join(BASE_DIR, "customer_model.pkl")


# Load dataset
df = pd.read_excel(DATASET_PATH)

print("=" * 50)
print("CUSTOMER SEGMENTATION USING K-MEANS")
print("=" * 50)

print("\nOriginal dataset:", df.shape)


# Clean dataset
df = df.dropna(subset=["CustomerID"])

df = df[
    ~df["InvoiceNo"].str.startswith("C", na=False)
].copy()

df = df[
    (df["Quantity"] > 0) &
    (df["UnitPrice"] > 0)
].copy()

df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

print("Cleaned dataset:", df.shape)


# Prepare customer data
customer_data = df.groupby("CustomerID").agg({
    "InvoiceNo": "nunique",
    "Quantity": "sum",
    "TotalPrice": "sum"
})

customer_data.columns = [
    "TotalOrders",
    "TotalQuantity",
    "TotalSpending"
]

print("\nCustomer data:")
print(customer_data.head())

print("\nTotal customers:", len(customer_data))


# Scale customer features
scaler = StandardScaler()

scaled_data = scaler.fit_transform(customer_data)


# Evaluate different numbers of clusters
print("\nSilhouette Scores:")

for k in range(2, 7):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(scaled_data)

    score = silhouette_score(scaled_data, labels)

    print("K =", k, "| Silhouette Score:", round(score, 4))


# Apply the Elbow Method
inertia_values = []

for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(scaled_data)

    inertia_values.append(kmeans.inertia_)


plt.figure(figsize=(10, 6))

plt.plot(
    range(1, 11),
    inertia_values,
    marker="o",
    linewidth=2
)

plt.title("Elbow Method for Choosing K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(range(1, 11))
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# Train final model using 3 clusters
kmeans_final = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

customer_data["Cluster"] = kmeans_final.fit_predict(
    scaled_data
)


# Analyse customer clusters
cluster_analysis = customer_data.groupby("Cluster").agg({
    "TotalOrders": "mean",
    "TotalQuantity": "mean",
    "TotalSpending": "mean"
})

print("\nCluster Analysis:")
print(cluster_analysis.round(2))

print("\nCustomers in each cluster:")
print(
    customer_data["Cluster"]
    .value_counts()
    .sort_index()
)


# Save model and customer data
joblib.dump(
    {
        "model": kmeans_final,
        "scaler": scaler,
        "customers": customer_data
    },
    MODEL_PATH
)

print("\nModel saved successfully!")
print("Model location:", MODEL_PATH)


# Visualise customer segments
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=customer_data,
    x="TotalOrders",
    y="TotalSpending",
    hue="Cluster",
    palette="viridis",
    alpha=0.7
)

plt.title("Customer Segmentation Using K-Means")
plt.xlabel("Total Orders")
plt.ylabel("Total Spending")
plt.legend(title="Customer Cluster")

plt.tight_layout()
plt.show()


# Project summary
print("\n" + "=" * 50)
print("PROJECT SUMMARY")
print("=" * 50)

print("Original dataset records: 541909")
print("Cleaned transaction records:", len(df))
print("Total customers analysed:", len(customer_data))
print("Number of clusters:", kmeans_final.n_clusters)

print("\nCustomer segmentation completed successfully!")
print("=" * 50)

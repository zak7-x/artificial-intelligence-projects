
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


data = pd.read_csv("../DATASET/phishing_dataset.csv")

X = data.drop("Result", axis=1)
y = data["Result"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


knn_classifier = KNeighborsClassifier(n_neighbors=5)
knn_classifier.fit(X_train_scaled, y_train)

y_prediction = knn_classifier.predict(X_test_scaled)


class_counts = y.value_counts().sort_index()

plt.figure(figsize=(8, 5))

sns.barplot(
    x=["Phishing", "Legitimate"],
    y=[class_counts[-1], class_counts[1]]
)

plt.title("Phishing and Legitimate Website Distribution")
plt.xlabel("Website Type")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.show()


k_values = [1, 3, 5, 7]

accuracies = []
precisions = []
recalls = []
f1_scores = []


for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    accuracies.append(accuracy_score(y_test, predictions))
    precisions.append(precision_score(y_test, predictions, pos_label=-1))
    recalls.append(recall_score(y_test, predictions, pos_label=-1))
    f1_scores.append(f1_score(y_test, predictions, pos_label=-1))


print("\nK-VALUE COMPARISON")
print("=" * 60)

for i in range(len(k_values)):
    print(f"\nK = {k_values[i]}")
    print(f"Accuracy:  {accuracies[i] * 100:.2f}%")
    print(f"Precision: {precisions[i] * 100:.2f}%")
    print(f"Recall:    {recalls[i] * 100:.2f}%")
    print(f"F1-score:  {f1_scores[i] * 100:.2f}%")


accuracy_percentages = [accuracy * 100 for accuracy in accuracies]

plt.figure(figsize=(8, 5))

plt.plot(
    k_values,
    accuracy_percentages,
    marker="o",
    linestyle="-"
)

plt.title("KNN Accuracy Comparison")
plt.xlabel("K Value")
plt.ylabel("Accuracy (%)")
plt.xticks(k_values)
plt.ylim(90, 100)
plt.grid(True)
plt.tight_layout()
plt.show()


accuracy = accuracy_score(y_test, y_prediction)
precision = precision_score(y_test, y_prediction, pos_label=-1)
recall = recall_score(y_test, y_prediction, pos_label=-1)
f1 = f1_score(y_test, y_prediction, pos_label=-1)


print("\nFINAL KNN MODEL RESULTS")
print("=" * 40)
print(f"Selected K: 5")
print(f"Accuracy:   {accuracy * 100:.2f}%")
print(f"Precision:  {precision * 100:.2f}%")
print(f"Recall:     {recall * 100:.2f}%")
print(f"F1-score:   {f1 * 100:.2f}%")


print("\nDATASET INFORMATION")
print("=" * 40)
print(f"Training records: {X_train.shape[0]}")
print(f"Testing records:  {X_test.shape[0]}")


print("\nSAMPLE PREDICTIONS")
print("=" * 40)

print("Actual labels:    ", y_test.head(10).tolist())
print("Predicted labels: ", y_prediction[:10])

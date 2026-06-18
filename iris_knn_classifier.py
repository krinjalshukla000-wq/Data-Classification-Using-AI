# ============================================================
# DecodeLabs | Project 2: Data Classification Using AI
# Algorithm  : K-Nearest Neighbors (KNN)
# Dataset    : Iris Benchmark (150 samples, 3 classes, 4 features)
# Pipeline   : Load → Scale → Split → Train → Predict → Evaluate
# ============================================================

# ---------- 1. IMPORTS ----------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)

print("=" * 60)
print("  DecodeLabs — Project 2: Data Classification Using AI")
print("=" * 60)


# ---------- 2. LOAD & EXPLORE THE DATASET ----------
print("\n[STEP 1] Loading the Iris Dataset...")
iris = load_iris()

# Convert to DataFrame for easy exploration
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df["target"] = iris.target
df["species"] = df["target"].map({0: "Setosa", 1: "Versicolor", 2: "Virginica"})

print(f"\nDataset Shape : {df.shape}  (rows × columns)")
print(f"Classes       : {list(iris.target_names)}")
print(f"Features      : {iris.feature_names}")
print("\nFirst 5 rows:")
print(df.head())
print("\nClass distribution:")
print(df["species"].value_counts())
print("\nBasic statistics:")
print(df.describe().round(2))


# ---------- 3. FEATURE SCALING (The Gatekeeper Rule) ----------
print("\n[STEP 2] Applying StandardScaler (mean=0, variance=1)...")

X = iris.data          # Features matrix
y = iris.target        # Labels vector

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("  Raw feature range (sepal length)  :",
      f"{X[:, 0].min():.1f} – {X[:, 0].max():.1f}")
print("  Scaled feature range (sepal length):",
      f"{X_scaled[:, 0].min():.2f} – {X_scaled[:, 0].max():.2f}")


# ---------- 4. TRAIN-TEST SPLIT (80 / 20) ----------
print("\n[STEP 3] Splitting data → 80% train / 20% test (shuffled)...")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.20,
    random_state=42,
    shuffle=True,          # Removes order bias
    stratify=y,            # Keeps class proportions equal
)

print(f"  Training samples : {X_train.shape[0]}")
print(f"  Testing  samples : {X_test.shape[0]}")


# ---------- 5. FIND OPTIMAL K (The Elbow Method) ----------
print("\n[STEP 4] Finding optimal K via error-rate curve...")

error_rates = []
k_range = range(1, 31)

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    error_rates.append(1 - accuracy_score(y_test, preds))

optimal_k = k_range[np.argmin(error_rates)]
print(f"  Optimal K = {optimal_k}  (lowest error rate: {min(error_rates):.4f})")


# ---------- 6. TRAIN THE MODEL ----------
print(f"\n[STEP 5] Training KNeighborsClassifier (K={optimal_k})...")

model = KNeighborsClassifier(n_neighbors=optimal_k)
model.fit(X_train, y_train)          # FIT — memorize the map
predictions = model.predict(X_test)  # PREDICT — apply logic


# ---------- 7. EVALUATE ----------
print("\n[STEP 6] Evaluating the model...")

acc    = accuracy_score(y_test, predictions)
f1_mac = f1_score(y_test, predictions, average="macro")
cm     = confusion_matrix(y_test, predictions)

print(f"\n  Accuracy : {acc * 100:.2f}%")
print(f"  F1 Score (macro) : {f1_mac:.4f}")
print("\n  Classification Report:")
print(classification_report(y_test, predictions,
                             target_names=iris.target_names))
print("  Confusion Matrix:")
print(cm)


# ---------- 8. VISUALISATIONS ----------
print("\n[STEP 7] Generating visualisation plots...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("DecodeLabs | Project 2 — KNN Iris Classifier",
             fontsize=15, fontweight="bold", y=1.01)

# --- Plot A: Elbow Curve ---
ax = axes[0, 0]
ax.plot(k_range, error_rates, marker="o", color="steelblue", linewidth=2)
ax.axvline(x=optimal_k, color="orangered", linestyle="--",
           label=f"Optimal K = {optimal_k}")
ax.set_title("Elbow Curve — Choosing K")
ax.set_xlabel("K Value")
ax.set_ylabel("Error Rate")
ax.legend()
ax.grid(True, alpha=0.3)

# --- Plot B: Confusion Matrix ---
ax = axes[0, 1]
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names,
            yticklabels=iris.target_names, ax=ax)
ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")

# --- Plot C: Feature scatter (Petal Length vs Petal Width) ---
ax = axes[1, 0]
colors = ["#2196F3", "#FF9800", "#4CAF50"]
for i, species in enumerate(iris.target_names):
    mask = y == i
    ax.scatter(X[mask, 2], X[mask, 3],
               label=species, color=colors[i], alpha=0.7, edgecolors="k", s=60)
ax.set_title("Feature Space: Petal Length vs Petal Width")
ax.set_xlabel("Petal Length (cm)")
ax.set_ylabel("Petal Width (cm)")
ax.legend()
ax.grid(True, alpha=0.3)

# --- Plot D: Prediction accuracy bar ---
ax = axes[1, 1]
per_class_f1 = f1_score(y_test, predictions, average=None)
bars = ax.bar(iris.target_names, per_class_f1,
              color=colors, edgecolor="black")
ax.set_title("F1 Score per Class")
ax.set_ylabel("F1 Score")
ax.set_ylim(0, 1.1)
for bar, val in zip(bars, per_class_f1):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.2f}", ha="center", fontweight="bold")
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("iris_knn_results.png", dpi=150, bbox_inches="tight")
print("  Plots saved → iris_knn_results.png")
plt.show()


# ---------- 9. PREDICT ON NEW DATA ----------
print("\n[BONUS] Predicting a brand-new flower sample...")

# Example: sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2
new_sample = np.array([[5.1, 3.5, 1.4, 0.2]])
new_sample_scaled = scaler.transform(new_sample)
prediction = model.predict(new_sample_scaled)
proba = model.predict_proba(new_sample_scaled)[0]

print(f"  Input  : {new_sample[0]}")
print(f"  Predicted class : {iris.target_names[prediction[0]].upper()}")
print(f"  Class probabilities:")
for name, p in zip(iris.target_names, proba):
    print(f"    {name:12s}: {p * 100:.1f}%")

print("\n" + "=" * 60)
print("  Project 2 complete! Badge earned.")
print("=" * 60)

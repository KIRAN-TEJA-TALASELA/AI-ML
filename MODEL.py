# =========================================
# 1. IMPORTS
# =========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# =========================================
# 2. DATA LOADING
# =========================================
df = pd.read_csv(r"C:\Users\kinnu\Downloads\data.csv")
df_labels = pd.read_csv(r"C:\Users\kinnu\Downloads\labels.csv")

# Rename columns
df.rename(columns={"Unnamed: 0": "sample"}, inplace=True)
df_labels.rename(columns={"Unnamed: 0": "sample"}, inplace=True)

# Merge datasets
df_merged = pd.merge(df, df_labels, on="sample")

# =========================================
# 3. FEATURE SELECTION & LABEL ENCODING
# =========================================
feature_df = df_merged.drop(columns=["sample", "Class"])

# Using first 30 features (can be extended later)
X = feature_df.iloc[:, :30]
y = df_merged["Class"]

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# =========================================
# 4. TRAIN-TEST SPLIT
# =========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# =========================================
# 5. FEATURE SCALING
# =========================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================================
# 6. PCA (FOR VISUALIZATION ONLY)
# =========================================
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)

plt.figure(figsize=(8, 6))
plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train, cmap='viridis')
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA of Gene Expression Data")
plt.colorbar()
plt.show()

# =========================================
# 7. LOGISTIC REGRESSION (C TUNING)
# =========================================
print("\n===== LOGISTIC REGRESSION RESULTS =====")

C_values = [0.5, 1, 2, 5]

for c in C_values:
    log_model = LogisticRegression(
        C=c,
        max_iter=3000,
        class_weight="balanced"
    )

    log_model.fit(X_train_scaled, y_train)
    y_pred = log_model.predict(X_test_scaled)

    print(f"\n===== C = {c} =====")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Unique in y_test:", np.unique(y_test))
    print("Unique in y_pred:", np.unique(y_pred))

    print(classification_report(y_test, y_pred, target_names=le.classes_))

# =========================================
# 8. CONFUSION MATRIX (FINAL MODEL)
# =========================================
cm = confusion_matrix(y_test, y_pred, labels=np.unique(y_test))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=le.classes_
)

disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# =========================================
# 9. LINEAR REGRESSION (EXPERIMENTAL)
# =========================================
X_lr = X_train_scaled[:, 1:30]
y_lr = X_train_scaled[:, 0]

linear_model = LinearRegression()
linear_model.fit(X_lr, y_lr)

y_lr_pred = linear_model.predict(X_test_scaled[:, 1:30])

print("\nLinear Regression R2 Score:",
      linear_model.score(X_test_scaled[:, 1:30], X_test_scaled[:, 0]))

# =========================================
# 10. K-MEANS CLUSTERING
# =========================================
kmeans = KMeans(
    n_clusters=len(np.unique(y_encoded)),
    random_state=42
)

clusters = kmeans.fit_predict(X_train_pca)

plt.figure(figsize=(8, 6))
plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=clusters, cmap='rainbow')
plt.title("K-Means Clustering (PCA Reduced Data)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()
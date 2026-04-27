# 🔬 Multi-Class Cancer Classification using Machine Learning

## 📌 Overview
This project focuses on classifying multiple cancer types using gene expression data and machine learning techniques. It demonstrates a complete end-to-end pipeline, including preprocessing, model training, evaluation, and analysis of model behavior.

---

## 🎯 Objective
To build a machine learning model that can accurately classify cancer types based on gene expression data and to analyze the impact of preprocessing, feature handling, and model tuning on performance.

---

## 🧪 Dataset
- High-dimensional gene expression dataset (~20,000 features)
- Multi-class classification problem

### Cancer Types:
- BRCA (Breast Cancer)
- COAD (Colon Cancer)
- KIRC (Kidney Cancer)
- LUAD (Lung Cancer)
- PRAD (Prostate Cancer)

---

## ⚙️ Workflow

### 1. Data Loading & Merging
- Loaded feature dataset and label dataset
- Renamed columns for consistency
- Merged datasets using a common identifier

### 2. Data Preprocessing
- Removed unnecessary columns
- Selected relevant features
- Encoded categorical labels using LabelEncoder

### 3. Train-Test Split
- Used stratified splitting to maintain class distribution

### 4. Feature Scaling
- Applied StandardScaler for normalization
- Ensured consistent scaling between training and testing data

### 5. PCA (Dimensionality Reduction)
- Applied PCA for visualization only
- Reduced features to 2 components for plotting

### 6. Model Training
- Logistic Regression used for classification
- Applied:
  - Class balancing (`class_weight='balanced'`)
  - Hyperparameter tuning (C values)

### 7. Model Evaluation
- Accuracy score
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score)

### 8. Additional Experiments
- Linear Regression (for comparison)
- K-Means Clustering (unsupervised learning)

---

## 📊 Results

| Class | Precision | Recall | F1-score |
|------|----------|--------|---------|
| BRCA | 0.80 | 0.88 | 0.84 |
| COAD | 0.93 | 0.88 | 0.90 |
| KIRC | 0.97 | 1.00 | 0.98 |
| LUAD | 0.75 | 0.64 | 0.69 |
| PRAD | 0.96 | 0.89 | 0.92 |

**Overall Accuracy: ~86%**

---

## 📊 Visualizations

### 🔹 Confusion Matrix
![Confusion Matrix](results/confusion_matrix.png)

### 🔹 PCA Visualization
![PCA Plot](results/pca_plot.png)

### 🔹 K-Means Clustering
![Clustering](results/clustering.png)

---

## 🔍 Key Insights

- PCA is effective for visualization but reduces model performance when used for training
- Feature scaling is essential for Logistic Regression
- Class imbalance significantly impacts predictions
- Hyperparameter tuning (C values) reached a saturation point where performance did not change
- This indicates that:
  - The model reached a stable solution
  - Feature quality is the limiting factor
- LUAD class shows lower recall due to overlap with other classes

---

## 🚀 Future Improvements

- Feature Selection (SelectKBest, L1 regularization)
- Advanced models (Random Forest, XGBoost)
- Hyperparameter tuning using GridSearchCV
- Improving classification of overlapping classes (especially LUAD)

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## 📂 Project Structure

AI-ML/
│
├── MODEL.py  
├── README.md  
├── requirements.txt  
└── results/  
    ├── confusion_matrix.png  
    ├── pca_plot.png  
    └── clustering.png  

---

## 💡 Key Learning

> Data preprocessing and feature quality often have a greater impact on model performance than simply tuning model parameters.

---

## 👨‍💻 Author

**Kiran Teja Talasela**  
B.Tech Biotechnology Student  

---

## 📌 Note

This project was developed as part of a learning exercise to understand machine learning workflows, model behavior, and challenges associated with high-dimensional biological data.
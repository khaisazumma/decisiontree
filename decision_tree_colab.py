# -*- coding: utf-8 -*-
"""Decision Tree - Versi Local"""

# === 1. Import Library ===
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# === 2. Baca File heart.csv ===
# Pastikan file "heart.csv" ada di folder yang sama dengan script ini
df = pd.read_csv("heart.csv")

print("=== Semua Data (5 baris awal) ===")
print(df.head())

# === 3. Grouping Berdasarkan Kolom Target ===
print("\n=== Grouping Target (Kelas) ===")
print(df['target'].value_counts())

# === 4. Pisahkan Fitur (X) dan Target (y) ===
X = df.drop('target', axis=1)
y = df['target']

# === 5. Split Data Training & Testing ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("\n=== Pembagian Data ===")
print("Jumlah data training:", len(X_train))
print("Jumlah data testing :", len(X_test))

# === 6. Decision Tree Training ===
clf = DecisionTreeClassifier(criterion='entropy', random_state=42, max_depth=4)  
clf.fit(X_train, y_train)

# === 7. Evaluasi ===
y_pred = clf.predict(X_test)

print("\n=== Akurasi Model ===")
print(f"Akurasi: {accuracy_score(y_test, y_pred):.4f}")

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=clf.classes_, yticklabels=clf.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# === 8. Visualisasi Decision Tree ===
plt.figure(figsize=(20,10))
plot_tree(clf, feature_names=X.columns, class_names=clf.classes_.astype(str), filled=True)
plt.show()

# === 9. Prediksi Input Baru (Manual) ===
print("\n================= INPUT MANUAL PASIEN =================")
umur = int(input("Umur pasien = "))
jk = int(input("Jenis Kelamin (1=Laki-laki, 0=Perempuan) = "))
cp = int(input("Chest Pain Type (0-3) = "))
trestbps = int(input("Resting Blood Pressure = "))
chol = int(input("Cholesterol = "))
fbs = int(input("Fasting Blood Sugar > 120 mg/dl (1=Ya, 0=Tidak) = "))
restecg = int(input("Resting ECG (0-2) = "))
thalach = int(input("Max Heart Rate = "))
exang = int(input("Exercise induced angina (1=Ya, 0=Tidak) = "))
oldpeak = float(input("ST depression (oldpeak) = "))
slope = int(input("Slope (0-2) = "))
ca = int(input("Major vessels (0-3) = "))
thal = int(input("Thal (1=Normal, 2=Fixed defect, 3=Reversable defect) = "))

# susun sesuai urutan kolom dataset
sample_input = [[umur, jk, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]]
sample_df = pd.DataFrame(sample_input, columns=X.columns)

pred = clf.predict(sample_df)
hasil = "Penyakit Jantung" if pred[0] == 1 else "Sehat"
print("\nArray input pasien:", sample_input)
print("Hasil Prediksi:", hasil)

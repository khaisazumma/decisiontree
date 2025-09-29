import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

# Load dataset
df = pd.read_csv("heart.csv")

# Pisahkan fitur (X) dan target (y)
X = df.drop("target", axis=1)
y = df["target"]

# Latih model Decision Tree
clf = DecisionTreeClassifier(criterion='entropy', random_state=42, max_depth=4)
clf.fit(X, y)

# Simpan model ke file pkl
with open("heart_model.pkl", "wb") as f:
    pickle.dump(clf, f)

print("✅ Model berhasil disimpan ke heart_model.pkl")

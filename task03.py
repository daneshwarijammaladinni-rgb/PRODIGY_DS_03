# PRODIGY_DS_03
# Decision Tree Classifier - Bank Marketing Dataset

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# ===============================
# 1. Load Dataset
# ===============================

df = pd.read_csv("bank.csv", sep=";")

print("Dataset Loaded Successfully!\n")
print(df.head())

# ===============================
# 2. Convert Categorical Data
# ===============================

# Convert all categorical columns into numeric using one-hot encoding
df = pd.get_dummies(df, drop_first=True)

print("\nCategorical columns converted successfully!")

# ===============================
# 3. Define Features & Target
# ===============================

X = df.drop("y_yes", axis=1)   # target column becomes y_yes
y = df["y_yes"]

# ===============================
# 4. Train-Test Split
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# 5. Build Decision Tree Model
# ===============================

model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# ===============================
# 6. Predictions
# ===============================

y_pred = model.predict(X_test)

# ===============================
# 7. Evaluation
# ===============================

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ===============================
# 8. Plot Decision Tree
# ===============================

plt.figure(figsize=(20,10))
plot_tree(model, filled=True)
plt.title("Decision Tree Classifier - Bank Dataset")
plt.savefig("decision_tree.png")
plt.show()

print("\nTask 03 Completed Successfully!")
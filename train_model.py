# train_model.py
"""
Train a RandomForest model from your CSV dataset and save it as model.pkl
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

# Replace with your dataset path
csv_file = "data.csv"

if not os.path.exists(csv_file):
    raise FileNotFoundError(f"{csv_file} not found.")

# Load dataset
data = pd.read_csv(csv_file)
X = data.iloc[:, :-1]  # features
y = data.iloc[:, -1]   # target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save the trained model as model.pkl
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("model.pkl created successfully!")

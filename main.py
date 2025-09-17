
import numpy as np
import pandas as pd
from random_forest.random_forest import RandomForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load example dataset
data = pd.read_csv("examples/dataset.csv")
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
rf = RandomForest(n_trees=10, max_depth=5)
rf.fit(X_train, y_train)

# Predict
y_pred = rf.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))

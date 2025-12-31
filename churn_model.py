# churn_model_auto.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.datasets import make_classification
import os

# Step 1: Check if CSV exists
if not os.path.exists("data/churn.csv"):
    print("CSV not found. Generating new dataset...")
    X, y = make_classification(
        n_samples=500, n_features=8, n_informative=5, n_redundant=0,
        n_classes=2, random_state=42
    )
    df = pd.DataFrame(X, columns=[
        "Age", "Tenure", "Balance", "NumOfProducts",
        "HasCrCard", "IsActiveMember", "EstimatedSalary", "RandomFeature"
    ])
    df["Churn"] = y
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/churn.csv", index=False)
    print("New churn.csv created with 500 rows!")

# Step 2: Load dataset
data = pd.read_csv("data/churn.csv")

# Step 3: Prepare features and target
X = data.drop(["Churn"], axis=1)
y = data["Churn"]

# Step 4: Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Step 6: Predict and evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy*100:.2f}%")

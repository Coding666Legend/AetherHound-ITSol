
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load the dataset
data = pd.read_csv("atherhound_ml_dataset.csv")

# Step 2: Separate features and target
X = data.drop("anomaly_type", axis=1)
y = data["anomaly_type"]

# Step 3: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Step 4: Load the trained model
model = joblib.load("atherhound_rf_model.pkl")
# Step 5: Make predictions
predictions = model.predict(X_test)

# Step 6: Evaluate the model
accuracy = accuracy_score(y_test, predictions)

print("Experiment AA - Model Testing")
print("--------------------------------")
print("Actual Labels:")
print(y_test.values)

print("\nPredicted Labels:")
print(predictions)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))


import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load dataset
data = pd.read_csv("atherhound_ml_dataset.csv")

# Step 2: Separate features and target
X = data.drop("anomaly_type", axis=1)
y = data["anomaly_type"]

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Step 4: Define parameter combinations
parameter_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

# Step 5: Create Random Forest model
rf_model = RandomForestClassifier(random_state=42)

# Step 6: Search for better parameters
grid_search = GridSearchCV(
    estimator=rf_model,
    param_grid=parameter_grid,
    cv=5,
    scoring="f1_macro",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

# Step 7: Get the best model
best_model = grid_search.best_estimator_

print("Experiment AB - Model Improvement")
print("----------------------------------")

print("Best Parameters:")
print(grid_search.best_params_)

# Step 8: Test improved model
predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nImproved Model Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Step 9: Save improved model
joblib.dump(best_model, "atherhound_rf_improved_model.pkl")

print("\nImproved model saved successfully!")

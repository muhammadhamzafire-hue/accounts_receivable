import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
data = pd.read_csv("cleaned_credit_data.csv")

# Fix column names
data.columns = data.columns.str.replace(" ", "_")

# Define features and target
X = data.drop("default_payment_next_month", axis=1)
y = data["default_payment_next_month"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model + feature columns
joblib.dump(model, "default_model.pkl")
joblib.dump(X.columns.tolist(), "features.pkl")

print("Model and features saved successfully!")
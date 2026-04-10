import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("cleaned_credit_data.csv")

# Fix column names
data.columns = data.columns.str.replace(" ", "_")

# Target variable
y = data["default_payment_next_month"]

# Features
X = data.drop("default_payment_next_month", axis=1)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Random Forest Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, predictions))
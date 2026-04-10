import pandas as pd

# Skip the first row (dataset description)
data = pd.read_excel("default_of_credit_card_clients.xls", header=1)

print("Original Shape:", data.shape)

# Remove duplicates
data = data.drop_duplicates()

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Remove ID column
data = data.drop("ID", axis=1)

# Save cleaned dataset
data.to_csv("cleaned_credit_data.csv", index=False)

print("Cleaned dataset saved successfully!")
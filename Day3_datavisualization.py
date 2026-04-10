import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
data = pd.read_csv("cleaned_credit_data.csv")

# Graph 1: Default vs Non-default
sns.countplot(x="default payment next month", data=data)
plt.title("Default vs Non-Default Customers")
plt.xlabel("Default (1 = Yes, 0 = No)")
plt.ylabel("Number of Customers")
plt.show()

# Graph 2: Age Distribution
plt.hist(data["AGE"], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.show()

# Graph 3: Credit Limit Distribution
plt.hist(data["LIMIT_BAL"], bins=20)
plt.title("Credit Limit Distribution")
plt.xlabel("Credit Limit")
plt.ylabel("Number of Customers")
plt.show()
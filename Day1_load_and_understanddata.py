import streamlit as st
import pandas as pd

pd.set_option('display.max_rows', None)

df = pd.read_csv("your_dataset.csv")

st.dataframe(df)

# Show dataset shape
print("\nDataset shape:")
print(data.shape)

# Show column names
print("\nColumns in dataset:")
print(data.columns)

import pandas as pd

# Load the dataset
df = pd.read_csv("dataset/IMDB Dataset.csv")

# Display first 5 rows
print("FIRST 5 REVIEWS:")
print(df.head())

# Display dataset information
print("\nDATASET INFORMATION:")
print(df.info())

# Display number of rows and columns
print("\nDATASET SHAPE:")
print(df.shape)

# Check positive and negative reviews
print("\nSENTIMENT DISTRIBUTION:")
print(df["sentiment"].value_counts())

# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

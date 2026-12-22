# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    Normalizer
)
# Load numerical dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
# Select numerical columns
X = df.iloc[:, :4]
print("Original Data:")
print(X.head())
# Apply four scaling techniques
scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler(),
    "Normalizer": Normalizer()
}
# Store scaled data
scaled_data = {}
for name, scaler in scalers.items():
    scaled_data[name] = scaler.fit_transform(X)
    print("\n", name)
    print(pd.DataFrame(
        scaled_data[name],
        columns=X.columns
    ).head())
# Plot original and scaled distributions
fig, axes = plt.subplots(5, 4, figsize=(14, 12))
# Original distributions
for j, column in enumerate(X.columns):
    axes[0, j].hist(X[column], bins=20)
    axes[0, j].set_title("Original " + column)
# Scaled distributions
for i, (name, values) in enumerate(scaled_data.items()):
    for j, column in enumerate(X.columns):
        axes[i + 1, j].hist(values[:, j], bins=20)
        axes[i + 1, j].set_title(name)
plt.tight_layout()
plt.show()
print("\nScaling Comparison:")
print("StandardScaler: Uses mean and standard deviation.")
print("MinMaxScaler: Scales values between 0 and 1.")
print("RobustScaler: Uses median and interquartile range.")
print("Normalizer: Scales each row to unit length.")

print("\nConclusion:")
print("RobustScaler handles outliers better because it uses")
print("median and interquartile range instead of mean and SD.")
print("It is useful for skewed data containing outliers.")

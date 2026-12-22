# Import required libraries
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif, chi2
from sklearn.preprocessing import MinMaxScaler
# Load dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target
# Apply MinMaxScaler for chi2
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
# Select top 5 features using f_classif
selector1 = SelectKBest(score_func=f_classif, k=5)
selector1.fit(X, y)
# Select top 5 features using chi2
selector2 = SelectKBest(score_func=chi2, k=5)
selector2.fit(X_scaled, y)
# Create feature ranking tables
f_scores = pd.DataFrame({
    "Feature": X.columns,
    "F_Score": selector1.scores_
})
chi_scores = pd.DataFrame({
    "Feature": X.columns,
    "Chi2_Score": selector2.scores_
})
# Sort rankings
f_scores = f_scores.sort_values(
    by="F_Score", ascending=False
)
chi_scores = chi_scores.sort_values(
    by="Chi2_Score", ascending=False
)
# Display top 5 features
print("\nTop 5 Features using f_classif:")
print(f_scores.head(5).to_string(index=False))
print("\nTop 5 Features using chi2:")
print(chi_scores.head(5).to_string(index=False))
# Compare selected features
f_selected = set(f_scores.head(5)["Feature"])
chi_selected = set(chi_scores.head(5)["Feature"])
print("\nCommon Features:")
print(f_selected.intersection(chi_selected))
print("\nFeatures selected only by f_classif:")
print(f_selected - chi_selected)
print("\nFeatures selected only by chi2:")
print(chi_selected - f_selected)
# Explanation
print("\nConclusion:")
print("f_classif uses ANOVA F-statistics to measure")
print("differences between feature means across classes.")
print("chi2 measures the relationship between non-negative")
print("feature values and target classes.")
print("The rankings differ because both methods use")
print("different statistical techniques.")

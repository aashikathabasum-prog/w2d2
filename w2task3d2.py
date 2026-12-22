# Import required libraries
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
# Load dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target
print("Original Dataset:")
print(X.head())
# Apply StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Create Logistic Regression model
model = LogisticRegression(max_iter=5000)
# Apply RFE to select top 5 features
rfe = RFE(
    estimator=model,
    n_features_to_select=5
)
rfe.fit(X_scaled, y)
# Display selected features
selected_features = X.columns[rfe.support_]
print("\nTop 5 Selected Features:")
for feature in selected_features:
    print(feature)
# Display eliminated features
print("\nEliminated Features:")
eliminated_features = X.columns[~rfe.support_]
eliminated_ranks = rfe.ranking_[~rfe.support_]
for feature, rank in zip(eliminated_features, eliminated_ranks):
    print(feature, "- Elimination Rank:", rank)
# Display feature ranking
ranking = pd.DataFrame({
    "Feature": X.columns,
    "Ranking": rfe.ranking_
})
ranking = ranking.sort_values(
    by="Ranking",
    ascending=True
)
print("\nComplete Feature Ranking:")
print(ranking.to_string(index=False))
print("\nConclusion:")
print("RFE selects the five most important features.")
print("It repeatedly removes less important features")
print("based on Logistic Regression coefficients.")
print("Ranking 1 represents selected features.")
print("Higher ranking values represent eliminated features.")
print("Features with higher rankings were eliminated earlier.")

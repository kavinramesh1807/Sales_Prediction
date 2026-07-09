# TASK 5: Sales Prediction Using Python

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Load dataset
df = pd.read_csv("Advertising.csv")

# Rename columns to standard format
df.columns = df.columns.str.lower()

print("First 5 rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nNull Values:")
print(df.isnull().sum())

print("\nDescriptive Statistics:")
print(df.describe())


# Create images folder if not available
import os
if not os.path.exists("images"):
    os.makedirs("images")


# Pairplot
sns.pairplot(df)
plt.savefig("images/pairplot.png")
plt.show()


# Scatter plots
plt.figure(figsize=(6, 4))
sns.scatterplot(x="tv", y="sales", data=df)
plt.title("Sales vs TV Advertising")
plt.savefig("images/sales_vs_tv.png")
plt.show()

plt.figure(figsize=(6, 4))
sns.scatterplot(x="radio", y="sales", data=df)
plt.title("Sales vs Radio Advertising")
plt.savefig("images/sales_vs_radio.png")
plt.show()

plt.figure(figsize=(6, 4))
sns.scatterplot(x="newspaper", y="sales", data=df)
plt.title("Sales vs Newspaper Advertising")
plt.savefig("images/sales_vs_newspaper.png")
plt.show()


# Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix Heatmap")
plt.savefig("images/correlation_heatmap.png")
plt.show()


# Features and target
X = df[["tv", "radio", "newspaper"]]
y = df["sales"]


# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Linear Regression Model
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
linear_predictions = linear_model.predict(X_test)


# Random Forest Regressor Model
rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)


# Evaluation function
def evaluate_model(model_name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print("\n", model_name)
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 3))


evaluate_model("Linear Regression", y_test, linear_predictions)
evaluate_model("Random Forest Regressor", y_test, rf_predictions)


# Residual plot for Random Forest
residuals = y_test - rf_predictions

plt.figure(figsize=(6, 4))
sns.scatterplot(x=rf_predictions, y=residuals)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.title("Residual Plot - Random Forest")
plt.savefig("images/residual_plot.png")
plt.show()


# Feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(importance)


# Linear Regression coefficients
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": linear_model.coef_
})

print("\nLinear Regression Coefficients:")
print(coefficients)


print("\nConclusion:")
print("TV advertising has the highest impact on sales, followed by radio and newspaper.")
print("Increasing TV advertisement spending can strongly improve product sales.")

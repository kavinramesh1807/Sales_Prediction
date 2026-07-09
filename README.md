# Task 5: Sales Prediction Using Python

This project predicts product sales based on advertising spend across different media channels such as TV, Radio, and Newspaper. It uses Python and machine learning regression models to analyze advertising data and estimate future sales.

## Project Objective

The main objective of this project is to build a regression model that can predict sales based on advertising expenditure.

## Technologies Used

- Python
- pandas
- scikit-learn
- matplotlib
- seaborn

## Features

- Data loading and exploration
- Null value checking
- Descriptive statistics
- Pairplot visualization
- Scatter plots for advertising spend vs sales
- Correlation heatmap
- Train-test split
- Linear Regression model
- Random Forest Regressor model
- Model evaluation using MAE, RMSE, and R² Score
- Residual plot for the best model

## Project Structure

```text
Task5_Sales_Prediction/
│
├── data/
│   └── advertising.csv
│
├── images/
│   ├── pairplot.png
│   ├── correlation_heatmap.png
│   ├── tv_vs_sales.png
│   ├── radio_vs_sales.png
│   ├── newspaper_vs_sales.png
│   └── residual_plot.png
│
├── main.py
├── requirements.txt
└── README.md

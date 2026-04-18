
# =========================================
# INT375 PROJECT - DATA SCIENCE TOOLBOX
# =========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import MinMaxScaler

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, mean_absolute_error


# LOAD DATASET 

data = pd.read_csv("C:/Users/VICTUS/Downloads/daily_88101_2022/daily_88101_2022/daily_88101_2022.csv")
print("\nDataset Loaded Successfully")
print(data.head())
print(data.describe())
print(data.info())
print(data.columns)

#Data Cleaning

data = data[["State Name", "County Name", "City Name", "Arithmetic Mean", "AQI"]]

data["Arithmetic Mean"] = data["Arithmetic Mean"].fillna(data["Arithmetic Mean"].mean())
data["AQI"] = data["AQI"].fillna(data["AQI"].mean())

# VISUALIZATION

# Line Plot
# trend of AQI values
plt.figure(figsize=(8,4)) # set figure size
plt.plot(data['AQI'], marker='D', linestyle='-.', color='r')
plt.title('AQI Trend')
plt.xlabel('Index')
plt.ylabel('AQI')
plt.grid()
plt.show()


# Bar Chart
# average AQI for top states
data_original = pd.read_csv("C:/Users/VICTUS/Downloads/daily_88101_2022/daily_88101_2022/daily_88101_2022.csv")
top_states = data_original.groupby('State Name')['AQI'].mean().sort_values(ascending=False).head(10)
plt.figure(figsize=(8,4))
top_states.plot(kind='bar', color='green')
plt.title('Top 10 States by AQI')
plt.xlabel('State')
plt.ylabel('Average AQI')
plt.xticks(rotation=45)
plt.show()


# Histogram
# distribution of AQI
plt.figure(figsize=(8,4))
plt.hist(data['AQI'], bins=20, color='purple', edgecolor='black', alpha=0.9)
plt.title('AQI Distribution')
plt.xlabel('AQI')
plt.ylabel('Frequency')
plt.show()


# Scatter Plot
# relationship between pollution and AQI
plt.figure(figsize=(8,4))
sns.scatterplot(x='Arithmetic Mean', y='AQI', data=data, alpha=0.6)
plt.title('Scatter Plot of Pollution vs AQI')
plt.xlabel('Arithmetic Mean')
plt.ylabel('AQI')
plt.grid()
plt.show()


# Heatmap
num_data = data.select_dtypes(include=[np.number])
corr_matrix = num_data.corr()
plt.figure(figsize=(6,4))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap')
plt.show()


# Box Plot
# AQI distribution (outliers visible)
sns.boxplot(y='AQI', data=data)
plt.title('AQI Box Plot')
plt.ylabel('AQI')
plt.show()


# Pie Chart
# AQI category distribution
data['AQI_Category'] = pd.cut(data['AQI'], bins=[0,50,100,200,500], labels=["Good","Moderate","Unhealthy","Very Unhealthy"])
data['AQI_Category'].value_counts().plot.pie(autopct='%1.2f%%')

plt.title("AQI Category Distribution")
plt.ylabel("")
plt.show()


# Pair Plot
sns.pairplot(data[['Arithmetic Mean','AQI']], diag_kind='kde')
plt.show()


#  EDA
# ====

print("\nSummary:")
print(data.describe())

print("\nCorrelation:")
print(data.select_dtypes(include=[np.number]).corr())

print("\nCovariance:")
print(data.select_dtypes(include=[np.number]).cov())


# Detecting outliers and inliers
numeric_cols = ["Arithmetic Mean", "AQI"]

outliers = []

for col in numeric_cols:
    Q1 = data[col].quantile(0.25)   
    Q3 = data[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers.extend(data[(data[col] < lower_bound) | (data[col] > upper_bound)].index)

print("Outlier indices:", outliers[:10])


# removing outliers
data_clean = data.drop(set(outliers)).copy()

# IMPORTANT FIX
data_clean['AQI_Category'] = pd.cut(data_clean['AQI'], bins=[0,50,100,200,500],labels=["Good","Moderate","Unhealthy","Very Unhealthy"])


# visualization before cleaning
plt.figure(figsize=(6,4))
sns.countplot(x="AQI_Category", data=data)

plt.title("Before Cleaning")
plt.xlabel("AQI Category")
plt.ylabel("Count")
plt.show()


# visualization after cleaning
plt.figure(figsize=(6,4))
sns.countplot(x="AQI_Category", data=data_clean)

plt.title("After Cleaning")
plt.xlabel("AQI Category")
plt.ylabel("Count")
plt.show()
# ======================
# STATISTICS
# ======================

import math
from scipy.stats import norm

alpha = 0.05

# T-test
sample_data = data['AQI']

t_stat, p_value = stats.ttest_1samp(sample_data, 50)

print("\nT-test:")
print(f"T-statistic = {t_stat:.4f}")
print(f"P-value = {p_value:.4f}")


# Z-test
sample_mean = data['AQI'].mean()
population_mean = 50
population_std = data['AQI'].std()
n = len(data)

se = population_std / math.sqrt(n)
z = (sample_mean - population_mean) / se
p_val = 1 - norm.cdf(z)

print("\nZ-test:")
print(f"Z-score = {z:.4f}")
print(f"P-value = {p_val:.4f}")


# ======================
# DISTRIBUTIONS
# ======================
data['AQI_Category'] = pd.cut(data['AQI'], bins=[0,50,100,200,500],labels=["Good","Moderate","Unhealthy","Very Unhealthy"])

# 1. Normal Distribution 

plt.figure(figsize=(8,4))
sns.histplot(data['AQI'], kde=True, color='blue')
plt.title("Normal Distribution of AQI")
plt.xlabel("AQI")
plt.ylabel("Frequency")
plt.grid()
plt.show()



# 2. Binomial Distribution

plt.figure(figsize=(8,4))
sns.histplot(data['AQI_Category'], kde=False, color='green')

plt.title("Binomial-like Distribution of AQI Category")
plt.xlabel("AQI Category")
plt.ylabel("Count")
plt.grid()
plt.show()



# 3. Poisson Distribution 

plt.figure(figsize=(8,4))
sns.histplot(data['Arithmetic Mean'], kde=False, color='red')

plt.title("Poisson-like Distribution of Pollution Levels")
plt.xlabel("Arithmetic Mean")
plt.ylabel("Frequency")
plt.grid()
plt.show()


# ======================
# NORMALIZATION
# ======================

scaler = MinMaxScaler()
data_clean[['Arithmetic Mean', 'AQI']] = scaler.fit_transform(data_clean[['Arithmetic Mean', 'AQI']])

print("\nAfter Normalization:")
print(data_clean.describe())


# MACHINE LEARNING

X = data_clean[['Arithmetic Mean']]
y = data_clean['AQI']

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


# model
model = LinearRegression()
model.fit(X_train, y_train)


# prediction
y_pred = model.predict(X_test)


# Mean Squared Error
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error (MSE): {mse:.4f}")


# R-square
r2 = r2_score(y_test, y_pred)
print(f"R-Square Score: {r2:.4f}")


# Mean Absolute Error
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error (MAE): {mae:.4f}")

# END

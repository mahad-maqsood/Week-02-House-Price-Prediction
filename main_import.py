""" This file contains imported sections from main.ipynb"""
#Libraries
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib

# No pop-up windows 
matplotlib.use("Agg")   

# Dataset 
dataset=pd.read_csv("house_price.csv")
dataset["Price"] = dataset["House_Price"] / 1000000

# Preprocessing
def preprocess(df):   
    #Remove duplicate records
    df = df.drop_duplicates()
    #Remove unusual or invalid values
    invalid_area     = (df["Area"] <= 0) | (df["Area"] > 20000)
    invalid_bedrooms = df["Number_of_Bedrooms"] > 10
    invalid_age      = df["Property_Age"] < 0
    invalid_price    = (df["House_Price"] <= 0) | (df["House_Price"] == 999999999)
    
    invalid_rows = invalid_area | invalid_bedrooms | invalid_age | invalid_price
    df = df[~invalid_rows]
    
    #Handle missing values
    for col in ["Area", "Number_of_Bathrooms", "Property_Age"]:
        df[col] = df[col].fillna(df[col].median())
    
    for col in ["Location", "Parking"]:
        df[col] = df[col].fillna(df[col].mode()[0])
    
    return df

clean_data=preprocess(dataset)

print("Rows before preprocessing:", len(dataset))
print("Rows after preprocessing:", len(clean_data))
print("Missing values left:", clean_data.isnull().sum().sum())

# Categorical columns
categorical_columns = ["Location", "Parking"]

# Encoder
encoder = OneHotEncoder(sparse_output=False)
encoded_data = encoder.fit_transform(clean_data[categorical_columns])
encoded_df = pd.DataFrame(encoded_data,columns=encoder.get_feature_names_out(categorical_columns),
                          index=clean_data.index).astype(int)
DS = clean_data.drop(columns=categorical_columns + ["Price"])
DS = pd.concat([DS, encoded_df], axis=1)
print(DS.head())

# Correlation matrix
correlation_matrix = DS.corr(numeric_only=True)
# Get correlation with target variable
correlation = correlation_matrix["House_Price"].drop("House_Price")
# Select features based on correlation threshold
threshold = 0.10
selected_features = correlation[correlation.abs() >= threshold].index.tolist()

print("Selected Features:")
print(selected_features)

X = DS[selected_features]
y = DS["House_Price"]

# Train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Linear Regression model
LRM = LinearRegression()
LRM.fit(X_train, y_train)
print("Model trained successfully.")

LRMy_pred = LRM.predict(X_test)
print("Model predicted successfully.")
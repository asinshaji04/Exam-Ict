# -*- coding: utf-8 -*-
"""
Task 7: Train and Save the Machine Learning Model
This script loads the Eurovision dataset, preprocesses it, trains a GradientBoostingRegressor model, 
and saves the trained model to disk using joblib.
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder

# Load the dataset
df = pd.read_excel('dataset.xlsx')

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Handle Missing Values in Categorical Columns
df['Artist.gender'] = df['Artist.gender'].fillna('Unknown')
df['Group.Solo'] = df['Group.Solo'].fillna('Unknown')

# Handle Missing Values in Numeric Columns
numeric_cols_with_nan = df.select_dtypes(include=np.number).isnull().sum()
numeric_cols_to_impute = numeric_cols_with_nan[numeric_cols_with_nan > 0].index.tolist()
numeric_cols_to_impute = [col for col in numeric_cols_to_impute if col not in 
                          ['Semi.Final.Number', 'Unnamed: 0', 'Year', 'Place', 'Points', 'Is.Final', 'Song.In.English']]

for col in numeric_cols_to_impute:
    df[col] = df[col].fillna(df[col].mean())

# Define feature columns
feature_columns = ['Year', 'Artist.gender', 'Group.Solo', 'Song.In.English', 'energy', 'danceability', 
                   'acousticness', 'speechiness', 'liveness', 'valence', 'tempo', 'loudness', 
                   'key', 'mode', 'time_signature', 'duration', 'Happiness', 'Song.Quality']

# Prepare features and target
X = df[feature_columns].copy()
y = df['Points'].copy()

print(f"\nFeature matrix shape: {X.shape}")
print(f"Target variable shape: {y.shape}")

# Apply One-Hot Encoding to Categorical Features
X = pd.get_dummies(X, columns=['Artist.gender', 'Group.Solo'], drop_first=True)

print(f"Feature matrix shape after encoding: {X.shape}")

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Train the GradientBoostingRegressor model
print("\nTraining the GradientBoostingRegressor model...")
model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Evaluate the model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Performance:")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.4f}")

# Save the trained model
model_path = 'trained_model.pkl'
joblib.dump(model, model_path)
print(f"\nModel saved successfully to '{model_path}'")

# Save the feature columns names for later use in Flask app
feature_cols_path = 'feature_columns.pkl'
joblib.dump(X.columns.tolist(), feature_cols_path)
print(f"Feature columns saved to '{feature_cols_path}'")

# Save encoder mappings for categorical features
print("\nEncoder mappings for categorical features:")
print("Song.In.English: 0 (No), 1 (Yes)")
print("Artist.gender unique values:", df['Artist.gender'].unique().tolist())
print("Group.Solo unique values:", df['Group.Solo'].unique().tolist())

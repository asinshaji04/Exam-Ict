# -*- coding: utf-8 -*-
"""
Task 9: Flask Application with Backend Prediction Logic
This file implements the Flask backend that loads the trained model, 
processes user input from the form, and returns predictions.
"""

from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

# Initialize Flask application
app = Flask(__name__, template_folder='templates')

# Load the trained model
MODEL_PATH = 'trained_model.pkl'
FEATURES_PATH = 'feature_columns.pkl'

try:
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURES_PATH)
    print("Model and features loaded successfully!")
except FileNotFoundError:
    print(f"Error: Model file not found. Please run train_model.py first.")
    model = None
    feature_columns = None


def preprocess_input(data):
    """
    Preprocess user input data to match the training data format.
    
    Args:
        data (dict): Dictionary containing user input from the form
    
    Returns:
        pd.DataFrame: Preprocessed feature matrix ready for prediction
    """
    # Create input dataframe with default values for all features
    input_df = pd.DataFrame({
        'Year': [2024],
        'Song.In.English': [int(data.get('song_in_english', 1))],
        'energy': [float(data.get('energy', 0.5))],
        'danceability': [float(data.get('danceability', 0.5))],
        'acousticness': [0.5],
        'speechiness': [0.3],
        'liveness': [0.2],
        'valence': [0.5],
        'tempo': [120],
        'loudness': [-5],
        'key': [0],
        'mode': [1],
        'time_signature': [4],
        'duration': [180],
        'Happiness': [0.5],
        'Song.Quality': [0.5],
        'Artist.gender': [data.get('artist_gender', 'Unknown')],
        'Group.Solo': [data.get('group_solo', 'Unknown')]
    })
    
    # Apply one-hot encoding to categorical columns
    input_df = pd.get_dummies(input_df, columns=['Artist.gender', 'Group.Solo'], drop_first=True)
    
    # Ensure all required columns are present (matching training features)
    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    
    # Select only the required features in the correct order
    input_df = input_df[feature_columns]
    
    return input_df


@app.route('/')
def index():
    """
    Render the home page with the user input form.
    """
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Task 9: Backend Prediction Logic
    Receives user input from the form, preprocesses it, and returns the predicted Points value.
    """
    if model is None:
        return jsonify({'error': 'Model not loaded. Please run train_model.py first.'}), 500
    
    try:
        # Get JSON data from the request
        data = request.get_json()
        
        # Validate input
        if not data:
            return jsonify({'error': 'No input data provided'}), 400
        
        # Preprocess the input data
        processed_input = preprocess_input(data)
        
        # Make prediction
        prediction = model.predict(processed_input)[0]
        
        # Round the prediction to 2 decimal places
        prediction = round(prediction, 2)
        
        # Return the prediction as JSON
        return jsonify({
            'success': True,
            'prediction': prediction,
            'message': f'Predicted Eurovision Points: {prediction}'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/health', methods=['GET'])
def health():
    """
    Health check endpoint to verify the API is running.
    """
    return jsonify({'status': 'OK', 'model_loaded': model is not None})


if __name__ == '__main__':
    # Run the Flask application in debug mode
    app.run(debug=True, host='0.0.0.0', port=5000)
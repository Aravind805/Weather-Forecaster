# -----------------------------------------------------------------------------
# Flask Prediction API Server (Multi-Model Ready)
# -----------------------------------------------------------------------------
import os
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf 
from tensorflow.keras.models import load_model
from tensorflow.keras.metrics import MeanSquaredError, MeanAbsoluteError 
import joblib
from datetime import datetime, timedelta
from sklearn.preprocessing import LabelEncoder 

# --- Configuration (MUST MATCH train.py) ---
DATASET_FILENAME = 'india_city_weather.csv'
WINDOW_SIZE = 7      
FORECAST_HORIZON = 7 

# Features used for training (must match the train script exactly)
FEATURES = ['temperature_2m_max', 'temperature_2m_min', 'precipitation_sum']
NUM_FEATURES = len(FEATURES) # 3
NUM_FEATURES_TOTAL = NUM_FEATURES + 1 # 4: Includes city_encoded

# File paths for the saved ML resources
MODEL_LSTM_PATH = 'model_lstm.h5'
MODEL_GRU_PATH = 'model_gru.h5'
SCALER_X_PATH = 'weather_scaler_X.pkl'
SCALER_Y_PATH = 'weather_scaler_Y.pkl'
ENCODER_PATH = 'city_label_encoder.pkl'

# --- Initialization ---
app = Flask(__name__)
CORS(app) 

# Global variables to hold models and data
models = {} 
scaler_X = None
scaler_Y = None
city_encoder = None
df_full = None

def load_resources():
    """Loads BOTH ML models, scalers, encoder, and the full dataset."""
    # CRITICAL FIX: Declare globals at the start of the function
    global models, scaler_X, scaler_Y, city_encoder, df_full 

    try:
        custom_objects = {'mae': MeanAbsoluteError(), 'mse': MeanSquaredError()}
        
        # 1. Load BOTH models (Requires both model files to exist!)
        models['LSTM'] = load_model(MODEL_LSTM_PATH, custom_objects=custom_objects)
        models['GRU'] = load_model(MODEL_GRU_PATH, custom_objects=custom_objects)

        # 2. Load Scalers and Encoder
        scaler_X = joblib.load(SCALER_X_PATH) 
        scaler_Y = joblib.load(SCALER_Y_PATH)
        city_encoder = joblib.load(ENCODER_PATH)

        # 3. Load and Preprocess Dataset
        df_full = pd.read_csv(DATASET_FILENAME, parse_dates=['date'])
        # Add the encoded city column using the loaded encoder
        df_full['city_encoded'] = city_encoder.transform(df_full['city'])
        df_full = df_full.set_index('date').sort_index().loc[~df_full.index.duplicated(keep='first')].dropna()

        print("ML Models (LSTM & GRU), Scalers, and Encoder loaded successfully.")
        return True

    except Exception as e:
        print(f"CRITICAL ERROR loading resources: {e}")
        # Reset globals to indicate failure
        models = {} 
        return False

def generate_forecast_output(prediction_normalized, last_date):
    """Denormalizes the model output (21 values) and structures it."""
    OUTPUT_SIZE = FORECAST_HORIZON * NUM_FEATURES
    
    # CRITICAL FIX for broadcasting error: Ensure the prediction is reshaped
    prediction_2d_for_inverse = prediction_normalized.reshape(1, OUTPUT_SIZE)
    
    # Denormalize the 1x21 prediction using the Y scaler
    prediction_denormalized_2d = scaler_Y.inverse_transform(prediction_2d_for_inverse)
    
    # Reshape the result to the 7x3 matrix
    prediction_denormalized_matrix = prediction_denormalized_2d[0].reshape(FORECAST_HORIZON, NUM_FEATURES)

    # 2. Format the output for the UI
    forecast_output = []
    start_date = last_date + timedelta(days=1)

    for i in range(FORECAST_HORIZON):
        day_date = start_date + timedelta(days=i)
        
        # Extract and convert to standard Python float for JSON
        max_temp_c = float(round(prediction_denormalized_matrix[i, 0], 1))
        min_temp_c = float(round(prediction_denormalized_matrix[i, 1], 1))
        
        # --- FIX FOR NEGATIVE RAIN PROBABILITY ---
        # Clip the precipitation sum at 0.0 to prevent negative probabilities
        precip_sum_mm = max(0.0, prediction_denormalized_matrix[i, 2])
        # --- END FIX ---
        
        # Calculate rain probability (assuming max realistic rainfall is 50mm)
        rain_prob = float(min(100, int(precip_sum_mm / 50 * 100)))

        # Basic condition logic
        condition = 'Sunny'
        if rain_prob > 60:
            condition = 'Rainy'
        elif rain_prob > 30:
            condition = 'Cloudy'
            
        forecast_output.append({
            'date': day_date.strftime('%Y-%m-%d'),
            'minTemp': min_temp_c,
            'maxTemp': max_temp_c,
            'rainProb': rain_prob,
            'condition': condition
        })

    return forecast_output

@app.route('/predict-weather', methods=['POST'])
def predict():
    """Handles the dynamic prediction request."""
    if not models:
        return jsonify({'error': 'ML Models not initialized. Check server logs.'}), 500

    data = request.get_json(silent=True)
    if not data or 'location' not in data or 'model_name' not in data:
        return jsonify({'error': 'Missing location or model_name data in request.'}), 400

    location_raw = data.get('location').strip()
    location = location_raw.capitalize() # Capitalize to match training data format
    model_name = data.get('model_name').upper() # Get 'LSTM' or 'GRU'

    # 1. Model Selection and Validation
    if model_name not in models:
         return jsonify({'error': f"Model '{model_name}' is not a valid option. Use 'LSTM' or 'GRU'."}), 400
    
    current_model = models[model_name]
    
    # 2. City Validation 
    try:
        if location not in city_encoder.classes_:
            return jsonify({'error': f"City '{location_raw}' not recognized. Please use a city present in the training data."}), 400
        city_id = city_encoder.transform([location])[0]
    except Exception:
        return jsonify({'error': f"City '{location_raw}' is invalid or missing from encoder."}), 400


    # 3. Prepare Input Sequence
    try:
        df_city_data = df_full[df_full['city'].str.lower() == location.lower()]
        if len(df_city_data) < WINDOW_SIZE:
             return jsonify({'error': f"Insufficient historical data ({WINDOW_SIZE} days required) for prediction in {location}."}), 500

        base_features_df = df_city_data.iloc[-WINDOW_SIZE:][FEATURES].values
        city_feature_df = df_city_data.iloc[-WINDOW_SIZE:][['city_encoded']].values
        full_input_sequence = np.hstack((base_features_df, city_feature_df))
        last_observed_date = df_city_data.index[-1]

        # Scaling and Reshaping
        # Flatten the 7x4 array into a single row of 28 features (1, 28)
        input_for_scaling = full_input_sequence.flatten().reshape(1, -1)
        input_scaled_flat = scaler_X.transform(input_for_scaling)
        
        # Reshape for LSTM: (Samples, Timesteps, Features) -> (1, 7, 4)
        input_for_model = input_scaled_flat.reshape(1, WINDOW_SIZE, NUM_FEATURES_TOTAL)


    except Exception as e:
        print(f"Prediction Input Error: {e}")
        return jsonify({'error': f"Internal Server Error during input preparation: {e}"}), 500

    # 4. Run the Prediction
    try:
        # Prediction output is a (1, 21) array
        prediction_normalized = current_model.predict(input_for_model)[0]
    except Exception as e:
        print(f"Prediction Execution Error: {e}")
        return jsonify({'error': f"Internal Server Error during model execution: {e}"}), 500


    # 5. Post-process and Return
    try:
        forecast = generate_forecast_output(prediction_normalized, last_observed_date)
        return jsonify({'city': location, 'forecast': forecast, 'model_used': model_name})

    except Exception as e:
        print(f"Prediction Output Error: {e}")
        return jsonify({'error': f"Internal Server Error during prediction output formatting: {e}"}), 500

if __name__ == '__main__':
    # Standard TensorFlow configuration to suppress warnings
    tf.get_logger().setLevel('ERROR')
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    
    # Load resources and start server
    if load_resources():
        print("--- Starting Flask API Server (Multi-Model) ---")
        print(f"Access the API at http://127.0.0.1:5000/predict-weather")
        # Use use_reloader=False to prevent multiple threads trying to load the model
        app.run(debug=True, port=5000, use_reloader=False)
    else:
        print("\nAPI Server startup aborted due to critical resource loading errors.")
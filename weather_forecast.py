# -----------------------------------------------------------------------------
# LSTM & GRU Weather Forecast Model Training Script (Trains Both)
# This script prepares the multi-city data and trains two separate models.
# -----------------------------------------------------------------------------
import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
# Import both LSTM and GRU layers
from tensorflow.keras.layers import LSTM, GRU 

# --- Configuration ---
DATASET_FILENAME = 'india_city_weather.csv'
WINDOW_SIZE = 7       # Use the last 7 days of data as input
FORECAST_HORIZON = 7  # Predict the next 7 days

# Features and Targets
FEATURES = ['temperature_2m_max', 'temperature_2m_min', 'precipitation_sum']
NUM_FEATURES_BASE = len(FEATURES) # 3: MaxT, MinT, Precip
NUM_FEATURES_TOTAL = NUM_FEATURES_BASE + 1 # 4: MaxT, MinT, Precip, City_ID
OUTPUT_SIZE = FORECAST_HORIZON * NUM_FEATURES_BASE # 7 days * 3 targets = 21 outputs

# Output files
MODEL_LSTM_PATH = 'model_lstm.h5'
MODEL_GRU_PATH = 'model_gru.h5'
SCALER_X_PATH = 'weather_scaler_X.pkl'
SCALER_Y_PATH = 'weather_scaler_Y.pkl'
ENCODER_PATH = 'city_label_encoder.pkl'


def prepare_time_series_data():
    """Loads, processes, and scales the data for training."""
    try:
        df = pd.read_csv(DATASET_FILENAME, parse_dates=['date'])
        
        # 1. Encode City Feature
        encoder = LabelEncoder()
        # The LabelEncoder must be fitted on the 'city' column first
        df['city_encoded'] = encoder.fit_transform(df['city'])
        joblib.dump(encoder, ENCODER_PATH)
        print(f"City LabelEncoder fitted on {len(encoder.classes_)} cities and saved.")

        ALL_FEATURES = FEATURES + ['city_encoded']
        df_grouped = df.groupby('city')

        all_X, all_Y = [], []
        
        # 2. Sequence Generation Loop
        for _, df_city in df_grouped:
            # Sort by date and clean data for the city
            df_city = df_city.sort_values(by='date').loc[~df_city['date'].duplicated(keep='first')].dropna(subset=ALL_FEATURES)
            data = df_city[ALL_FEATURES].values.astype(np.float32)

            for i in range(len(data) - WINDOW_SIZE - FORECAST_HORIZON + 1):
                x_sequence = data[i : i + WINDOW_SIZE]
                y_sequence = data[i + WINDOW_SIZE : i + WINDOW_SIZE + FORECAST_HORIZON]
                
                # Targets: only the 3 base features (MaxT, MinT, PrecipSum)
                y_targets = y_sequence[:, :NUM_FEATURES_BASE] 
                
                all_X.append(x_sequence)
                all_Y.append(y_targets.flatten()) # Flatten to 21 elements

        X_sequences = np.array(all_X)
        Y_targets = np.array(all_Y)

        # 3. Scaling (CRITICAL: Scaler must be fitted on the flattened input shape)
        scaler_X = MinMaxScaler()
        X_flat_for_scaling = X_sequences.reshape(X_sequences.shape[0], -1) 
        X_scaled_flat = scaler_X.fit_transform(X_flat_for_scaling)
        X_scaled = X_scaled_flat.reshape(X_sequences.shape)
        joblib.dump(scaler_X, SCALER_X_PATH)
        
        scaler_Y = MinMaxScaler()
        Y_scaled = scaler_Y.fit_transform(Y_targets)
        joblib.dump(scaler_Y, SCALER_Y_PATH)
        
        # 4. Split Data
        X_train, X_val, Y_train, Y_val = train_test_split(X_scaled, Y_scaled, test_size=0.2, shuffle=False)
        
        return X_train, X_val, Y_train, Y_val

    except FileNotFoundError:
        print(f"CRITICAL ERROR: Dataset file '{DATASET_FILENAME}' not found. Ensure it is in the same folder.")
        raise
    except Exception as e:
        print(f"An unexpected error occurred during data preparation: {e}")
        raise


def build_and_train_model(X_train, X_val, Y_train, Y_val, model_type, path):
    """Defines and trains either an LSTM or GRU model."""
    input_shape = (X_train.shape[1], X_train.shape[2]) # Expected: (7, 4)

    if model_type == 'LSTM':
        # Using LSTM layers
        layer1 = LSTM(units=128, input_shape=input_shape, return_sequences=True, activation='tanh')
        layer2 = LSTM(units=64, activation='tanh')
    elif model_type == 'GRU':
        # Using GRU layers
        layer1 = GRU(units=128, input_shape=input_shape, return_sequences=True, activation='tanh')
        layer2 = GRU(units=64, activation='tanh')
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model = tf.keras.Sequential([
        layer1,
        tf.keras.layers.Dropout(0.3),
        layer2,
        tf.keras.layers.Dropout(0.3),
        # Output layer: 21 values (7 days * 3 targets)
        tf.keras.layers.Dense(OUTPUT_SIZE) 
    ])

    model.compile(optimizer='adam', loss='mse', metrics=['mae', 'mse'])
    
    print(f"\n--- Starting {model_type} Model Training ---")
    model.fit(
        X_train, Y_train,
        epochs=5, # Keeping epochs low for speed and testing
        batch_size=32,
        validation_data=(X_val, Y_val),
        verbose=2 
    )

    # Save the trained model
    model.save(path)
    print(f"SUCCESS: Trained {model_type} Model saved as '{path}'.")


def run_training():
    """Orchestrates the training of both models."""
    X_train, X_val, Y_train, Y_val = prepare_time_series_data()
    
    # Train LSTM Model
    build_and_train_model(X_train, X_val, Y_train, Y_val, 'LSTM', MODEL_LSTM_PATH)
    
    # Train GRU Model
    build_and_train_model(X_train, X_val, Y_train, Y_val, 'GRU', MODEL_GRU_PATH)

    print("\n--- Both models trained and saved successfully. ---")


if __name__ == "__main__":
    # Standard TensorFlow configuration to suppress warnings
    tf.get_logger().setLevel('ERROR')
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    try:
        run_training()
    except Exception as e:
        print(f"Execution failed: {e}")
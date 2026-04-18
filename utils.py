import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

def create_features(df):
    """Create features for training"""
    df = df.copy()
    df['temp_lag1'] = df['temperature'].shift(1)
    df['temp_lag7'] = df['temperature'].shift(7)
    df['rolling_avg'] = df['temperature'].rolling(7).mean()
    df['humidity_rolling'] = df['humidity'].rolling(3).mean()
    df.dropna(inplace=True)
    return df

def train_model(df):
    """Train Random Forest model"""
    df = create_features(df)

    features = ['humidity', 'pressure', 'wind_speed', 'temp_lag1', 'temp_lag7', 'rolling_avg']
    target = 'temperature'

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"✅ Model trained! MAE: {mae:.2f}°C, R²: {r2:.3f}")

    joblib.dump(model, 'model.pkl')

    return model, X_test, y_test, y_pred

def predict_weather(model, humidity, pressure, wind_speed, prev_temp):
    """Make prediction"""
    # When only yesterday's temperature is provided, reuse it for both lag features.
    temp_lag1 = prev_temp
    temp_lag7 = prev_temp
    rolling_avg = prev_temp

    features = np.array([[humidity, pressure, wind_speed, temp_lag1, temp_lag7, rolling_avg]])
    prediction = model.predict(features)[0]

    if prediction < 25:
        condition = "🥶 Winter"
        advice = "Bundle up and stay warm"
    elif prediction < 30:
        condition = "🌧️ Rainy"
        advice = "Carry an umbrella and stay dry"
    elif prediction < 35:
        condition = "🍃 Spring"
        advice = "Enjoy the fresh breeze"
    else:
        condition = "☀️ Summer"
        advice = "Stay cool and hydrated"

    return round(prediction, 1), condition, advice

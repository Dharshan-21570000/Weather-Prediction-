import os
import pandas as pd
import numpy as np
from utils import train_model

DATA_PATH = 'data.csv'


def create_sample_data(path=DATA_PATH):
    print("Creating sample weather data...")
    dates = pd.date_range('2023-01-01', '2024-12-31', freq='D')
    temperature = 25 + 10 * np.sin(np.arange(len(dates)) * 2 * np.pi / 365) + np.random.randn(len(dates)) * 2
    humidity = 60 + 20 * np.sin(np.arange(len(dates)) * 2 * np.pi / 180) + np.random.randn(len(dates)) * 5
    pressure = 1013 + np.random.randn(len(dates)) * 5
    wind_speed = 10 + 5 * np.sin(np.arange(len(dates)) * 2 * np.pi / 90) + np.random.randn(len(dates)) * 2

    df = pd.DataFrame({
        'date': dates,
        'temperature': temperature,
        'humidity': np.clip(humidity, 30, 95),
        'pressure': pressure,
        'wind_speed': np.abs(wind_speed)
    })
    df.to_csv(path, index=False)
    print("✅ Sample data created!")
    return df


def load_or_create_data(path=DATA_PATH):
    if not os.path.exists(path):
        return create_sample_data(path)

    df = pd.read_csv(path)
    if len(df) < 15:
        print("Dataset too small for training. Generating a full sample dataset...")
        return create_sample_data(path)
    return df


df = load_or_create_data()

# Train model
model, X_test, y_test, y_pred = train_model(df)
print("\n🎉 Training complete! Run 'streamlit run app.py' to start the app")
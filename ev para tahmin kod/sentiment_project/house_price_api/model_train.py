"""
Train a simple model on the California housing dataset and save it to disk.

Usage:
    python model_train.py

This script will download the dataset (scikit-learn), train a RandomForestRegressor,
and save model.pkl and scaler.pkl into the app folder. If scikit-learn is not available,
the script will print instructions.
"""
import os
import joblib
import numpy as np

APP_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(APP_DIR, "model.pkl")
SCALER_PATH = os.path.join(APP_DIR, "scaler.pkl")

def main():
    try:
        from sklearn.datasets import fetch_california_housing
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        import pandas as pd
    except Exception as e:
        print("scikit-learn or pandas not installed. Install with: pip install -r requirements.txt")
        raise

    # For demonstration we build features similar to what the API expects.
    # We'll use a subset of cali housing features to synthesize area/rooms/etc.
    data = fetch_california_housing(as_frame=True)
    df = data.frame

    # Create synthetic mapping: area_sqm (median_income * 100), bedrooms ~ AveRooms/2, bathrooms ~ AveRooms/4
    df['area_sqm'] = (df['MedInc'] * 100).clip(lower=20)
    df['bedrooms'] = (df['AveRooms'] / 2).clip(lower=1)
    df['bathrooms'] = (df['AveRooms'] / 4).clip(lower=1)
    # location_score: normalize longitude/latitude into 0-10
    lon = (df['Longitude'] - df['Longitude'].min())
    lon = lon / (df['Longitude'].max() - df['Longitude'].min())
    lat = (df['Latitude'] - df['Latitude'].min())
    lat = lat / (df['Latitude'].max() - df['Latitude'].min())
    df['location_score'] = ((lon + lat) / 2 * 10)

    features = ['area_sqm', 'bedrooms', 'bathrooms', 'location_score']
    X = df[features].values
    y = df['MedHouseVal'].values * 100000  # convert to currency-like scale

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train_s, y_train)

    # quick eval
    score = model.score(X_test_s, y_test)
    print(f"Trained RandomForest, R^2 on test set: {score:.3f}")

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    # save metadata (feature order)
    meta = {"features": features}
    joblib.dump(meta, os.path.join(APP_DIR, 'model_meta.pkl'))
    print(f"Saved model to {MODEL_PATH} and scaler to {SCALER_PATH}")


if __name__ == '__main__':
    main()

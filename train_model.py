# train_model.py
import os
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
AGRI_CSV = os.path.join(DATA_DIR, "agri.csv")
MODEL_FILE = os.path.join(DATA_DIR, "yield_model.pkl")

def train_and_save():
    if not os.path.exists(AGRI_CSV):
        raise FileNotFoundError(f"{AGRI_CSV} not found. Put your agri.csv into {DATA_DIR}/")

    print("Loading data:", AGRI_CSV)
    df = pd.read_csv(AGRI_CSV)

    # Expected columns in your CSV (from your example)
    required = ['Crop','Crop_Year','Season','State','Area','Production','Annual_Rainfall','Fertilizer','Pesticide','Yield']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("agri.csv is missing columns: " + ", ".join(missing))

    # Drop rows with missing must-have fields
    df = df.dropna(subset=['Crop','Season','State','Annual_Rainfall','Fertilizer','Pesticide','Area','Yield'])

    # Choose features and target
    # We'll predict Yield (assumed same units as in CSV; e.g. tons per hectare)
    X = df[['Crop','Season','State','Annual_Rainfall','Fertilizer','Pesticide','Area']].copy()
    y = df['Yield'].copy()

    # One-hot encode categorical variables
    X_d = pd.get_dummies(X, columns=['Crop','Season','State'], drop_first=False)

    print("Training model on shape:", X_d.shape)
    X_train, X_test, y_train, y_test = train_test_split(X_d, y, test_size=0.15, random_state=42)

    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # Save model and feature names and crop list
    assets = {
        "model": model,
        "features": list(X_d.columns),
        # Extract crop list from columns that start with 'Crop_'
        "crops": sorted({col.split("Crop_",1)[1] for col in X_d.columns if col.startswith("Crop_")})
    }
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(assets, f)

    print("✅ Model trained and saved to", MODEL_FILE)

if __name__ == "__main__":
    train_and_save()

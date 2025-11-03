from app.utils.model import EnsembleModel
import numpy as np
import pandas as pd
import os

def load_ensemble_model():
    base_path = 'artifacts'
    xgb_model_path = os.path.join(base_path, 'xgb_model.json')
    nn_model_path = os.path.join(base_path, 'nn_model.pth')
    preprocessor_path = os.path.join(base_path, 'preprocessor.joblib')
    weights_path = os.path.join(base_path, 'ensemble_weights.json')
    
    model = EnsembleModel(xgb_model_path, nn_model_path, preprocessor_path, weights_path)
    return model

ensemble_model = load_ensemble_model()

def predict_sepsis(payload):
    patient_data = pd.DataFrame([payload.dict()])
    result = ensemble_model.predict(patient_data)
    sepsis_risk = int(result[0] >= 0.5)
    risk_probability = float(result[0])
    return {
        "sepsis_risk": sepsis_risk,
        "risk_probability": risk_probability
    }
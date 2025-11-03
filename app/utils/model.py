import joblib
import json
from xgboost import XGBClassifier
import torch
import torch.nn as nn

class SepsisModel(nn.Module):
    def __init__(self, input_dim=7):
        super(SepsisModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))
        return x
    
class EnsembleModel:
    def __init__(self, xgb_model_path, nn_model_path, preprocessor_path, weights_path):
        self.xgb_model = XGBClassifier()
        self.xgb_model.load_model(xgb_model_path)
        
        self.nn_model = SepsisModel()
        self.nn_model.load_state_dict(torch.load(nn_model_path))
        self.nn_model.eval()
        
        self.preprocessor = joblib.load(preprocessor_path)
        
        with open(weights_path, 'r') as f:
            weights = json.load(f)
        self.xgb_weight = weights.get("xgb", 0.5)
        self.nn_weight = weights.get("nn", 0.5)
    
    def predict(self, X):
        X_processed = self.preprocessor.transform(X)
        
        xgb_probs = self.xgb_model.predict_proba(X_processed)[:, 1]
        
        X_tensor = torch.tensor(X_processed, dtype=torch.float32)
        with torch.no_grad():
            nn_probs = self.nn_model(X_tensor).numpy().flatten()
        
        final_probs = (self.xgb_weight * xgb_probs) + (self.nn_weight * nn_probs)
        return final_probs
from fastapi import FastAPI, status 
from app.schemas.predict_sepsis import PatientData, PredictionResponse
from app.services.predict_sepsis_service import predict_sepsis

app = FastAPI()

@app.post("/predict", status_code=status.HTTP_200_OK)
async def predict(payload: PatientData):
    results = predict_sepsis(payload)
    return PredictionResponse(
        sepsis_risk=results["sepsis_risk"],
        risk_probability=results["risk_probability"]
    )

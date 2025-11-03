from pydantic import BaseModel

class PatientData(BaseModel):
    heart_rate: int
    respiratory_rate: int
    temperature: float
    wbc_count: float
    lactate_level: float
    age: int
    num_comorbidities: int

class PredictionResponse(BaseModel):
    sepsis_risk: int
    risk_probability: float

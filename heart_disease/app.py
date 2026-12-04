from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# 1. Create the FastAPI application
app = FastAPI(
    title="Heart Disease Prediction API",
    description="API for predicting heart disease using our trained ML model",
    version="1.0"
)

# 2. Load the trained model and preprocessor
saved_data = joblib.load("models/best_heart_model.joblib")

model = saved_data["model"]
preprocessor = saved_data["preprocessor"]

# 3. Define the patient data format
class PatientData(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int


# 4. Home route
@app.get("/")
def home():
    return {"message": "Heart Disease Prediction API is running!"}


# 5. Prediction route
@app.post("/predict")
def predict(patient: PatientData):

    # Convert patient information into a DataFrame
    patient_data = pd.DataFrame([patient.model_dump()])

    # Apply the same preprocessing used during training
    processed_data = pd.DataFrame(
    preprocessor.transform(patient_data),
    columns=saved_data["feature_names"]
)

    # Make prediction
    prediction = int(model.predict(processed_data)[0])

    # Calculate prediction probability
    probability = None

    if hasattr(model, "predict_proba"):
        class_index = list(model.classes_).index(1)
        probability = float(
            model.predict_proba(processed_data)[0][class_index]
        )

    # Return the result as JSON
    return {
        "prediction": prediction,
        "result": (
            "Heart disease detected"
            if prediction == 1
            else "No heart disease detected"
        ),
        "probability": probability
    }

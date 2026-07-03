import json
import os
import joblib
import numpy as np
import pandas as pd
from feature_engineering.feature_engineering import feature_engineering
from preprocessing.preprocessing import preprocess_data

JSON_CONTENT_TYPE = "application/json"
CLASS_NAMES = ["Poor", "Standard", "Good"]

def model_fn(model_dir: str):
    preprocessor = joblib.load(os.path.join(model_dir, "preprocessor.pkl"))
    model = joblib.load(os.path.join(model_dir, "best_model.pkl"))
    return {"preprocessor": preprocessor, "model": model}

def input_fn(request_body, request_content_type: str) -> pd.DataFrame:
    if request_content_type == JSON_CONTENT_TYPE:
        payload = json.loads(request_body)
        instances = payload["instances"]
        return pd.DataFrame(instances)

    raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data: pd.DataFrame, model_dict: dict) -> dict:
    model = model_dict["model"]
    preprocessor = model_dict["preprocessor"]
    input_data = feature_engineering(input_data)
    processed_data = preprocessor.transform(input_data)
    predictions = model.predict(processed_data)
    return {
        "predictions": predictions.tolist(),
        "labels": [CLASS_NAMES[int(i)] for i in predictions]
    }

def output_fn(prediction: dict, accept_content_type: str):
    if accept_content_type == JSON_CONTENT_TYPE:
        return json.dumps(prediction), JSON_CONTENT_TYPE
    raise ValueError(f"Unsupported accept type: {accept_content_type}")
#!/usr/bin/python

#!pip install spacy fastapi

from fastapi import FastAPI, HTTPException
import numpy as np
from utils import *
import os
import uvicorn
from pydantic import BaseModel
import pickle

from utils import *
from dense_neural_class import *

class PredictionRequest(BaseModel):
    image: list

class PredictionResponse(BaseModel):
    digit: int

# create the webapp.
app = FastAPI(title="Image Predicting AI app")

def load_model():
    """Load the pickle model from the current directory"""
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(current_dir, 'model.pkl')
        with open(filepath, 'rb') as file:
            model_loaded = pickle.load(file)
        print("Model loaded successfully")
        return model_loaded
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

model = load_model()

@app.get("/")
async def root():
    """Root endpoint to verify API is running"""
    return {"status": "running", "model_loaded": model is not None}

@app.post("/predict/", response_model=PredictionResponse)
async def predict_image(request: PredictionRequest):
    """Predict digit from image data"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Convert input data to numpy array
        image_array = np.array(request.image).reshape(1, -1)/255.0
        
        # Make prediction
        result = model.predict(image_array)
        if result is None or len(result) == 0:
            raise ValueError("Model returned no prediction")
            
        prediction = int(result[0])
        print(f"Prediction made: {prediction}")
        
        return PredictionResponse(digit=prediction)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__=='__main__':
    print('True')
    uvicorn.run(app, host='127.0.0.1', port=8000)
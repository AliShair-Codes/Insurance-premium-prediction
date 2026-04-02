from fastapi import FastAPI 
from fastapi.responses import JSONResponse
import pandas as pd
from model.predict import predict_output, model, MODEL_VERSION
from schema.user_input import UserInput
from schema.prediction_response import PredictionResponse

app = FastAPI()

# human readable endpoint
@app.get('/')
def home():
    return {'message': 'Insurance premium prediction API'}

# health endpoint helps to tell the aws that you api is live and working
# machine readable endpoint
@app.get('/health')
def health_check():
    return {
        'status': 'OK',
        'version': MODEL_VERSION,
        'model_loaded': model is not None
    }

# we use post method for ML models
@app.post('/predict', response_model=PredictionResponse) #PredictionResponse is schema for output of the api which api return
def predict_premium(data: UserInput):
    user_input = {
        'bmi': data.bmi,  
        'age_group': data.age_group,
        'lifestyle_risk': data.lifestyle_risk,
        'city_tier': data.city_tier,
        'income_lpa': data.income_lpa,
        'occupation': data.occupation
    }

    try:

        prediction = predict_output(user_input)

        return JSONResponse(status_code=200, content={'response': prediction})
    except Exception as e:
        return JSONResponse(status_code=500, content=str(e))
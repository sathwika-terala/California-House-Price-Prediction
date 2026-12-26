import io

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File 
from fastapi.responses import StreamingResponse 
from pydantic import BaseModel, Field 

app=FastAPI() 

model=joblib.load("house_model.joblib") 
features=joblib.load("house_features.joblib")

class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0, description="Median income of the neighbourhood")
    HouseAge : float=Field(gt=0, description="Average Age of the house")
    AveRooms : float=Field(gt=0, description="Average no. of rooms") 
    AveBedrms : float=Field(gt=0, description="Average no. of bedrooms") 
    Population : float=Field(gt=0, description="Population of the block") 
    AveOccup : float=Field(gt=0, description="Average number of people per house") 
    Latitude: float=Field(gt=32,le=42, description="Latitude")
    Longitude: float=Field(gt=-125, le=-114, description="Longitude")

@app.get("/") 
def home():
    return{
        "message":"California House Prediction API" ,
        "Status" : "Running" ,
        "Endpoint":"Send POST request to /predict"
    } 
@app.get("/health")
def health():
    return {
        "status": "Running",
        "Model": 'RandomForestRegressor',
        "Features": features,
        "Average Error":"$32773" 
    }

@app.post("/predict") 
def predict(house:HouseFeatures):
    try:
        input_data=pd.DataFrame([{
            "MedInc": house.MedInc,
            "HouseAge": house.HouseAge,
            "AveRooms": house.AveRooms,
            "AveBedrms": house.AveBedrms,
            "Population": house.Population,
            "AveOccup":house.AveOccup,
            "Latitude":house.Latitude,
            "Longitude":house.Longitude
        }])
        predicted=model.predict(input_data)[0]
        price_usd= predicted*100000

        return {
            "Predicted Price" : f"${price_usd:,.0f}",
            "Fidence Range": f"${price_usd-32773:,.0f} to ${price_usd + 32773:,.0f}"
            } 
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed:{str(e)}"
        )
@app.post("/predict-file")
async def predict_file(file: UploadFile=File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please Upload a CSV file."
        )
    contents=await file.read()
    df=pd.read_csv(io.BytesIO(contents))

    required_columns=[
            "MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup","Latitude","Longitude"]
    missing_columns=[
        col for col in required_columns 
        if col not in df.columns
    ]

    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"Columns are missing {missing_columns}"
        )
    if len(df)==0:
        raise HTTPException(
            status_code=400,
            detail="No records found in your file."
        )
    try:
        predictions=model.predict(df[required_columns])
        df["predicted_price"]=predictions
        df["predicted_price"]=df["predicted_price"].apply(lambda x: f"${x*100000:,.0f}") 
        output=df.to_csv(index=False)
        return StreamingResponse(
            io.StringIO(output),
            media_type="text/csv",
            headers={
                "Content-Disposition":"attachment; filename=predictions.csv"
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail= f"Prediction Failed {str(e)}"
        )


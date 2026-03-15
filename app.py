from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI()
templates = Jinja2Templates(directory="templates")

with open("house_price_model.pkl", "rb") as f:
    model = pickle.load(f)

CALIFORNIA_CITIES = {
    "los angeles": (34.0522, -118.2437),
    "san francisco": (37.7749, -122.4194),
    "san diego": (32.7157, -117.1611),
    "san jose": (37.3382, -121.8863),
    "fresno": (36.7378, -119.7871),
    "sacramento": (38.5816, -121.4944),
    "oakland": (37.8044, -122.2712),
    "bakersfield": (35.3733, -119.0187),
    "anaheim": (33.8366, -117.9143),
    "santa ana": (33.7455, -117.8677),
    "riverside": (33.9806, -117.3755),
    "stockton": (37.9577, -121.2908),
    "irvine": (33.6846, -117.8265),
    "long beach": (33.7701, -118.1937),
    "santa barbara": (34.4208, -119.6982),
    "pasadena": (34.1478, -118.1445),
    "berkeley": (37.8715, -122.2730),
    "modesto": (37.6391, -120.9969),
}

class HouseInput(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

class LocationInput(BaseModel):
    city: str

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/get_location")
async def get_location(data: LocationInput):
    city_lower = data.city.lower().strip()
    if city_lower in CALIFORNIA_CITIES:
        lat, lon = CALIFORNIA_CITIES[city_lower]
        return {
            "success": True,
            "latitude": lat,
            "longitude": lon,
            "address": f"{data.city}, California, United States"
        }
    else:
        return {
            "success": False,
            "message": "City not found! Try: Los Angeles, San Francisco, San Diego, Sacramento"
        }

@app.post("/predict")
async def predict(data: HouseInput):
    RoomsPerPerson = data.AveRooms / data.AveOccup
    BedsPerRoom = data.AveBedrms / data.AveRooms
    PopPerHouse = data.Population / data.AveOccup
    IncomePerRoom = data.MedInc / data.AveRooms

    features = np.array([[
        data.MedInc, data.HouseAge, data.AveRooms,
        data.AveBedrms, data.Population, data.AveOccup,
        data.Latitude, data.Longitude,
        RoomsPerPerson, BedsPerRoom, PopPerHouse, IncomePerRoom
    ]])

    prediction = model.predict(features)[0]
    price = round(prediction * 100000, 2)
    return {"predicted_price": f"${price:,.2f}"}
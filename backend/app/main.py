from fastapi import FastAPI
from pydantic import BaseModel
import torch
import os
from model import MyModel
from utils import preprocess_features

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.getenv("MODEL_PATH", "models/meteor_model.pt")
INPUT_DIM = int(os.getenv("INPUT_DIM", 5))  # ajustar según features reales

model = MyModel(input_dim=INPUT_DIM)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

class PredictRequest(BaseModel):
    features: list[float]

@app.post("/predict")
def predict(req: PredictRequest):
    x = preprocess_features(req.features)  # devuelve tensor con shape (1, input_dim)
    with torch.no_grad():
        out = model(x).cpu().numpy().tolist()
    return {"prediction": out}

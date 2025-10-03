import torch
import numpy as np

def preprocess_features(features):
    # features: lista de floats
    arr = np.array(features, dtype=float).reshape(1, -1)
    # Normalización simple (ajustar según pipeline real)
    # Aquí solo convertimos a tensor float32
    return torch.tensor(arr, dtype=torch.float32)

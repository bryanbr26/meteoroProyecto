import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from model import MyModel
from sklearn.model_selection import train_test_split
import os

DATA_PATH = "data/dataset.csv"  # poned aquí vuestro CSV
MODEL_OUT = "models/meteor_model.pt"
INPUT_DIM = 5  # ajustar a vuestras features reales

def load_data():
    df = pd.read_csv(DATA_PATH)
    # Ejemplo: esperad columnas f1..f5 y label
    X = df[[f"f{i}" for i in range(1, INPUT_DIM+1)]].values
    y = df["label"].values  # 0/1
    return X, y

def train():
    X, y = load_data()
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)

    model = MyModel(input_dim=INPUT_DIM)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, 11):
        model.train()
        epoch_loss = 0
        for xb, yb in train_dl:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch {epoch} loss {epoch_loss/len(train_dl):.4f}")

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), MODEL_OUT)
    print("Modelo guardado en", MODEL_OUT)

if __name__ == "__main__":
    train()

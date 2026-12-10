"""Iris classification with a small PyTorch neural network (CPU only).

Run from this directory (uv installs the dependencies on the first run):
    uv run iris_pytorch.py
"""

from pathlib import Path

import pandas as pd
import torch
from torch import nn

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "iris.csv"
FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]


def main():
    torch.manual_seed(42)  # same results on every run

    # 1. Load the data. Features become floats, species names become 0, 1, 2.
    df = pd.read_csv(DATA_PATH)
    X = torch.tensor(df[FEATURES].values, dtype=torch.float32)
    codes, species = pd.factorize(df["Species"])
    y = torch.tensor(codes, dtype=torch.long)

    # 2. Shuffle (the CSV is sorted by species), then split 80% train / 20% test.
    order = torch.randperm(len(X))
    split = int(0.8 * len(X))
    train_idx, test_idx = order[:split], order[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # 3. Standardize to mean 0, std 1. Use training statistics only, so that
    #    nothing about the test set leaks into training.
    mean, std = X_train.mean(dim=0), X_train.std(dim=0)
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    # 4. Define the model: 4 features -> 16 hidden neurons -> 3 class scores.
    model = nn.Sequential(
        nn.Linear(4, 16),
        nn.ReLU(),
        nn.Linear(16, 3),
    )
    loss_fn = nn.CrossEntropyLoss()  # expects raw scores (applies softmax itself)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # 5. Train. The dataset is tiny, so each step uses the whole training set.
    model.train()
    for epoch in range(1, 101):
        optimizer.zero_grad()                   # clear the previous gradients
        loss = loss_fn(model(X_train), y_train) # forward pass and error
        loss.backward()                         # compute new gradients
        optimizer.step()                        # update the weights
        if epoch % 20 == 0:
            print(f"Epoch {epoch:3d}  loss {loss.item():.4f}")

    # 6. Evaluate on data the model has never seen.
    model.eval()
    with torch.no_grad():  # no gradients needed from here on
        predictions = model(X_test).argmax(dim=1)
    accuracy = (predictions == y_test).float().mean().item()
    print(f"\nTest accuracy: {accuracy:.1%} ({len(y_test)} samples)")

    # 7. Inference on a single flower (these values match the first CSV row, so try
    #    your own too). Scale it the same way as the training data.
    flower = torch.tensor([[5.1, 3.5, 1.4, 0.2]])  # same order as FEATURES
    with torch.no_grad():
        probabilities = torch.softmax(model((flower - mean) / std), dim=1)[0]
    best = probabilities.argmax().item()
    print(f"Prediction: {species[best]} (probability {probabilities[best].item():.1%})")


if __name__ == "__main__":
    main()

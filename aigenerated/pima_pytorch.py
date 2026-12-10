"""Pima diabetes: binary classification with a small PyTorch network (CPU only).

A learning exercise, not a diagnostic tool.

Run from this directory:
    uv run pima_pytorch.py
"""

import copy
from pathlib import Path

import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from torch import nn

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "pima-indians-diabetes.csv"
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def report(name, y_true, probabilities):
    predicted = probabilities >= 0.5
    print(f"\n{name}")
    print(f"  accuracy  {accuracy_score(y_true, predicted):.3f}")
    print(f"  precision {precision_score(y_true, predicted):.3f}  (of those flagged, how many were positive)")
    print(f"  recall    {recall_score(y_true, predicted):.3f}  (of the positives, how many were found)")
    print(f"  ROC AUC   {roc_auc_score(y_true, probabilities):.3f}  (ranking quality: 0.5 random, 1.0 perfect)")
    print(f"  confusion matrix [[TN FP] [FN TP]]: {confusion_matrix(y_true, predicted).tolist()}")


def main():
    torch.manual_seed(42)

    # 1. Load. In these columns a zero is a hidden missing value, so mark it as NaN.
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns="Outcome")
    y = df["Outcome"]
    X[ZERO_MEANS_MISSING] = X[ZERO_MEANS_MISSING].replace(0, float("nan"))

    # 2. Split 60% train / 20% validation / 20% test. "stratify" keeps the same
    #    share of positives in each part.
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)

    # 3. Fill gaps and standardize, using values learned from the training set only.
    medians = X_train.median()
    filled = X_train.fillna(medians)
    mean, std = filled.mean(), filled.std()

    def prepare(frame):
        scaled = (frame.fillna(medians) - mean) / std
        return torch.tensor(scaled.values, dtype=torch.float32)

    def to_target(series):  # shape (n, 1), matching the model's output
        return torch.tensor(series.values, dtype=torch.float32).unsqueeze(1)

    train_x, val_x, test_x = prepare(X_train), prepare(X_val), prepare(X_test)
    train_y, val_y = to_target(y_train), to_target(y_val)

    # 4. Model: 8 features -> 16 hidden neurons -> 1 raw score (a "logit").
    #    Dropout randomly switches off neurons while training to reduce overfitting.
    model = nn.Sequential(
        nn.Linear(8, 16),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(16, 1),
    )
    loss_fn = nn.BCEWithLogitsLoss()  # applies the sigmoid itself
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.01)

    # 5. Train with early stopping: keep the weights that did best on validation,
    #    and stop after 30 epochs without improvement.
    best_loss, best_epoch, best_weights = float("inf"), 0, None
    for epoch in range(1, 501):
        model.train()  # dropout on
        optimizer.zero_grad()
        loss = loss_fn(model(train_x), train_y)
        loss.backward()
        optimizer.step()

        model.eval()  # dropout off
        with torch.no_grad():
            val_loss = loss_fn(model(val_x), val_y).item()

        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
        if epoch % 20 == 0:
            print(f"Epoch {epoch:3d}  train loss {loss.item():.4f}  val loss {val_loss:.4f}")
        if epoch - best_epoch >= 30:
            break

    model.load_state_dict(best_weights)
    print(f"Stopped at epoch {epoch}; using weights from epoch {best_epoch}")

    # 6. Evaluate once on the test set, and compare with simple baselines.
    model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(model(test_x)).squeeze(1).numpy()

    print(f"\nBaseline, always 'negative': accuracy {(y_test == 0).mean():.3f}")
    report("PyTorch network", y_test, probabilities)
    logistic = LogisticRegression().fit(train_x.numpy(), y_train)
    report("Logistic regression", y_test, logistic.predict_proba(test_x.numpy())[:, 1])

    # 7. Inference on one made-up patient. None marks an unknown measurement,
    #    which is filled with the training median like any other gap.
    patient = pd.DataFrame([{
        "Pregnancies": 2, "Glucose": 140, "BloodPressure": 75, "SkinThickness": None,
        "Insulin": None, "BMI": 32.5, "DiabetesPedigreeFunction": 0.45, "Age": 40,
    }], columns=X.columns).astype(float)
    with torch.no_grad():
        probability = torch.sigmoid(model(prepare(patient))).item()
    label = "positive" if probability >= 0.5 else "negative"
    print(f"\nExample patient: {label} (model output {probability:.1%})")


if __name__ == "__main__":
    main()

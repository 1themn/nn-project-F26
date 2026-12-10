from pathlib import Path

import joblib
import pandas as pd
import torch
import torch.nn as nn

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "backend"

preprocessor = joblib.load(ARTIFACT_DIR / "preprocessor.pkl")
weights = torch.load(
    ARTIFACT_DIR / "model.pth", map_location="cpu", weights_only=True
)
hidden1_size, input_size = weights["0.weight"].shape
hidden2_size = weights["2.weight"].shape[0]

feature_count = len(preprocessor.get_feature_names_out())
if feature_count != input_size:
    raise ValueError(
        f"The preprocessor produces {feature_count} features, "
        f"but the checkpoint expects {input_size}."
    )

# Match the layer sizes of the model selected during training.
model = nn.Sequential(
    nn.Linear(input_size, hidden1_size),
    nn.ReLU(),
    nn.Linear(hidden1_size, hidden2_size),
    nn.ReLU(),
    nn.Linear(hidden2_size, 1),
)

model.load_state_dict(weights)
model.eval()


def predict(data):
    df = pd.DataFrame([data])

    processed = preprocessor.transform(df)

    tensor = torch.tensor(processed, dtype=torch.float32)

    with torch.no_grad():
        probability = torch.sigmoid(model(tensor)).item()

    return {
        "prediction": int(probability >= 0.5),
        "probability": probability,
    }

# %%
from pathlib import Path

import joblib
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

DATA_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = DATA_DIR.parent / "backend"

# %%
# Preview the raw CSV to find where the student records begin.
df = pd.read_csv(DATA_DIR / "Student data.csv", header=None)
df.head(30)

# %%
# Skip the leading blank rows and interpret question marks as missing values.
columns = [
    "first_term_gpa", "second_term_gpa", "first_language",
    "funding", "school", "fast_track", "coop",
    "residency", "gender", "prev_education", "age_group",
    "high_school_mark", "math_score", "english_grade",
    "persistence"
]

df = pd.read_csv(
    DATA_DIR / "Student data.csv",
    skiprows=24,
    names=columns,
    na_values="?"
)

df.head()

# %%
# Check the dataset dimensions, column types, and non-null counts.
print(df.shape)
df.info()


# %%
print(df.isnull().sum())

# %%
# Check whether the persistence classes are imbalanced.
print(df["persistence"].value_counts())

df["persistence"].value_counts().plot(kind="bar")
plt.xlabel("Persistence")
plt.ylabel("Number of students")
plt.show()

# %%
df.describe()

# %%
# Separate the persistence label from the input features.
X = df.drop(columns=["persistence"])
y = df["persistence"]

# %%
# Hold out 20% of the data while keeping class proportions similar in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# %%
# Fill missing numeric values in both sets with medians computed from the training set.
numerical_cols = [
    "first_term_gpa",
    "second_term_gpa",
    "high_school_mark",
    "math_score"
]

for col in numerical_cols:
    median = X_train[col].median()

    X_train[col] = X_train[col].fillna(median)
    X_test[col] = X_test[col].fillna(median)

# %%
# Fill missing categorical values using the most common category in each training column.
categorical_cols = [
    col for col in X.columns
    if col not in numerical_cols
]

for col in categorical_cols:
    mode = X_train[col].mode()[0]

    X_train[col] = X_train[col].fillna(mode)
    X_test[col] = X_test[col].fillna(mode)

# %%
# Verify that imputation removed missing values and check both split sizes.
print(X_train.isnull().sum())
print(X_test.isnull().sum())

print(X_train.shape)
print(X_test.shape)

# %%
# One-hot encode categories and align the test columns to the training feature order.
# Set dummy columns for categories absent from the test set to zero.
X_train = pd.get_dummies(
    X_train, columns=categorical_cols, dtype=float
)

X_test = pd.get_dummies(
    X_test, columns=categorical_cols, dtype=float
)

X_test = X_test.reindex(
    columns=X_train.columns, fill_value=0
)

# %%
# Learn the scaling statistics from the training set and reuse them on the test set.
scaler = StandardScaler()

X_train[numerical_cols] = scaler.fit_transform(
    X_train[numerical_cols]
)

X_test[numerical_cols] = scaler.transform(
    X_test[numerical_cols]
)

# %%
# Convert features and labels to float tensors for PyTorch.
# Give labels one column so their shape matches the model's output.
X_train_tensor = torch.tensor(
    X_train.values, dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test.values, dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train.values, dtype=torch.float32
).reshape(-1, 1)

y_test_tensor = torch.tensor(
    y_test.values, dtype=torch.float32
).reshape(-1, 1)

# %%
print(X_train_tensor.shape)
print(X_test_tensor.shape)
print(y_train_tensor.shape)
print(y_test_tensor.shape)

# %%
# Seed PyTorch for repeatable initialization and build a network with two ReLU hidden layers.
# The output layer returns one raw score (logit) per student.
torch.manual_seed(42)

model = nn.Sequential(
    nn.Linear(X_train_tensor.shape[1], 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
)

print(model)

# %%
# Use binary cross-entropy that accepts raw logits and Adam to update model parameters.
criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

# %%
# Check the model's output shape and convert a few logits to probabilities with sigmoid.
logits = model(X_train_tensor)

print(logits.shape)

probabilities = torch.sigmoid(logits)

print(probabilities[:5])

# %%
# Train on the full training set each epoch and record the loss to track learning.
epochs = 100
loss_history = []

model.train()

for epoch in range(epochs):

    # Forward pass
    logits = model(X_train_tensor)

    # Calculate loss
    loss = criterion(logits, y_train_tensor)

    # Backpropagation
    optimizer.zero_grad()
    loss.backward()

    # Update weights and biases
    optimizer.step()

    loss_history.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

# %%
loss_history

# %%
# Plot the loss per epoch to see how it changes during training.
plt.plot(range(1, epochs + 1), loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.show()

# %%
# Measure training accuracy by turning probabilities into labels at a 0.5 threshold.
model.eval()

with torch.no_grad():
    logits = model(X_train_tensor)
    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= 0.5).float()

    accuracy = (predictions == y_train_tensor).float().mean()

print(f"Training Accuracy: {accuracy.item()*100:.2f}%")

# %%
# Evaluate the baseline on the held-out test set with gradients disabled.
model.eval()

with torch.no_grad():
    logits = model(X_test_tensor)
    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= 0.5).float()

    test_loss = criterion(logits, y_test_tensor)
    test_accuracy = (predictions == y_test_tensor).float().mean()

print(f"Testing Loss: {test_loss.item():.4f}")
print(f"Testing Accuracy: {test_accuracy.item()*100:.2f}%")

# %%
# Use the test confusion matrix to see which classes the baseline mixes up.

cm = confusion_matrix(
    y_test_tensor.numpy(),
    predictions.numpy()
)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Persisted", "Persisted"]
).plot()

plt.show()

# %%
# Report precision, recall, F1, and sample counts for each class on the test set.

print(classification_report(
    y_test_tensor.numpy(),
    predictions.numpy()
))

# %%
# Create stratified train, validation, and test splits, and fit preprocessing only on the training split.
# The pipeline fills missing values, scales numeric features, and one-hot encodes categories.

X_raw = df.drop(columns=["persistence"])
y_raw = df["persistence"]

X_tr, X_te, y_tr, y_te = train_test_split(
    X_raw, y_raw, test_size=0.2,
    random_state=42, stratify=y_raw
)

X_tr, X_val, y_tr, y_val = train_test_split(
    X_tr, y_tr, test_size=0.2,
    random_state=42, stratify=y_tr
)

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numerical_cols),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore", sparse_output=False
        ))
    ]), categorical_cols)
])

X_tr = torch.tensor(
    preprocessor.fit_transform(X_tr), dtype=torch.float32
)
X_val = torch.tensor(
    preprocessor.transform(X_val), dtype=torch.float32
)
X_te = torch.tensor(
    preprocessor.transform(X_te), dtype=torch.float32
)

y_tr = torch.tensor(y_tr.values, dtype=torch.float32).reshape(-1, 1)
y_val = torch.tensor(y_val.values, dtype=torch.float32).reshape(-1, 1)
y_te = torch.tensor(y_te.values, dtype=torch.float32).reshape(-1, 1)

# %%
# Each tuple gives the two hidden layer sizes, learning rate, and number of epochs.
configs = [
    (32, 16, 0.001, 100),
    (64, 32, 0.001, 100),
    (32, 16, 0.01, 100),
    (32, 16, 0.001, 200)
]

# %%
# Train a fresh model for each configuration and keep the one with the highest validation macro F1.
# Macro F1 gives both classes equal weight when averaging their F1 scores.

results = []
best_f1 = -1
best_model = None

for h1, h2, lr, epochs in configs:

    torch.manual_seed(42)

    model = nn.Sequential(
        nn.Linear(X_tr.shape[1], h1),
        nn.ReLU(),
        nn.Linear(h1, h2),
        nn.ReLU(),
        nn.Linear(h2, 1)
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()

    for epoch in range(epochs):
        logits = model(X_tr)
        loss = criterion(logits, y_tr)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()

    with torch.no_grad():
        predictions = (torch.sigmoid(model(X_val)) >= 0.5).float()

        accuracy = (predictions == y_val).float().mean().item()

        f1 = f1_score(
            y_val.numpy(),
            predictions.numpy(),
            average="macro"
        )

    results.append([h1, h2, lr, epochs, accuracy, f1])

    if f1 > best_f1:
        best_f1 = f1
        best_model = model

# %%
# Put the validation metrics side by side so the configurations are easy to compare.
results_df = pd.DataFrame(
    results,
    columns=[
        "Hidden 1",
        "Hidden 2",
        "Learning Rate",
        "Epochs",
        "Validation Accuracy",
        "Macro F1"
    ]
)

results_df

# %%
# Evaluate the model selected on validation data using the held-out test split.
best_model.eval()

with torch.no_grad():
    logits = best_model(X_te)
    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= 0.5).float()

    test_loss = criterion(logits, y_te)
    test_accuracy = (predictions == y_te).float().mean()

print(f"Testing Loss: {test_loss.item():.4f}")
print(f"Testing Accuracy: {test_accuracy.item()*100:.2f}%")

print(classification_report(
    y_te.numpy(),
    predictions.numpy()
))

# %%
# Show where the selected model makes mistakes on the test set.
cm = confusion_matrix(
    y_te.numpy(),
    predictions.numpy()
)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Persisted", "Persisted"]
).plot()

plt.show()

# %%
# Compare predicted probabilities and labels with the true labels for five test students.
with torch.no_grad():
    probabilities = torch.sigmoid(best_model(X_te[:5]))
    predictions = (probabilities >= 0.5).float()

for i in range(5):
    print(f"Student {i+1}")
    print(f"Probability: {probabilities[i].item():.4f}")
    print(f"Predicted: {int(predictions[i].item())}")
    print(f"Actual: {int(y_te[i].item())}")
    print()

# %%
# Save the selected model's weights and the fitted preprocessor for reuse.
ARTIFACT_DIR.mkdir(exist_ok=True)
torch.save(best_model.state_dict(), ARTIFACT_DIR / "model.pth")
joblib.dump(preprocessor, ARTIFACT_DIR / "preprocessor.pkl")

# %%
# Apply the fitted preprocessor to one raw student row and compare the prediction with its label.
student = df.drop(columns=["persistence"]).iloc[[0]]

student_processed = preprocessor.transform(student)

student_tensor = torch.tensor(
    student_processed, dtype=torch.float32
)

best_model.eval()

with torch.no_grad():
    probability = torch.sigmoid(best_model(student_tensor))
    prediction = (probability >= 0.5).int()

print("Probability:", probability.item())
print("Prediction:", prediction.item())
print("Actual:", df["persistence"].iloc[0])

# %%


# %%

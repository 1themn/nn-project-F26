# COMP-258 — Student Persistence Prediction

A full-stack intelligent application that predicts first-year student persistence using a PyTorch neural network. This is a four-member group project. All members collaborate on the neural network; GenAI-assisted development is used for the remaining application components, as agreed by the team.

## Current status (December 10, 2026)

**Phase 1 is complete. Phase 2 is in progress.** The trained model has been integrated into FastAPI, and the `POST /predict` endpoint has returned HTTP 200 OK. Resume with SQLite storage and data access endpoints. Do not retrain the model or rebuild the existing API unnecessarily.

## Assignment requirements

- Friendly UI for users and administrators.
- Structured and/or unstructured data access API and appropriate storage.
- REST or GraphQL backend for classification/prediction.
- Appropriate frontend and backend architectural patterns.
- Neural network data analysis, preparation, model building, training, evaluation, parameter tuning and prediction.
- Week 14 demonstration and presentation (maximum 15 minutes including questions).
- Submit `YourGroupNameCOMP258Project.zip` through eCentennial.

The assignment document specifies groups of 5–6; confirm that the four-member group is approved. The software rubric lists storage (5%), API (20%), frontend (15%), data analysis/preparation (10%), model building (10%), training/evaluation/tuning (two 10% entries), and friendliness/presentation (20%). The presentation rubric is 80% team and 20% individual delivery.

## Technology stack

- Python, PyTorch, Pandas, NumPy, scikit-learn, Matplotlib, joblib
- FastAPI, Uvicorn, Pydantic
- SQLite (planned)
- React with Vite (planned)

## Project structure

```text
nn-project-F26/
├── machine_learning/
│   ├── Student data.csv
│   └── model.ipynb
├── backend/
│   ├── model.pth
│   ├── preprocessor.pkl
│   ├── model_service.py
│   ├── test_model.py
│   ├── schemas.py
│   └── main.py
├── frontend/                 # Planned
├── venv/                     # Local environment; do not commit
└── README.md
```

This is the agreed structure, not an independently inspected copy of the team's repository. Keep the saved artifacts beside `model_service.py` because it loads them relative to its own location.

## Phase 1 — Neural network (completed)

### Dataset and input contract

1,437 records, 14 raw input variables and one binary target (`persistence`). The original notebook loaded the CSV with `skiprows=24`, explicit column names and `na_values="?"`. The target is 0 (not persisted) or 1 (persisted). Test support was 60 and 228 respectively.

| JSON field | Type | Valid values / meaning |
|---|---|---|
| first_term_gpa | float | 0–4.5 |
| second_term_gpa | float | 0–4.5 |
| first_language | int | 1 English, 2 French, 3 Other |
| funding | int | 1 Apprentice_PS, 2 GPOG_FT, 3 Intl Offshore, 4 Intl Regular, 5 Intl Transfer, 6 Joint Program Ryerson, 7 Joint Program UTSC, 8 Second Career Program, 9 Work Safety Insurance Board |
| school | int | 1 Advancement, 2 Business, 3 Communications, 4 Community and Health, 5 Hospitality, 6 Engineering, 7 Transportation |
| fast_track | int | 1 Yes, 2 No |
| coop | int | 1 Yes, 2 No |
| residency | int | 1 Domestic, 2 International |
| gender | int | 1 Female, 2 Male, 3 Neutral |
| prev_education | int | 1 High School, 2 Post Secondary |
| age_group | int | 1: 0–18, 2: 19–20, 3: 21–25, 4: 26–30, 5: 31–35, 6: 36–40, 7: 41–50, 8: 51–60, 9: 61–65, 10: 66+ |
| high_school_mark | float | 0–100 |
| math_score | float | 0–50 |
| english_grade | int | 1: Level-130, 2: 131, 3: 140, 4: 141, 5: 150, 6: 151, 7: 160, 8: 161, 9: 170, 10: 171, 11: 180 |

### Preprocessing

- Numerical columns: first_term_gpa, second_term_gpa, high_school_mark, math_score. Median imputation and StandardScaler.
- Remaining ten inputs: most-frequent imputation and OneHotEncoder(handle_unknown="ignore").
- Stratified 80/20 train/test split, random_state=42. For tuning, split the training portion again 80/20 for training/validation (919/230/288 records).
- Fit preprocessing only on the corresponding training subset. The final fitted ColumnTransformer is saved as `preprocessor.pkl`.
- Initial preprocessing produced 41 features; the final pipeline produces **40**. Always use the final saved pipeline and 40-input architecture together.

### Final model

```python
model = nn.Sequential(
    nn.Linear(40, 32), nn.ReLU(),
    nn.Linear(32, 16), nn.ReLU(),
    nn.Linear(16, 1)
)
```

Loss: BCEWithLogitsLoss; optimizer: Adam; learning rate: 0.01; epochs: 100; full-batch training; seed: 42. Apply sigmoid only for inference and threshold at 0.5. `model.pth` contains the state dictionary, not a complete serialized model.

### Hyperparameter tuning results

| Hidden layers | LR | Epochs | Validation accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| 32, 16 | 0.001 | 100 | 84.78% | 0.715054 |
| 64, 32 | 0.001 | 100 | 86.09% | 0.762550 |
| 32, 16 | 0.010 | 100 | 86.52% | 0.767745 |
| 32, 16 | 0.001 | 200 | 85.65% | 0.761882 |

The third configuration was selected by validation Macro F1. It was exported without retraining on the validation subset.

### Final test results

Testing loss: 0.5152; accuracy: 81.25%.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 | 0.57 | 0.38 | 0.46 | 60 |
| 1 | 0.85 | 0.93 | 0.89 | 228 |
| Macro average | 0.71 | 0.65 | 0.67 | 288 |
| Weighted average | 0.79 | 0.81 | 0.80 | 288 |

Original baseline: training accuracy 84.16%, test accuracy approximately 84%, macro F1 0.70. The tuned model performed worse on the test set but was retained because it was selected by validation performance. The test set was inspected during baseline development, so it is not a completely untouched final holdout. Class imbalance and low class-0 recall limit reliability. Second-term GPA means this is not an early-entry prediction model. Use as an educational demonstration, not as the sole basis for decisions about students; probabilities are model estimates, not calibrated guarantees.

## Phase 2 — Backend (current)

### Run the existing backend

From the project root on macOS/Linux:

```bash
source venv/bin/activate
cd backend
python -m uvicorn main:app --reload
```

If setting up on a new computer, create a virtual environment and install dependencies:

```bash
python -m venv venv
source venv/bin/activate
python -m pip install fastapi uvicorn sqlalchemy torch pandas numpy scikit-learn joblib matplotlib
```

Use compatible versions of PyTorch and scikit-learn with the saved artifacts; exact versions were not recorded in this conversation. The existing environment uses Python 3.14. Capture its dependencies with `python -m pip freeze > requirements.txt` from the project root if needed.

Swagger UI: http://127.0.0.1:8000/docs

### Existing files

- `main.py`: FastAPI controller, CORS for `http://localhost:5173`, GET `/`, POST `/predict`.
- `schemas.py`: Pydantic Student schema with all 14 required fields and range validation.
- `model_service.py`: reconstructs the 40-input network, loads weights on CPU and fitted preprocessing pipeline, exposes `predict(data)`.
- `test_model.py`: standalone inference smoke test (`python test_model.py` from backend).

The model service converts a dictionary into a one-row DataFrame, calls `preprocessor.transform`, converts to a float32 tensor, then runs inference with `model.eval()` and `torch.no_grad()`.

### Verified API contract

`POST /predict` with JSON body:

```json
{
  "first_term_gpa": 3.2,
  "second_term_gpa": 3.5,
  "first_language": 1,
  "funding": 2,
  "school": 6,
  "fast_track": 2,
  "coop": 2,
  "residency": 1,
  "gender": 2,
  "prev_education": 1,
  "age_group": 2,
  "high_school_mark": 85,
  "math_score": 40,
  "english_grade": 9
}
```

The standalone model test returned:

```json
{"prediction": 1, "probability": 0.92652827501297}
```

The team subsequently confirmed HTTP 200 OK from the REST endpoint. The exact API response body was not separately supplied. `probability` represents the model's estimated probability of class 1, even when prediction is 0.

### Resolved error

`ModuleNotFoundError: No module named 'machine_learning'` occurred because Uvicorn was launched inside `backend` while `main.py` imported `machine_learning.model_service`. Use `from model_service import predict` with the agreed folder structure and run Uvicorn from `backend`.

## Resume here — Remaining work

Keep the implementation minimal; the following endpoint names and storage design are proposals, not completed work or explicit assignment mandates.

1. **SQLite:** create `database.py` using Python's built-in sqlite3 or SQLAlchemy. Create a predictions table with ID, the 14 input values (individual columns or JSON), predicted class and probability. Save each successful prediction in POST `/predict`. Keep database operations separate from inference and HTTP routing.
2. **Data access API:** add GET `/predictions` to retrieve stored records for the administrator view. Test that POST persists a record and GET returns it. A delete endpoint is optional, not necessary unless required by the instructor.
3. **React frontend:** from the project root initialize the existing empty frontend folder with `npm create vite@latest frontend -- --template react`, then `cd frontend`, `npm install`, `npm run dev`. Create a form with the 14 fields, using dropdown labels mapped to numeric codes and numerical inputs with the documented ranges. POST JSON to `http://127.0.0.1:8000/predict`. Show the predicted class, estimated probability and errors. Use components and a separate API service module.
4. **Administrator UI:** provide a simple view of saved prediction records using GET `/predictions`. The assignment requires administration functionality but does not explicitly specify authentication; a local demo view is the proposed minimum, not a secure production admin system. Use synthetic inputs for demonstration.
5. **Integration:** run both servers, test valid and invalid inputs, check database persistence after restart, and verify the administrator view. If Vite uses a different origin/port, update backend CORS.
6. **Presentation and submission:** prepare slides covering team roles, architecture, AI model, tuning results and a live demo. All four members should understand and explain their work. Keep within 15 minutes including questions. Follow the supplied weekly status report template if required. ZIP the solution with the required naming convention; exclude virtual environments, node_modules and caches.

## Progress checklist

- [x] Data analysis and preparation
- [x] Neural network architecture and training
- [x] Evaluation and hyperparameter tuning
- [x] Model and preprocessing export
- [x] Standalone model inference
- [x] REST prediction endpoint (HTTP 200 confirmed)
- [ ] SQLite database and prediction storage
- [ ] Data access endpoint
- [ ] React prediction form and results
- [ ] Administrator view
- [ ] End-to-end testing
- [ ] Presentation and final submission

## Reference documents

- COMP258F23GroupProject.docx — project requirements and software marking rubric
- Description of Variables.docx — input ranges and category codes
- COMP-258 Project Presentations - Guidelines W2024.docx — presentation rubric
- Status Report.docx — weekly status report template

## Handoff instruction for the next GenAI session

Read this README first. Phase 1 and the FastAPI prediction endpoint are complete. Continue from SQLite storage, one step at a time, using simple code and no unnecessary features. Preserve the existing model, preprocessor, input field names and prediction response contract. Ask the team to run and verify each step before proceeding. All four members are working together on one computer.

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from schemas import Student
from model_service import predict

app = FastAPI(title="Student Persistence API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"]
)

@app.get("/")
def home():
    return {"message": "Student Persistence API"}


@app.post("/predict")
def predict_student(student: Student):
    return predict(student.model_dump())
from backend.model_service import predict

student = {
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

print(predict(student))
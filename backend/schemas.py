from pydantic import BaseModel, Field

class Student(BaseModel):
    first_term_gpa: float = Field(ge=0, le=4.5)
    second_term_gpa: float = Field(ge=0, le=4.5)
    first_language: int = Field(ge=1, le=3)
    funding: int = Field(ge=1, le=9)
    school: int = Field(ge=1, le=7)
    fast_track: int = Field(ge=1, le=2)
    coop: int = Field(ge=1, le=2)
    residency: int = Field(ge=1, le=2)
    gender: int = Field(ge=1, le=3)
    prev_education: int = Field(ge=1, le=2)
    age_group: int = Field(ge=1, le=10)
    high_school_mark: float = Field(ge=0, le=100)
    math_score: float = Field(ge=0, le=50)
    english_grade: int = Field(ge=1, le=11)
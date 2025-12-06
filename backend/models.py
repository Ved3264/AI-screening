from pydantic import BaseModel
from typing import List, Optional

class Answer(BaseModel):
    question_id: int
    answer_text: str

class Submission(BaseModel):
    answers: List[Answer]
    distraction_score: Optional[int] = 10 # Default to 10 (perfect focus) if not provided

class FeedbackCategory(BaseModel):
    category: str
    score: int
    feedback: str

class ReviewResult(BaseModel):
    total_score: int
    categories: List[FeedbackCategory]
    overall_feedback: str

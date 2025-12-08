from pydantic import BaseModel
from typing import List, Optional

class Answer(BaseModel):
    question_id: int
    answer_text: str

class Submission(BaseModel):
    answers: List[Answer]
    distraction_score: Optional[int] = 10 # Default to 10 (perfect focus) if not provided
    total_distraction_time: Optional[int] = 0  # Total time in seconds eyes were not monitored
    total_interview_time: Optional[int] = 0  # Total interview duration in seconds

class FeedbackCategory(BaseModel):
    category: str
    score: int
    feedback: str

class ReviewResult(BaseModel):
    total_score: int
    categories: List[FeedbackCategory]
    overall_feedback: str
    confidence_score: Optional[int] = 7  # Confidence based on response quality (0-10)
    communication_score: Optional[int] = 7  # Communication clarity and effectiveness (0-10)
    eye_monitoring_percentage: Optional[float] = 100.0  # Percentage of time eyes were monitored
    total_distraction_time: Optional[int] = 0  # Total time in seconds eyes were not monitored
    professionalism_rating: Optional[int] = 8  # Overall professionalism (0-10)

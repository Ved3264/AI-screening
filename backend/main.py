from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List
from models import Submission, ReviewResult
from service import get_questions, review_answers

app = FastAPI(title="AI Screening API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "AI Screening API is running"}

@app.get("/questions")
def read_questions():
    return get_questions()

@app.post("/submit", response_model=ReviewResult)
async def submit_answers(submission: Submission):
    try:
        result = await review_answers(submission)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

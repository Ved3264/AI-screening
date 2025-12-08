import os
import json
from typing import List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv
from models import Answer, ReviewResult, FeedbackCategory

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    # Fallback or warning - for now we assume user will provide it
    print("WARNING: GEMINI_API_KEY not found in environment variables.")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0.7
)

# Define the output parser
parser = JsonOutputParser(pydantic_object=ReviewResult)

# Define the prompt template
prompt_template = PromptTemplate(
    template="""
    You are an expert interviewer. Review the following interview answers and provide a score (0-10) and feedback for each category.
    
    Questions and Answers:
    {qa_pairs}
    
    The categories to evaluate are:
    - Background & Experience
    - Technical Knowledge
    - Communication
    - Professionalism (Consider the User Focus Score if provided)

    IMPORTANT: 
    - Scores must be strictly between 0 and 10.
    - If the User Focus Score is low, significantly penalize the 'Professionalism' score and mention it in the feedback.
    - Provide constructive feedback.
    - Also provide separate scores for:
      * confidence_score: How confident and assured the candidate appears (0-10)
      * communication_score: Clarity, articulation, and effectiveness of communication (0-10)
      * professionalism_rating: Overall professional demeanor and behavior (0-10)
    
    {format_instructions}
    """,
    input_variables=["qa_pairs"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt_template | llm | parser

def get_questions():
    with open("data/questions.json", "r") as f:
        return json.load(f)

async def review_answers(submission: Submission) -> ReviewResult:
    questions = get_questions()
    qa_pairs = []
    unanswered_count = 0
    fumbled_questions = []
    
    for ans in submission.answers:
        question = next((q for q in questions if q["id"] == ans.question_id), None)
        if question:
            # Check if answer is '--' (no answer/fumble)
            if ans.answer_text.strip() == '--':
                qa_pairs.append(f"Q: {question['text']}\nA: -- (No answer provided / Fumbled)")
                unanswered_count += 1
                fumbled_questions.append(question['text'])
            else:
                qa_pairs.append(f"Q: {question['text']}\nA: {ans.answer_text}")
    
    qa_text = "\n\n".join(qa_pairs)
    
    # Calculate eye monitoring percentage
    eye_monitoring_percentage = 100.0
    if submission.total_interview_time > 0:
        eye_monitoring_percentage = ((submission.total_interview_time - submission.total_distraction_time) / submission.total_interview_time) * 100
    
    # Add distraction context
    distraction_context = ""
    if submission.distraction_score is not None:
        distraction_context = f"\n\nUser Focus Score (based on eye tracking): {submission.distraction_score}/10. (Lower means frequent distraction/looking away)."
        distraction_context += f"\nEye Monitoring: {eye_monitoring_percentage:.1f}% of the time. Total distraction time: {submission.total_distraction_time} seconds out of {submission.total_interview_time} seconds."
    
    # Add fumble/unanswered context
    if unanswered_count > 0:
        distraction_context += f"\n\n⚠️ IMPORTANT: The candidate did NOT answer {unanswered_count} out of {len(submission.answers)} questions (marked as '--')."
        distraction_context += f"\nUnanswered questions: {', '.join(fumbled_questions)}"
        distraction_context += f"\nThis indicates either: (1) Microphone issues, (2) Nervousness/fumbling, (3) Lack of knowledge, or (4) Unwillingness to answer."
        distraction_context += f"\nPlease factor this heavily into the evaluation, especially for Communication and Professionalism scores."

    try:
        result = chain.invoke({
            "qa_pairs": qa_text + distraction_context
        })
        
        # Recalculate total score to ensure it is 0-10
        categories = result.get("categories", [])
        if categories:
            avg_score = sum(c["score"] for c in categories) / len(categories)
            result["total_score"] = int(round(avg_score))
        
        # Add eye monitoring metrics
        result["eye_monitoring_percentage"] = round(eye_monitoring_percentage, 1)
        result["total_distraction_time"] = submission.total_distraction_time
        
        # Check if all answers are '--'
        all_unanswered = (unanswered_count == len(submission.answers))
        
        # If all answers are unanswered, FORCE all scores to 0 (override AI)
        if all_unanswered:
            result["total_score"] = 0
            result["confidence_score"] = 0
            result["communication_score"] = 0
            result["professionalism_rating"] = 0
            
            # Force all category scores to 0
            if "categories" in result:
                for category in result["categories"]:
                    category["score"] = 0
        else:
            # Only set defaults if AI didn't provide scores AND some answers were given
            if "confidence_score" not in result:
                result["confidence_score"] = 5
            if "communication_score" not in result:
                result["communication_score"] = 5
            if "professionalism_rating" not in result:
                result["professionalism_rating"] = max(0, 10 - (10 - submission.distraction_score))
        
        return ReviewResult(**result)
    except Exception as e:
        print(f"Error invoking Gemini: {e}")
        # Return a mock error result or re-raise
        raise e


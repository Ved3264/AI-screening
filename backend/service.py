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
    - Technical Skills
    - Communication
    - Problem Solving
    - Experience
    - Professionalism (Consider the User Focus Score if provided)

    IMPORTANT: 
    - Scores must be strictly between 0 and 10.
    - If the User Focus Score is low, significantly penalize the 'Professionalism' score and mention it in the feedback.
    - Provide constructive feedback.
    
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
    
    for ans in submission.answers:
        question = next((q for q in questions if q["id"] == ans.question_id), None)
        if question:
            qa_pairs.append(f"Q: {question['text']}\nA: {ans.answer_text}")
    
    qa_text = "\n\n".join(qa_pairs)
    
    # Add distraction context
    distraction_context = ""
    if submission.distraction_score is not None:
        distraction_context = f"\nUser Focus Score (based on eye tracking): {submission.distraction_score}/10. (Lower means frequent distraction/looking away)."

    try:
        # Update prompt with distraction context
        final_prompt = prompt_template.format(
            qa_pairs=qa_pairs, 
            format_instructions=parser.get_format_instructions()
        )
        # We inject the distraction context manually into the string if needed, 
        # but better to add it to the template. 
        # Let's re-invoke with a modified input.
        
        result = chain.invoke({
            "qa_pairs": qa_text + distraction_context
        })
        
        # Recalculate total score to ensure it is 0-10
        categories = result.get("categories", [])
        if categories:
            avg_score = sum(c["score"] for c in categories) / len(categories)
            result["total_score"] = int(round(avg_score))
        
        return ReviewResult(**result)
    except Exception as e:
        print(f"Error invoking Gemini: {e}")
        # Return a mock error result or re-raise
        raise e

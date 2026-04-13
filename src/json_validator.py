"""
JSON validation module using Pydantic to ensure compliance of generated content.
"""

import json
import re
from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field, field_validator


class QuizInfo(BaseModel):
    """Quiz metadata"""
    title: str
    description: str
    total_questions: int


class QuizOptions(BaseModel):
    """Quiz question options"""
    A: str
    B: str
    C: str
    D: str


class QuizQuestion(BaseModel):
    """Individual quiz question"""
    id: int
    type: str
    source: str
    question: str
    options: QuizOptions
    correct_answer: str = Field(..., pattern=r"^[ABCD]$")
    explanation: str
    timestamp: str = Field(..., pattern=r"^\d+s$")

    @field_validator('correct_answer')
    def validate_correct_answer(cls, v):
        if v not in ['A', 'B', 'C', 'D']:
            raise ValueError('correct_answer must be one of A, B, C, or D')
        return v


class QCMQuiz(BaseModel):
    """Complete QCM quiz structure"""
    quiz_info: QuizInfo
    questions: List[QuizQuestion]

    @field_validator('questions')
    def validate_questions(cls, v, info):
        if info.data and 'quiz_info' in info.data and len(v) != info.data['quiz_info'].total_questions:
            # Auto-correct the total_questions to match actual number
            info.data['quiz_info'].total_questions = len(v)
        return v


class VideoMetadata(BaseModel):
    """Video metadata structure"""
    title: str
    content_type: str
    processing_date: str
    topics: List[str]
    keywords: List[str]
    speakers: List[str]
    organizations: List[str]
    dates_mentioned: List[str]
    locations: List[str]
    technical_terms: List[str]
    target_audience: str
    educational_level: str
    language: str
    duration_info: Dict[str, Any]
    resources_mentioned: List[str]


class MetadataWrapper(BaseModel):
    """Wrapper for video metadata"""
    video_metadata: VideoMetadata


def clean_json_string(json_str: str) -> str:
    """
    Clean and preprocess JSON string to improve parsing reliability
    """
    # First try to parse as-is - if it works, don't clean it
    try:
        json.loads(json_str.strip())
        return json_str.strip()  # Already valid, just return trimmed
    except json.JSONDecodeError:
        pass  # Continue with cleaning
    
    # Remove markdown code blocks (```json and ```)
    json_str = re.sub(r'^```json\s*', '', json_str, flags=re.IGNORECASE | re.MULTILINE)
    json_str = re.sub(r'^```\s*$', '', json_str, flags=re.MULTILINE)
    json_str = re.sub(r'```.*?$', '', json_str, flags=re.MULTILINE)
    
    # Remove any text before the first '{'
    start = json_str.find('{')
    if start != -1:
        json_str = json_str[start:]
    
    # Remove any text after the last '}'
    end = json_str.rfind('}')
    if end != -1:
        json_str = json_str[:end + 1]
    
    # Fix common JSON issues
    # Fix trailing commas before closing brackets/braces
    json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)
    
    return json_str.strip()


def validate_and_fix_qcm_json(json_str: str) -> tuple[Dict[str, Any], bool]:
    """
    Validate and attempt to fix QCM JSON structure.
    Returns (parsed_json, is_valid)
    """
    try:
        # First try to clean the JSON string
        cleaned_json = clean_json_string(json_str)
        
        # Parse the JSON
        parsed_json = json.loads(cleaned_json)
        
        # Validate with Pydantic
        validated_quiz = QCMQuiz(**parsed_json)
        
        return validated_quiz.model_dump(), True
        
    except json.JSONDecodeError as e:
        print(f"⚠️ JSON parsing error: {e}")
        return attempt_json_repair(json_str)
        
    except Exception as e:
        print(f"⚠️ Validation error: {e}")
        return attempt_structure_repair(json_str)


def attempt_json_repair(json_str: str) -> tuple[Dict[str, Any], bool]:
    """
    Attempt to repair broken JSON by fixing common issues
    """
    try:
        # More aggressive cleaning
        cleaned = clean_json_string(json_str)
        
        # Try to fix missing quotes on keys
        cleaned = re.sub(r'(\w+):\s*', r'"\1": ', cleaned)
        
        # Try to fix single quotes to double quotes
        cleaned = cleaned.replace("'", '"')
        
        # Try parsing again
        parsed_json = json.loads(cleaned)
        return parsed_json, False  # Repaired but potentially incomplete
        
    except Exception as e:
        print(f"❌ JSON repair failed: {e}")
        raise Exception(f"Unable to repair broken JSON: {e}")


def attempt_structure_repair(json_str: str) -> tuple[Dict[str, Any], bool]:
    """
    Attempt to repair structural issues in the JSON
    """
    try:
        # Parse as basic JSON first
        parsed_json = json.loads(clean_json_string(json_str))
        
        # Create a valid structure if missing fields
        if 'quiz_info' not in parsed_json:
            parsed_json['quiz_info'] = {
                'title': 'Generated Quiz',
                'description': 'Multiple choice quiz based on video content',
                'total_questions': len(parsed_json.get('questions', []))
            }
        
        if 'questions' not in parsed_json:
            parsed_json['questions'] = []
        
        # Fix questions if they exist but are malformed
        fixed_questions = []
        for i, question in enumerate(parsed_json.get('questions', [])):
            fixed_question = fix_question_structure(question, i + 1)
            fixed_questions.append(fixed_question)
        
        parsed_json['questions'] = fixed_questions
        parsed_json['quiz_info']['total_questions'] = len(fixed_questions)
        
        # Validate the repaired structure
        validated_quiz = QCMQuiz(**parsed_json)
        return validated_quiz.model_dump(), False  # Repaired
        
    except Exception as e:
        print(f"❌ Structure repair failed: {e}")
        raise Exception(f"Unable to repair JSON structure: {e}")


def fix_question_structure(question: Dict[str, Any], question_id: int) -> Dict[str, Any]:
    """
    Fix individual question structure to match expected format
    """
    fixed = {
        'id': question.get('id', question_id),
        'type': question.get('type', 'factual'),
        'source': question.get('source', 'audio'),
        'question': question.get('question', f'Question {question_id}'),
        'options': {
            'A': question.get('options', {}).get('A', 'Option A'),
            'B': question.get('options', {}).get('B', 'Option B'),
            'C': question.get('options', {}).get('C', 'Option C'),
            'D': question.get('options', {}).get('D', 'Option D')
        },
        'correct_answer': question.get('correct_answer', 'A'),
        'explanation': question.get('explanation', 'Explanation not provided'),
        'timestamp': question.get('timestamp', '0s')
    }
    
    # Ensure correct_answer is valid
    if fixed['correct_answer'] not in ['A', 'B', 'C', 'D']:
        fixed['correct_answer'] = 'A'
    
    # Ensure timestamp format
    if not re.match(r'^\d+s$', fixed['timestamp']):
        fixed['timestamp'] = '0s'
    
    return fixed




def validate_metadata_json(json_str: str) -> tuple[Dict[str, Any], bool]:
    """
    Validate metadata JSON structure
    """
    try:
        cleaned_json = clean_json_string(json_str)
        parsed_json = json.loads(cleaned_json)
        validated_metadata = MetadataWrapper(**parsed_json)
        return validated_metadata.model_dump(), True
        
    except Exception as e:
        print(f"❌ Metadata validation error: {e}")
        raise Exception(f"Unable to validate metadata JSON: {e}")
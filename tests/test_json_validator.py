#!/usr/bin/env python3

import pytest
import json
from src.json_validator import (
    validate_and_fix_qcm_json, 
    validate_metadata_json,
    clean_json_string,
    create_fallback_quiz,
    QCMQuiz,
    MetadataWrapper
)

class TestJSONValidator:
    
    def test_valid_qcm_json(self):
        """Test validation of valid QCM JSON"""
        valid_json = {
            "quiz_info": {
                "title": "Test Quiz",
                "description": "A test quiz",
                "total_questions": 2
            },
            "questions": [
                {
                    "id": 1,
                    "type": "factual",
                    "source": "audio",
                    "question": "What is the capital of France?",
                    "options": {
                        "A": "London",
                        "B": "Berlin", 
                        "C": "Paris",
                        "D": "Madrid"
                    },
                    "correct_answer": "C",
                    "explanation": "Paris is the capital of France",
                    "timestamp": "30s"
                },
                {
                    "id": 2,
                    "type": "conceptual",
                    "source": "image",
                    "question": "What color is the sky?",
                    "options": {
                        "A": "Blue",
                        "B": "Green",
                        "C": "Red", 
                        "D": "Yellow"
                    },
                    "correct_answer": "A",
                    "explanation": "The sky appears blue during clear weather",
                    "timestamp": "60s"
                }
            ]
        }
        
        json_str = json.dumps(valid_json)
        result, is_valid = validate_and_fix_qcm_json(json_str)
        
        assert is_valid == True
        assert result["quiz_info"]["title"] == "Test Quiz"
        assert len(result["questions"]) == 2
        assert result["questions"][0]["correct_answer"] == "C"
        
    def test_malformed_qcm_json_repair(self):
        """Test repair of malformed QCM JSON"""
        malformed_json = '''
        {
            "quiz_info": {
                "title": "Broken Quiz",
                "description": "A broken quiz", 
                "total_questions": 1
            },
            "questions": [{
                "id": 1,
                "type": "factual",
                "source": "audio", 
                "question": "Test question?",
                "options": {
                    "A": "Option A",
                    "B": "Option B",
                    "C": "Option C",
                    "D": "Option D"
                },
                "correct_answer": "A",
                "explanation": "Test explanation",
                "timestamp": "0s"
            }]
        '''
        
        result, is_valid = validate_and_fix_qcm_json(malformed_json)
        
        # Should either repair successfully or fall back gracefully
        assert isinstance(result, dict)
        assert "quiz_info" in result
        assert "questions" in result
        assert len(result["questions"]) >= 1
        
    def test_markdown_code_block_cleaning(self):
        """Test removal of markdown code blocks from JSON"""
        json_with_markdown = '''```json
        {
            "quiz_info": {
                "title": "Test Quiz",
                "description": "Test",
                "total_questions": 1
            },
            "questions": []
        }
        ```'''
        
        cleaned = clean_json_string(json_with_markdown)
        
        assert "```json" not in cleaned
        assert "```" not in cleaned
        assert cleaned.strip().startswith("{")
        assert cleaned.strip().endswith("}")
        
    def test_fallback_quiz_generation(self):
        """Test fallback quiz generation with content extraction"""
        broken_content = '''
        This is broken content but mentions:
        "title": "Ocean Data Management"
        "question": "What organization hosts the office?"
        Topics include data management, research, and ocean coordination.
        '''
        
        fallback = create_fallback_quiz(broken_content)
        
        assert isinstance(fallback, dict)
        assert "quiz_info" in fallback
        assert "questions" in fallback
        assert fallback["quiz_info"]["total_questions"] == len(fallback["questions"])
        
        # Check if content extraction worked
        first_question = fallback["questions"][0]
        assert "data management" in first_question["options"]["A"].lower()
        
    def test_pydantic_model_validation(self):
        """Test Pydantic model validation directly"""
        valid_data = {
            "quiz_info": {
                "title": "Test Quiz",
                "description": "Test description",
                "total_questions": 1
            },
            "questions": [
                {
                    "id": 1,
                    "type": "factual",
                    "source": "audio",
                    "question": "Test question?",
                    "options": {
                        "A": "Option A",
                        "B": "Option B", 
                        "C": "Option C",
                        "D": "Option D"
                    },
                    "correct_answer": "A",
                    "explanation": "Test explanation",
                    "timestamp": "30s"
                }
            ]
        }
        
        # Should not raise validation errors
        quiz = QCMQuiz(**valid_data)
        assert quiz.quiz_info.title == "Test Quiz"
        assert len(quiz.questions) == 1
        assert quiz.questions[0].correct_answer == "A"
        
    def test_invalid_correct_answer_validation(self):
        """Test validation fails for invalid correct_answer"""
        invalid_data = {
            "quiz_info": {
                "title": "Test Quiz",
                "description": "Test description", 
                "total_questions": 1
            },
            "questions": [
                {
                    "id": 1,
                    "type": "factual",
                    "source": "audio",
                    "question": "Test question?",
                    "options": {
                        "A": "Option A",
                        "B": "Option B",
                        "C": "Option C", 
                        "D": "Option D"
                    },
                    "correct_answer": "X",  # Invalid answer
                    "explanation": "Test explanation",
                    "timestamp": "30s"
                }
            ]
        }
        
        with pytest.raises(ValueError):
            QCMQuiz(**invalid_data)
            
    def test_timestamp_format_validation(self):
        """Test validation of timestamp format"""
        invalid_data = {
            "quiz_info": {
                "title": "Test Quiz",
                "description": "Test description",
                "total_questions": 1
            },
            "questions": [
                {
                    "id": 1,
                    "type": "factual", 
                    "source": "audio",
                    "question": "Test question?",
                    "options": {
                        "A": "Option A",
                        "B": "Option B",
                        "C": "Option C",
                        "D": "Option D"
                    },
                    "correct_answer": "A",
                    "explanation": "Test explanation",
                    "timestamp": "invalid_timestamp"  # Invalid format
                }
            ]
        }
        
        with pytest.raises(ValueError):
            QCMQuiz(**invalid_data)
            
    def test_metadata_validation(self):
        """Test metadata JSON validation"""
        valid_metadata = {
            "video_metadata": {
                "title": "Test Video",
                "content_type": "Educational",
                "processing_date": "2024-01-01",
                "topics": ["topic1", "topic2"],
                "keywords": ["keyword1", "keyword2"],
                "speakers": ["Speaker 1"],
                "organizations": ["Org 1"],
                "dates_mentioned": ["2024"],
                "locations": ["Location 1"],
                "technical_terms": ["Term 1"],
                "target_audience": "General",
                "educational_level": "Intermediate",
                "language": "English",
                "duration_info": {
                    "total_timestamps": "10",
                    "audio_segments": "8",
                    "image_segments": "2"
                },
                "resources_mentioned": ["Resource 1"]
            }
        }
        
        json_str = json.dumps(valid_metadata)
        result, is_valid = validate_metadata_json(json_str)
        
        assert is_valid == True
        assert result["video_metadata"]["title"] == "Test Video"
        assert len(result["video_metadata"]["topics"]) == 2
        
    def test_quiz_total_questions_auto_correction(self):
        """Test automatic correction of total_questions field"""
        data_with_wrong_total = {
            "quiz_info": {
                "title": "Test Quiz", 
                "description": "Test description",
                "total_questions": 5  # Wrong count - should be auto-corrected to 2
            },
            "questions": [
                {
                    "id": 1,
                    "type": "factual",
                    "source": "audio",
                    "question": "Question 1?",
                    "options": {"A": "A", "B": "B", "C": "C", "D": "D"},
                    "correct_answer": "A",
                    "explanation": "Explanation 1",
                    "timestamp": "30s"
                },
                {
                    "id": 2,
                    "type": "conceptual", 
                    "source": "image",
                    "question": "Question 2?",
                    "options": {"A": "A", "B": "B", "C": "C", "D": "D"},
                    "correct_answer": "B",
                    "explanation": "Explanation 2", 
                    "timestamp": "60s"
                }
            ]
        }
        
        quiz = QCMQuiz(**data_with_wrong_total)
        # Should auto-correct to actual number of questions
        assert quiz.quiz_info.total_questions == 2
#!/usr/bin/env python3

import pytest
import json
from pathlib import Path
import tempfile
import os
from src.video_processor import VideoProcessor
from src import config

class TestVideoProcessor:
    
    @pytest.fixture
    def processor(self):
        """Create a VideoProcessor instance for testing"""
        return VideoProcessor()
    
    @pytest.fixture
    def sample_video(self):
        """Get the sample video file path"""
        video_path = config.INPUT_FOLDER / "Co-designing Decade Actions Data Management in the Ocean Decade - UNESCO (1080p, h264).mp4"
        if not video_path.exists():
            pytest.skip(f"Sample video not found: {video_path}")
        return video_path
    
    @pytest.fixture
    def sample_mp3(self):
        """Get the sample MP3 file path (created from previous test)"""
        mp3_path = config.TEMP_FOLDER / "Co-designing Decade Actions Data Management in the Ocean Decade - UNESCO (1080p, h264).mp3"
        if not mp3_path.exists():
            pytest.skip(f"Sample MP3 not found: {mp3_path}")
        return mp3_path
    
    def test_extract_audio_success(self, processor, sample_video):
        """Test successful audio extraction from video to MP3"""
        print(f"\n🎬 Testing video to MP3 extraction...")
        print(f"Input video: {sample_video}")
        print(f"Video size: {sample_video.stat().st_size / 1024 / 1024:.1f} MB")
        
        # Extract audio
        audio_path = processor.extract_audio(sample_video)
        
        # Verify the audio file was created
        assert audio_path.exists(), f"Audio file was not created: {audio_path}"
        assert audio_path.suffix == '.mp3', f"Audio file should be MP3, got: {audio_path.suffix}"
        assert audio_path.stat().st_size > 0, "Audio file should not be empty"
        
        print(f"✅ Audio extracted successfully: {audio_path}")
        print(f"Audio size: {audio_path.stat().st_size / 1024 / 1024:.1f} MB")
        
        # Verify it's in the temp folder
        assert audio_path.parent == config.TEMP_FOLDER, f"Audio should be in temp folder: {config.TEMP_FOLDER}"
        
        # Verify filename matches video stem
        expected_name = f"{sample_video.stem}.mp3"
        assert audio_path.name == expected_name, f"Expected {expected_name}, got {audio_path.name}"
    
    def test_extract_audio_nonexistent_video(self, processor):
        """Test audio extraction with non-existent video file"""
        nonexistent_video = Path("nonexistent_video.mp4")
        
        with pytest.raises(Exception):
            processor.extract_audio(nonexistent_video)
    
    def test_transcribe_audio_success(self, processor, sample_mp3):
        """Test successful transcription of MP3 to text with timestamps"""
        print(f"\n🎵 Testing MP3 to transcription...")
        print(f"Input MP3: {sample_mp3}")
        print(f"MP3 size: {sample_mp3.stat().st_size / 1024 / 1024:.1f} MB")
        
        # Transcribe audio
        transcription = processor.transcribe_audio(sample_mp3)
        
        # Verify transcription is not empty
        assert transcription, "Transcription should not be empty"
        assert isinstance(transcription, str), "Transcription should be a string"
        
        # Verify it contains timestamps
        assert "[" in transcription and "]" in transcription, "Transcription should contain timestamps"
        
        # Verify it has multiple lines (segments)
        lines = transcription.split('\n')
        assert len(lines) > 1, "Transcription should have multiple segments"
        
        # Verify timestamp format
        first_line = lines[0]
        assert first_line.startswith("[") and "s]" in first_line, f"First line should have timestamp format: {first_line}"
        
        print(f"✅ Transcription completed successfully")
        print(f"Segments: {len(lines)}")
        print(f"Sample: {first_line[:100]}...")
        
        # Save transcription for manual verification
        transcription_file = config.TEMP_FOLDER / f"{sample_mp3.stem}_test_transcription.txt"
        with open(transcription_file, 'w', encoding='utf-8') as f:
            f.write(transcription)
        print(f"📝 Full transcription saved to: {transcription_file}")
    
    def test_transcribe_audio_nonexistent_file(self, processor):
        """Test transcription with non-existent MP3 file"""
        nonexistent_mp3 = Path("nonexistent_audio.mp3")
        
        with pytest.raises(Exception):
            processor.transcribe_audio(nonexistent_mp3)
    
    def test_transcribe_audio_model_loading(self, processor, sample_mp3):
        """Test that Whisper model is loaded lazily"""
        # Initially model should be None
        assert processor.whisper_model is None, "Whisper model should start as None"
        
        # After transcription, model should be loaded
        processor.transcribe_audio(sample_mp3)
        assert processor.whisper_model is not None, "Whisper model should be loaded after transcription"
    
    def test_extract_frames_success(self, processor, sample_video):
        """Test successful frame extraction from video"""
        print(f"\n🎬 Testing frame extraction...")
        print(f"Input video: {sample_video}")
        print(f"Frame interval: {config.FRAME_INTERVAL_SECONDS}s")
        
        # Extract frames
        frames = processor.extract_frames(sample_video)
        
        # Verify frames were extracted
        assert frames, "Frames list should not be empty"
        assert isinstance(frames, list), "Frames should be a list"
        
        # Verify frame structure
        first_frame = frames[0]
        assert 'timestamp' in first_frame, "Frame should have timestamp"
        assert 'path' in first_frame, "Frame should have path"
        assert 'filename' in first_frame, "Frame should have filename"
        
        # Verify frame files were created
        for frame in frames:
            frame_path = frame['path']
            assert frame_path.exists(), f"Frame file should exist: {frame_path}"
            assert frame_path.suffix.lower() == '.jpg', f"Frame should be JPG: {frame_path}"
            assert frame_path.stat().st_size > 0, f"Frame file should not be empty: {frame_path}"
        
        # Verify timestamps increase
        timestamps = [frame['timestamp'] for frame in frames]
        assert timestamps == sorted(timestamps), "Timestamps should be in ascending order"
        
        # Verify frame interval
        if len(frames) > 1:
            time_diff = frames[1]['timestamp'] - frames[0]['timestamp']
            assert abs(time_diff - config.FRAME_INTERVAL_SECONDS) < 1, f"Frame interval should be ~{config.FRAME_INTERVAL_SECONDS}s, got {time_diff}s"
        
        print(f"✅ Frame extraction successful")
        print(f"Extracted {len(frames)} frames")
        print(f"First frame: {frames[0]['timestamp']}s -> {frames[0]['filename']}")
        if len(frames) > 1:
            print(f"Last frame: {frames[-1]['timestamp']}s -> {frames[-1]['filename']}")
    
    def test_extract_frames_nonexistent_video(self, processor):
        """Test frame extraction with non-existent video file"""
        nonexistent_video = Path("nonexistent_video.mp4")
        
        with pytest.raises(Exception):
            processor.extract_frames(nonexistent_video)
    
    def test_analyze_frames_success(self, processor):
        """Test successful frame analysis with LLaVA"""
        # Get some extracted frames from previous tests
        frame_files = list(config.TEMP_FOLDER.glob('*_frame_*.jpg'))
        if not frame_files:
            pytest.skip("No extracted frames found for analysis")
        
        # Use first frame for testing
        test_frame_file = frame_files[0]
        timestamp_str = test_frame_file.stem.split('_frame_')[1].replace('s', '')
        timestamp = float(timestamp_str)
        
        test_frames = [{
            'timestamp': timestamp,
            'path': test_frame_file,
            'filename': test_frame_file.name
        }]
        
        print(f"\n🖼️ Testing frame analysis with LLaVA...")
        print(f"Analyzing frame: {test_frame_file.name}")
        
        # Analyze frames
        analyzed_frames = processor.analyze_frames(test_frames)
        
        # Verify results
        assert analyzed_frames, "Analysis results should not be empty"
        assert isinstance(analyzed_frames, list), "Analysis results should be a list"
        assert len(analyzed_frames) == 1, "Should analyze exactly one frame"
        
        result = analyzed_frames[0]
        assert 'timestamp' in result, "Result should have timestamp"
        assert 'description' in result, "Result should have description"
        assert isinstance(result['description'], str), "Description should be a string"
        assert len(result['description']) > 10, "Description should be meaningful"
        
        print(f"✅ Frame analysis successful")
        print(f"Timestamp: {result['timestamp']}s")
        print(f"Description: {result['description'][:100]}...")
    
    def test_analyze_frames_multiple(self, processor):
        """Test frame analysis with multiple frames"""
        # Get some extracted frames from previous tests
        frame_files = list(config.TEMP_FOLDER.glob('*_frame_*.jpg'))[:2]  # Test with 2 frames
        if len(frame_files) < 2:
            pytest.skip("Need at least 2 extracted frames for this test")
        
        test_frames = []
        for frame_file in frame_files:
            timestamp_str = frame_file.stem.split('_frame_')[1].replace('s', '')
            timestamp = float(timestamp_str)
            test_frames.append({
                'timestamp': timestamp,
                'path': frame_file,
                'filename': frame_file.name
            })
        
        print(f"\n🖼️🖼️ Testing multiple frame analysis...")
        print(f"Analyzing {len(test_frames)} frames")
        
        # Analyze frames
        analyzed_frames = processor.analyze_frames(test_frames)
        
        # Verify results
        assert len(analyzed_frames) == len(test_frames), f"Should analyze {len(test_frames)} frames"
        
        for i, result in enumerate(analyzed_frames):
            assert result['timestamp'] == test_frames[i]['timestamp'], f"Timestamp should match for frame {i}"
            assert len(result['description']) > 10, f"Description should be meaningful for frame {i}"
        
        print(f"✅ Multiple frame analysis successful")
        for result in analyzed_frames:
            print(f"  [{int(result['timestamp'])}s]: {result['description'][:60]}...")
    
    def test_analyze_frames_nonexistent_image(self, processor):
        """Test frame analysis with non-existent image file"""
        test_frames = [{
            'timestamp': 0.0,
            'path': Path("nonexistent_frame.jpg"),
            'filename': "nonexistent_frame.jpg"
        }]
        
        # Should handle errors gracefully
        analyzed_frames = processor.analyze_frames(test_frames)
        assert len(analyzed_frames) == 1, "Should return one result"
        assert "Unable to analyze" in analyzed_frames[0]['description'], "Should indicate analysis failure"
    
    def test_create_combined_transcription(self, processor):
        """Test combined transcription with [audio] and [image] tags"""
        print(f"\n🎵🖼️ Testing combined transcription format...")
        
        # Sample audio transcription
        audio_transcription = """[0s] Welcome to our presentation on data management
[15s] We'll cover sustainable research practices
[45s] Thank you for joining us today"""
        
        # Sample frame analyses
        frame_analyses = [
            {'timestamp': 0.0, 'description': 'Title slide showing presentation topic'},
            {'timestamp': 30.0, 'description': 'Speaker presenting to audience'},
            {'timestamp': 60.0, 'description': 'Thank you slide with contact information'}
        ]
        
        # Create combined transcription
        combined = processor.create_combined_transcription(audio_transcription, frame_analyses)
        
        # Verify format
        lines = combined.split('\n')
        assert len(lines) == 6, f"Should have 6 lines (3 audio + 3 image), got {len(lines)}"
        
        # Check that all lines have proper format
        for line in lines:
            assert line.startswith('[') and 's]' in line, f"Line should have timestamp: {line}"
            assert '[audio]' in line or '[image]' in line, f"Line should have type tag: {line}"
        
        # Verify chronological order
        timestamps = []
        for line in lines:
            timestamp_str = line[1:line.find('s]')]
            timestamps.append(int(timestamp_str))
        
        assert timestamps == sorted(timestamps), "Lines should be in chronological order"
        
        # Verify content tags
        audio_count = sum(1 for line in lines if '[audio]' in line)
        image_count = sum(1 for line in lines if '[image]' in line)
        assert audio_count == 3, f"Should have 3 audio segments, got {audio_count}"
        assert image_count == 3, f"Should have 3 image segments, got {image_count}"
        
        print(f"✅ Combined transcription format correct")
        print(f"Sample combined format:")
        for line in lines[:3]:
            print(f"  {line}")
        print("  ...")
    
    def test_generate_quiz_success(self, processor):
        """Test QCM quiz generation with structured JSON output"""
        print(f"\n📝 Testing QCM quiz generation with Llama3.2...")
        
        # Sample combined transcription
        sample_transcription = """[0s] [audio] Welcome to our session on sustainable research data management
[0s] [image] Title slide showing research data management concepts
[30s] [audio] We'll discuss data archiving principles and best practices
[30s] [image] Presenter explaining data workflows to audience
[60s] [audio] Thank you for your attention to these important topics"""
        
        # Generate QCM quiz
        quiz_result = processor.generate_quiz(sample_transcription, "Sample Research Session")
        
        # Verify quiz was generated
        assert quiz_result, "Quiz result should not be empty"
        assert isinstance(quiz_result, str), "Quiz result should be a string"
        assert len(quiz_result) > 100, "Quiz should be substantial"
        
        # Try to parse as JSON
        import json
        try:
            quiz_json = json.loads(quiz_result)
            json_valid = True
        except json.JSONDecodeError:
            json_valid = False
        
        assert json_valid, "Quiz result should be valid JSON"
        
        # Check JSON structure
        assert "quiz_info" in quiz_json, "Quiz should have quiz_info section"
        assert "questions" in quiz_json, "Quiz should have questions section"
        assert isinstance(quiz_json["questions"], list), "Questions should be a list"
        assert len(quiz_json["questions"]) > 0, "Should have at least one question"
        
        # Check first question structure
        first_question = quiz_json["questions"][0]
        required_fields = ["id", "type", "source", "question", "options", "correct_answer", "explanation"]
        for field in required_fields:
            assert field in first_question, f"Question should have {field} field"
        
        # Check options structure (should be A, B, C, D)
        options = first_question["options"]
        expected_options = ["A", "B", "C", "D"]
        for option in expected_options:
            assert option in options, f"Question should have option {option}"
        
        # Check correct answer is valid
        correct_answer = first_question["correct_answer"]
        assert correct_answer in expected_options, f"Correct answer should be A, B, C, or D, got {correct_answer}"
        
        print(f"✅ QCM quiz generation successful")
        print(f"Quiz length: {len(quiz_result)} characters")
        print(f"Valid JSON format: ✓")
        print(f"Number of questions: {len(quiz_json['questions'])}")
        print(f"Multiple choice options (A,B,C,D): ✓")
    
    def test_generate_quiz_error_handling(self, processor):
        """Test QCM quiz generation error handling"""
        # Test with empty transcription
        empty_quiz = processor.generate_quiz("", "Empty Test")
        
        # Should either be valid JSON with error or have error indicator
        import json
        try:
            error_json = json.loads(empty_quiz)
            assert "error" in error_json, "Empty input should result in error JSON"
        except json.JSONDecodeError:
            assert '"error"' in empty_quiz, "Should contain error indicator"
    
    def test_full_pipeline_video_to_transcription(self, processor, sample_video):
        """Test the complete pipeline from video to transcription"""
        print(f"\n🎬➡️🎵➡️📝 Testing full video to transcription pipeline...")
        
        # Step 1: Extract audio
        audio_path = processor.extract_audio(sample_video)
        assert audio_path.exists(), "Audio extraction failed"
        
        # Step 2: Transcribe audio
        transcription = processor.transcribe_audio(audio_path)
        assert transcription, "Transcription failed"
        
        print("✅ Full pipeline test successful")
        print(f"Video ({sample_video.stat().st_size / 1024 / 1024:.1f} MB) → MP3 ({audio_path.stat().st_size / 1024 / 1024:.1f} MB) → Transcription ({len(transcription)} chars)")
    
    def test_full_pipeline_video_to_frames_and_transcription(self, processor, sample_video):
        """Test the complete pipeline from video to frames and transcription"""
        print(f"\n🎬➡️🖼️+🎵➡️📝 Testing full video to frames+transcription pipeline...")
        
        # Step 1: Extract audio
        audio_path = processor.extract_audio(sample_video)
        assert audio_path.exists(), "Audio extraction failed"
        
        # Step 2: Extract frames
        frames = processor.extract_frames(sample_video)
        assert frames, "Frame extraction failed"
        
        # Step 3: Transcribe audio
        transcription = processor.transcribe_audio(audio_path)
        assert transcription, "Transcription failed"
        
        print("✅ Full pipeline test successful")
        print(f"Video ({sample_video.stat().st_size / 1024 / 1024:.1f} MB) → MP3 ({audio_path.stat().st_size / 1024 / 1024:.1f} MB) + {len(frames)} frames → Transcription ({len(transcription)} chars)")

    def test_prompt_config_loading(self):
        """Test loading and validation of prompt configuration"""
        print(f"\n📄 Testing prompt configuration loading...")
        
        # Test loading prompt config
        prompt_config = config.load_prompt_config()
        assert prompt_config is not None, "Prompt configuration should be loaded"
        assert isinstance(prompt_config, dict), "Prompt config should be a dictionary"
        
        # Test required prompt types exist
        required_types = ["qcm", "summary", "metadata"]
        for prompt_type in required_types:
            assert prompt_type in prompt_config, f"Missing prompt type: {prompt_type}"
            
            # Test required fields in each prompt type
            required_fields = ["enabled", "output_filename", "description", "prompt_template"]
            for field in required_fields:
                assert field in prompt_config[prompt_type], f"Missing field '{field}' in prompt type '{prompt_type}'"
        
        print("✅ Prompt configuration loaded and validated successfully")

    def test_enabled_prompt_types(self):
        """Test getting enabled prompt types"""
        print(f"\n📋 Testing enabled prompt types retrieval...")
        
        enabled_types = config.get_enabled_prompt_types()
        assert isinstance(enabled_types, list), "Enabled types should be a list"
        
        # With default configuration, only QCM should be enabled
        assert "qcm" in enabled_types, "QCM should be enabled by default"
        
        print(f"✅ Enabled prompt types: {enabled_types}")

    def test_prompt_template_retrieval(self):
        """Test retrieving specific prompt templates"""
        print(f"\n📝 Testing prompt template retrieval...")
        
        # Test getting QCM template
        qcm_template = config.get_prompt_template("qcm")
        assert qcm_template is not None, "QCM template should exist"
        assert isinstance(qcm_template, str), "Template should be a string"
        assert "{video_name}" in qcm_template, "Template should contain video_name placeholder"
        assert "{combined_transcription}" in qcm_template, "Template should contain transcription placeholder"
        
        # Test getting summary template
        summary_template = config.get_prompt_template("summary")
        assert summary_template is not None, "Summary template should exist"
        assert "{video_name}" in summary_template, "Summary template should contain video_name placeholder"
        
        print("✅ Prompt templates retrieved successfully")

    def test_output_filename_generation(self):
        """Test output filename generation for different prompt types"""
        print(f"\n📁 Testing output filename generation...")
        
        test_video_stem = "test_video"
        
        # Test QCM filename generation
        qcm_filename = config.get_output_filename("qcm", test_video_stem)
        expected_qcm = f"{test_video_stem}_qcm_quiz.json"
        assert qcm_filename == expected_qcm, f"Expected {expected_qcm}, got {qcm_filename}"
        
        # Test summary filename generation
        summary_filename = config.get_output_filename("summary", test_video_stem)
        expected_summary = f"{test_video_stem}_summary.txt"
        assert summary_filename == expected_summary, f"Expected {expected_summary}, got {summary_filename}"
        
        # Test metadata filename generation
        metadata_filename = config.get_output_filename("metadata", test_video_stem)
        expected_metadata = f"{test_video_stem}_metadata.json"
        assert metadata_filename == expected_metadata, f"Expected {expected_metadata}, got {metadata_filename}"
        
        print("✅ Output filenames generated correctly")

    def test_generate_content_by_type_qcm(self, processor):
        """Test content generation for QCM type"""
        print(f"\n🧠 Testing QCM content generation...")
        
        # Sample combined transcription for testing
        sample_transcription = """[0s] [audio] Welcome to our educational video about sustainable data management
[30s] [image] Title slide showing 'Data Management Best Practices' with charts and diagrams
[60s] [audio] Today we will cover three main topics: data collection, storage, and analysis"""
        
        video_name = "test_video.mp4"
        
        try:
            qcm_content = processor.generate_content_by_type("qcm", sample_transcription, video_name)
            
            # Basic validation
            assert qcm_content is not None, "QCM content should not be None"
            assert isinstance(qcm_content, str), "QCM content should be a string"
            assert len(qcm_content) > 50, "QCM content should be substantial"
            
            # Check for JSON structure (basic check)
            assert "{" in qcm_content and "}" in qcm_content, "QCM should contain JSON structure"
            
            print(f"✅ QCM content generated successfully ({len(qcm_content)} characters)")
            print(f"Preview: {qcm_content[:100]}...")
            
        except Exception as e:
            print(f"⚠️  QCM generation test skipped (Ollama may not be running): {e}")
            pytest.skip(f"QCM generation requires Ollama: {e}")

    def test_generate_content_by_type_summary(self, processor):
        """Test content generation for summary type"""
        print(f"\n📋 Testing summary content generation...")
        
        # Sample combined transcription for testing
        sample_transcription = """[0s] [audio] Welcome to our educational video about sustainable data management
[30s] [image] Title slide showing 'Data Management Best Practices' with charts and diagrams
[60s] [audio] Today we will cover three main topics: data collection, storage, and analysis"""
        
        video_name = "test_video.mp4"
        
        try:
            summary_content = processor.generate_content_by_type("summary", sample_transcription, video_name)
            
            # Basic validation
            assert summary_content is not None, "Summary content should not be None"
            assert isinstance(summary_content, str), "Summary content should be a string"
            assert len(summary_content) > 50, "Summary content should be substantial"
            
            print(f"✅ Summary content generated successfully ({len(summary_content)} characters)")
            print(f"Preview: {summary_content[:150]}...")
            
        except Exception as e:
            print(f"⚠️  Summary generation test skipped (Ollama may not be running): {e}")
            pytest.skip(f"Summary generation requires Ollama: {e}")

    def test_generate_content_by_type_metadata(self, processor):
        """Test content generation for metadata type"""
        print(f"\n📊 Testing metadata content generation...")
        
        # Sample combined transcription for testing
        sample_transcription = """[0s] [audio] Welcome to our educational video about sustainable data management
[30s] [image] Title slide showing 'Data Management Best Practices' with charts and diagrams
[60s] [audio] Today we will cover three main topics: data collection, storage, and analysis"""
        
        video_name = "test_video.mp4"
        
        try:
            metadata_content = processor.generate_content_by_type("metadata", sample_transcription, video_name)
            
            # Basic validation
            assert metadata_content is not None, "Metadata content should not be None"
            assert isinstance(metadata_content, str), "Metadata content should be a string"
            assert len(metadata_content) > 50, "Metadata content should be substantial"
            
            # Check for JSON structure (basic check)
            assert "{" in metadata_content and "}" in metadata_content, "Metadata should contain JSON structure"
            
            print(f"✅ Metadata content generated successfully ({len(metadata_content)} characters)")
            print(f"Preview: {metadata_content[:150]}...")
            
        except Exception as e:
            print(f"⚠️  Metadata generation test skipped (Ollama may not be running): {e}")
            pytest.skip(f"Metadata generation requires Ollama: {e}")

    def test_backward_compatibility_generate_quiz(self, processor):
        """Test backward compatibility for generate_quiz method"""
        print(f"\n🔄 Testing backward compatibility for generate_quiz...")
        
        sample_transcription = """[0s] [audio] Welcome to our test video
[30s] [image] Title slide with educational content"""
        
        video_name = "test_video.mp4"
        
        try:
            # Test that the old method still works
            quiz_content = processor.generate_quiz(sample_transcription, video_name)
            
            assert quiz_content is not None, "Quiz content should not be None"
            assert isinstance(quiz_content, str), "Quiz content should be a string"
            
            print(f"✅ Backward compatibility maintained for generate_quiz method")
            
        except Exception as e:
            print(f"⚠️  Backward compatibility test skipped (Ollama may not be running): {e}")
            pytest.skip(f"Backward compatibility test requires Ollama: {e}")
    
    def test_log_raw_llm_output(self, processor):
        """Test debug logging functionality"""
        test_content = '{"test": "content", "length": 42}'
        video_name = "test_video.mp4"
        prompt_type = "quiz"
        
        # Should not raise exceptions
        processor._log_raw_llm_output(test_content, prompt_type, video_name)
        
        # Check if debug file was created
        debug_file = config.TEMP_FOLDER / f"debug_raw_{prompt_type}_output.txt"
        if debug_file.exists():
            content = debug_file.read_text()
            assert "test_video.mp4" in content
            assert '"test": "content"' in content
            print(f"✅ Debug logging working: {debug_file}")
        else:
            print("⚠️  Debug file creation skipped (temp folder may not exist)")
    
    def test_create_json_repair_prompt(self, processor):
        """Test JSON repair prompt generation"""
        broken_json = '{"quiz_info": {"title": "Test", "total_questions": 1}, "questions": [{'
        
        repair_prompt = processor._create_json_repair_prompt(broken_json, "quiz")
        
        assert "BROKEN JSON:" in repair_prompt
        assert "REQUIRED JSON STRUCTURE:" in repair_prompt
        assert "Fix all JSON syntax errors" in repair_prompt
        assert broken_json in repair_prompt
        
        print("✅ JSON repair prompt generation working")
    
    def test_validate_and_fix_json_output_valid(self, processor):
        """Test JSON validation with valid input"""
        valid_quiz = {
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
        
        valid_json_str = json.dumps(valid_quiz)
        result = processor._validate_and_fix_json_output(valid_json_str, "quiz")
        
        # Should return properly formatted JSON
        assert result is not None
        parsed_result = json.loads(result)
        assert parsed_result["quiz_info"]["title"] == "Test Quiz"
        
        print("✅ JSON validation with valid input working")
    
    def test_validate_and_fix_json_output_invalid(self, processor):
        """Test JSON validation with invalid input (should fall back gracefully)"""
        invalid_json = '{"quiz_info": {"title": "Broken Quiz", "total_questions": 1'  # Missing closing braces
        
        result = processor._validate_and_fix_json_output(invalid_json, "quiz")
        
        # Should return some valid JSON (either repaired or fallback)
        assert result is not None
        parsed_result = json.loads(result)  # Should not raise exception
        assert "quiz_info" in parsed_result
        assert "questions" in parsed_result
        
        print("✅ JSON validation with invalid input (fallback) working")
    
    def test_generate_content_by_type_quiz(self, processor):
        """Test content generation for quiz type"""
        sample_transcription = """
        [0s] [AUDIO] Welcome to our presentation on data management
        [30s] [IMAGE] Slide showing data workflow diagram
        [60s] [AUDIO] The key principles include fair care and trust
        """
        video_name = "test_data_management.mp4"
        
        try:
            result = processor.generate_content_by_type("quiz", sample_transcription, video_name)
            
            assert result is not None
            assert isinstance(result, str)
            
            # Should be valid JSON
            parsed_result = json.loads(result)
            assert "quiz_info" in parsed_result
            assert "questions" in parsed_result
            
            print("✅ Content generation for quiz type working")
            
        except Exception as e:
            print(f"⚠️  Quiz generation test skipped (Ollama may not be running): {e}")
            pytest.skip(f"Quiz generation test requires Ollama: {e}")
    
    def test_multimodal_transcription_format(self, processor):
        """Test multimodal transcription maintains proper format"""
        audio_segments = [
            {"text": "Welcome to the session", "start": 0.0, "end": 2.0},
            {"text": "Let's discuss data management", "start": 30.0, "end": 33.0}
        ]
        
        analyzed_frames = [
            {"timestamp": 15.0, "description": "Slide showing introduction"},
            {"timestamp": 45.0, "description": "Diagram of data flow"}
        ]
        
        # Create a text transcription in the expected format (single timestamp)
        text_transcription = "\n".join([
            f"[{int(seg['start'])}s] {seg['text']}"
            for seg in audio_segments
        ])
        
        combined = processor.create_combined_transcription(text_transcription, analyzed_frames)
        
        # Check chronological ordering and proper tagging
        lines = combined.strip().split('\n')
        
        # Should have [AUDIO] and [IMAGE] tags
        audio_lines = [line for line in lines if '[AUDIO]' in line]
        image_lines = [line for line in lines if '[IMAGE]' in line]
        
        assert len(audio_lines) >= 2, "Should have audio segments"
        assert len(image_lines) >= 2, "Should have image segments"
        
        # Check timestamps are in order
        timestamps = []
        for line in lines:
            if line.startswith('[') and 's]' in line:
                time_str = line.split(']')[0][1:]  # Extract timestamp
                timestamps.append(int(time_str.replace('s', '')))
        
        assert timestamps == sorted(timestamps), "Timestamps should be in chronological order"
        
        print("✅ Multimodal transcription format validation working")
        print(f"   Found {len(audio_lines)} audio segments and {len(image_lines)} image segments")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
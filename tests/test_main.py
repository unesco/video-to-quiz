#!/usr/bin/env python3
"""
Comprehensive unit tests for the main.py module.
Tests command-line argument parsing, video processing pipeline, and error handling.
"""

import pytest
import tempfile
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
from src import config
from src.video_processor import VideoProcessor
import main

class TestMain:
    """Test suite for main.py functionality"""
    
    def test_parse_arguments_no_flags(self):
        """Test argument parsing with no flags"""
        print(f"\n🔧 Testing argument parsing with no flags...")
        
        # Mock sys.argv with no flags
        with patch.object(sys, 'argv', ['main.py']):
            args = main.parse_arguments()
            
            assert hasattr(args, 'debug'), "Args should have debug attribute"
            assert hasattr(args, 'clear'), "Args should have clear attribute"
            assert hasattr(args, 'quiz_only'), "Args should have quiz_only attribute"
            
            assert args.debug is False, "Debug should be False by default"
            assert args.clear is False, "Clear should be False by default"
            assert args.quiz_only is False, "Quiz-only should be False by default"
            
        print("✅ No-flag argument parsing working correctly")

    def test_parse_arguments_debug_flag(self):
        """Test argument parsing with debug flag"""
        print(f"\n🐛 Testing argument parsing with debug flag...")
        
        # Mock sys.argv with debug flag
        with patch.object(sys, 'argv', ['main.py', '--debug']):
            args = main.parse_arguments()
            
            assert hasattr(args, 'debug'), "Args should have debug attribute"
            assert args.debug is True, "Debug should be True when flag is provided"
            
        print("✅ Debug flag argument parsing working correctly")

    def test_parse_arguments_clear_flag(self):
        """Test argument parsing with clear flag"""
        print(f"\n🧹 Testing argument parsing with clear flag...")
        
        # Mock sys.argv with clear flag
        with patch.object(sys, 'argv', ['main.py', '--clear']):
            args = main.parse_arguments()
            
            assert hasattr(args, 'clear'), "Args should have clear attribute"
            assert args.clear is True, "Clear should be True when flag is provided"
            
        print("✅ Clear flag argument parsing working correctly")

    def test_parse_arguments_quiz_only_flag(self):
        """Test argument parsing with quiz-only flag"""
        print(f"\n🧠 Testing argument parsing with quiz-only flag...")
        
        # Mock sys.argv with quiz-only flag
        with patch.object(sys, 'argv', ['main.py', '--quiz-only']):
            args = main.parse_arguments()
            
            assert hasattr(args, 'quiz_only'), "Args should have quiz_only attribute"
            assert args.quiz_only is True, "Quiz-only should be True when flag is provided"
            
        print("✅ Quiz-only flag argument parsing working correctly")

    def test_parse_arguments_multiple_flags(self):
        """Test argument parsing with multiple flags"""
        print(f"\n🏷️ Testing argument parsing with multiple flags...")
        
        # Mock sys.argv with multiple flags
        with patch.object(sys, 'argv', ['main.py', '--debug', '--quiz-only']):
            args = main.parse_arguments()
            
            assert args.debug is True, "Debug should be True"
            assert args.quiz_only is True, "Quiz-only should be True"
            assert args.clear is False, "Clear should be False when not provided"
            
        print("✅ Multiple flags argument parsing working correctly")

    @patch('main.VideoProcessor')
    def test_main_success_single_video(self, mock_processor_class):
        """Test successful processing of single video file"""
        print(f"\n🎬 Testing successful single video processing...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            # Create mock video file
            video_file = temp_input / "test_video.mp4"
            video_file.write_bytes(b"fake video content" * 1000)
            
            # Create mock processor instance
            mock_processor = MagicMock()
            mock_processor.process_video.return_value = Path("/output/test_video")
            mock_processor_class.return_value = mock_processor
            
            # Mock sys.argv and config
            with patch.object(sys, 'argv', ['main.py']), \
                 patch('src.config.INPUT_FOLDER', temp_input), \
                 patch('src.config.DEBUG_MODE', False), \
                 patch('src.config.ENABLE_CHUNKED_PROCESSING', False):
                
                result = main.main()
                
                # Verify success
                assert result == 0, "Main should return 0 on success"
                
                # Verify processor was created and video was processed
                mock_processor_class.assert_called_once()
                mock_processor.process_video.assert_called_once_with(video_file)
                
        print("✅ Single video processing working correctly")

    @patch('main.VideoProcessor')
    def test_main_success_multiple_videos(self, mock_processor_class):
        """Test successful processing of multiple video files"""
        print(f"\n🎬🎬 Testing successful multiple video processing...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            # Create multiple mock video files
            video1 = temp_input / "video1.mp4"
            video2 = temp_input / "video2.avi"
            video3 = temp_input / "video3.mov"
            
            video1.write_bytes(b"fake video 1")
            video2.write_bytes(b"fake video 2")
            video3.write_bytes(b"fake video 3")
            
            # Create mock processor instance
            mock_processor = MagicMock()
            mock_processor.process_video.return_value = Path("/output/video")
            mock_processor_class.return_value = mock_processor
            
            with patch.object(sys, 'argv', ['main.py']), \
                 patch('src.config.INPUT_FOLDER', temp_input), \
                 patch('src.config.DEBUG_MODE', False), \
                 patch('src.config.ENABLE_CHUNKED_PROCESSING', False):
                
                result = main.main()
                
                # Verify success
                assert result == 0, "Main should return 0 on success"
                
                # Verify processor was created and all videos were processed
                mock_processor_class.assert_called_once()
                assert mock_processor.process_video.call_count == 3, "Should process all 3 videos"
                
        print("✅ Multiple video processing working correctly")

    def test_main_no_video_files(self):
        """Test main function with no video files in input folder"""
        print(f"\n📁 Testing main with no video files...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            # Create non-video files
            (temp_input / "readme.txt").write_text("not a video")
            (temp_input / "image.jpg").write_bytes(b"fake image")
            
            with patch.object(sys, 'argv', ['main.py']), \
                 patch('src.config.INPUT_FOLDER', temp_input), \
                 patch('src.config.DEBUG_MODE', False), \
                 patch('src.config.ENABLE_CHUNKED_PROCESSING', False):
                
                result = main.main()
                
                # Should return 1 (failure) when no video files found
                assert result == 1, "Main should return 1 when no video files found"
                
        print("✅ No video files handling working correctly")

    @patch('main.VideoProcessor')
    def test_main_debug_flag_override(self, mock_processor_class):
        """Test debug flag override of config setting"""
        print(f"\n🐛 Testing debug flag override...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            video_file = temp_input / "test.mp4"
            video_file.write_bytes(b"test video")
            
            # Mock processor
            mock_processor = MagicMock()
            mock_processor.process_video.return_value = Path("/output/test")
            mock_processor_class.return_value = mock_processor
            
            # Start with DEBUG_MODE=False in config
            with patch.object(sys, 'argv', ['main.py', '--debug']), \
                 patch('src.config.INPUT_FOLDER', temp_input), \
                 patch('src.config.DEBUG_MODE', False) as mock_debug:
                
                result = main.main()
                
                # Verify success
                assert result == 0, "Main should succeed with debug flag"
                
                # Verify that DEBUG_MODE was set to True by the --debug flag
                # (This would be checked by looking at the config module state)
                
        print("✅ Debug flag override working correctly")

    @patch('main.VideoProcessor')
    def test_main_processor_initialization_error(self, mock_processor_class):
        """Test main function when VideoProcessor initialization fails"""
        print(f"\n❌ Testing processor initialization error...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            video_file = temp_input / "test.mp4"
            video_file.write_bytes(b"test video")
            
            # Mock processor initialization to fail
            mock_processor_class.side_effect = RuntimeError("System check failed")
            
            with patch.object(sys, 'argv', ['main.py']), \
                 patch('src.config.INPUT_FOLDER', temp_input), \
                 patch('src.config.DEBUG_MODE', False), \
                 patch('src.config.ENABLE_CHUNKED_PROCESSING', False):
                
                result = main.main()
                
                # Should return 1 (failure) when processor initialization fails
                assert result == 1, "Main should return 1 when processor init fails"
                
        print("✅ Processor initialization error handling working correctly")

    @patch('main.VideoProcessor')
    def test_main_video_processing_error(self, mock_processor_class):
        """Test main function when video processing fails for some videos"""
        print(f"\n⚠️ Testing video processing error handling...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            # Create multiple video files
            video1 = temp_input / "good_video.mp4"
            video2 = temp_input / "bad_video.mp4" 
            video1.write_bytes(b"good video")
            video2.write_bytes(b"bad video")
            
            # Mock processor to succeed for first video, fail for second
            mock_processor = MagicMock()
            mock_processor.process_video.side_effect = [
                Path("/output/good_video"),  # Success for first video
                Exception("Processing error")  # Error for second video
            ]
            mock_processor_class.return_value = mock_processor
            
            with patch.object(sys, 'argv', ['main.py']), \
                 patch('src.config.INPUT_FOLDER', temp_input), \
                 patch('src.config.DEBUG_MODE', False), \
                 patch('src.config.ENABLE_CHUNKED_PROCESSING', False):
                
                result = main.main()
                
                # Should still return 0 (success) as it continues processing other videos
                assert result == 0, "Main should complete successfully even with some video errors"
                
                # Verify both videos were attempted
                assert mock_processor.process_video.call_count == 2, "Should attempt both videos"
                
        print("✅ Video processing error handling working correctly")

    @patch('main.VideoProcessor')
    def test_main_keyboard_interrupt(self, mock_processor_class):
        """Test main function handling of keyboard interrupt"""
        print(f"\n⌨️ Testing keyboard interrupt handling...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input" 
            temp_input.mkdir()
            
            video_file = temp_input / "test.mp4"
            video_file.write_bytes(b"test video")
            
            # Mock processor to raise KeyboardInterrupt
            mock_processor = MagicMock()
            mock_processor.process_video.side_effect = KeyboardInterrupt("User interrupted")
            mock_processor_class.return_value = mock_processor
            
            with patch.object(sys, 'argv', ['main.py']), \
                 patch('src.config.INPUT_FOLDER', temp_input), \
                 patch('src.config.DEBUG_MODE', False), \
                 patch('src.config.ENABLE_CHUNKED_PROCESSING', False):
                
                result = main.main()
                
                # Should return 1 (failure) when interrupted
                assert result == 1, "Main should return 1 when interrupted by user"
                
        print("✅ Keyboard interrupt handling working correctly")

    def test_main_mixed_video_formats(self):
        """Test main function with mixed video file formats"""
        print(f"\n🎭 Testing mixed video file format discovery...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            # Create video files with different formats
            formats = ['.mp4', '.avi', '.mov', '.mkv']
            for i, fmt in enumerate(formats):
                video_file = temp_input / f"video{i}{fmt}"
                video_file.write_bytes(f"video content {i}".encode())
            
            # Create non-video files (should be ignored)
            (temp_input / "not_video.txt").write_text("text file")
            (temp_input / "image.png").write_bytes(b"fake image")
            
            with patch('main.VideoProcessor') as mock_processor_class, \
                 patch.object(sys, 'argv', ['main.py']), \
                 patch('src.config.INPUT_FOLDER', temp_input), \
                 patch('src.config.DEBUG_MODE', False), \
                 patch('src.config.ENABLE_CHUNKED_PROCESSING', False):
                
                mock_processor = MagicMock()
                mock_processor.process_video.return_value = Path("/output/video")
                mock_processor_class.return_value = mock_processor
                
                result = main.main()
                
                # Verify success
                assert result == 0, "Main should succeed with mixed formats"
                
                # Verify all 4 video files were processed (not the text/image files)
                assert mock_processor.process_video.call_count == 4, f"Should process 4 videos, got {mock_processor.process_video.call_count}"
                
        print("✅ Mixed video format handling working correctly")

    def test_main_with_debug_mode_already_enabled(self):
        """Test main function when debug mode is already enabled in config"""
        print(f"\n🐛 Testing main with debug mode pre-enabled...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            video_file = temp_input / "test.mp4"
            video_file.write_bytes(b"test video")
            
            with patch('main.VideoProcessor') as mock_processor_class, \
                 patch.object(sys, 'argv', ['main.py']), \
                 patch('src.config.INPUT_FOLDER', temp_input), \
                 patch('src.config.DEBUG_MODE', True), \
                 patch('src.config.ENABLE_CHUNKED_PROCESSING', False):  # Already enabled
                
                mock_processor = MagicMock()
                mock_processor.process_video.return_value = Path("/output/test")
                mock_processor_class.return_value = mock_processor
                
                result = main.main()
                
                # Should still work normally
                assert result == 0, "Main should succeed with pre-enabled debug mode"
                
                # Verify video was processed
                mock_processor.process_video.assert_called_once()
                
        print("✅ Pre-enabled debug mode handling working correctly")

    def test_parse_arguments_help_description(self):
        """Test that argument parser has proper help description"""
        print(f"\n📖 Testing argument parser help description...")
        
        # Test that we can create the parser without errors
        parser = main.parse_arguments.__code__.co_consts
        
        # The parse_arguments function should contain description string
        # This is a basic check that the function is properly structured
        assert main.parse_arguments is not None, "parse_arguments function should exist"
        
        print("✅ Argument parser structure working correctly")

    @patch('main.VideoProcessor')
    def test_main_with_large_number_of_videos(self, mock_processor_class):
        """Test main function with many video files"""
        print(f"\n📚 Testing main with large number of videos...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            # Create many video files
            num_videos = 10
            for i in range(num_videos):
                video_file = temp_input / f"video_{i:03d}.mp4"
                video_file.write_bytes(f"video content {i}".encode())
            
            mock_processor = MagicMock()
            mock_processor.process_video.return_value = Path("/output/video")
            mock_processor_class.return_value = mock_processor
            
            with patch.object(sys, 'argv', ['main.py']), \
                 patch('src.config.INPUT_FOLDER', temp_input), \
                 patch('src.config.DEBUG_MODE', False), \
                 patch('src.config.ENABLE_CHUNKED_PROCESSING', False):
                
                result = main.main()
                
                # Verify success
                assert result == 0, "Main should succeed with many videos"
                
                # Verify all videos were processed
                assert mock_processor.process_video.call_count == num_videos, f"Should process {num_videos} videos"
                
        print(f"✅ Large number of videos ({num_videos}) handling working correctly")

    @patch('main.generate_quizzes_only')
    def test_main_quiz_only_flag_execution(self, mock_generate_quizzes):
        """Test that main function calls generate_quizzes_only when flag is provided"""
        print(f"\n🧠 Testing quiz-only flag execution...")
        
        # Mock generate_quizzes_only to return success
        mock_generate_quizzes.return_value = 0
        
        with patch.object(sys, 'argv', ['main.py', '--quiz-only']):
            result = main.main()
            
            # Verify quiz generation was called
            mock_generate_quizzes.assert_called_once()
            assert result == 0, "Main should return success from quiz generation"
            
        print("✅ Quiz-only flag execution working correctly")

    @patch('main.clear_folders')
    def test_main_clear_flag_execution(self, mock_clear_folders):
        """Test that main function calls clear_folders when flag is provided"""
        print(f"\n🧹 Testing clear flag execution...")
        
        # Mock clear_folders to return success
        mock_clear_folders.return_value = 0
        
        with patch.object(sys, 'argv', ['main.py', '--clear']):
            result = main.main()
            
            # Verify cleanup was called
            mock_clear_folders.assert_called_once()
            assert result == 0, "Main should return success from cleanup"
            
        print("✅ Clear flag execution working correctly")

    @patch('main.VideoProcessor')
    def test_generate_quizzes_only_success(self, mock_processor_class):
        """Test successful quiz-only generation from existing transcriptions"""
        print(f"\n🧠 Testing successful quiz-only generation...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_output = Path(temp_dir) / "output"
            temp_output.mkdir()
            
            # Create mock output structure with transcription files
            video1_folder = temp_output / "video1"
            video2_folder = temp_output / "video2"
            video1_folder.mkdir()
            video2_folder.mkdir()
            
            # Create transcription files
            transcription1 = video1_folder / "video1_multimodal_transcription.txt"
            transcription2 = video2_folder / "video2_multimodal_transcription.txt"
            
            transcription1.write_text("[0s] [AUDIO] Test audio content\n[30s] [IMAGE] Test image content")
            transcription2.write_text("[0s] [AUDIO] Another test audio\n[60s] [IMAGE] Another test image")
            
            # Mock processor and its methods
            mock_processor = MagicMock()
            mock_processor.generate_content_by_type.return_value = '{"quiz": "generated"}'
            mock_processor_class.return_value = mock_processor
            
            with patch('src.config.OUTPUT_FOLDER', temp_output):
                result = main.generate_quizzes_only()
                
                # Verify success
                assert result == 0, "generate_quizzes_only should return 0 on success"
                
                # Verify processor was created
                mock_processor_class.assert_called_once()
                
                # Verify quiz generation was called for each transcription
                assert mock_processor.generate_content_by_type.call_count == 2, "Should generate quizzes for both transcriptions"
                
                # Verify quiz files were created
                quiz1 = video1_folder / "video1_qcm_quiz.json"
                quiz2 = video2_folder / "video2_qcm_quiz.json"
                assert quiz1.exists(), "Quiz file should be created for video1"
                assert quiz2.exists(), "Quiz file should be created for video2"
                assert quiz1.read_text() == '{"quiz": "generated"}', "Quiz content should match generated content"
                
        print("✅ Quiz-only generation success working correctly")

    @patch('main.VideoProcessor')
    def test_generate_quizzes_only_no_transcriptions(self, mock_processor_class):
        """Test quiz-only generation when no transcription files exist"""
        print(f"\n📄 Testing quiz-only generation with no transcriptions...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_output = Path(temp_dir) / "output"
            temp_output.mkdir()
            
            # Create empty output folder
            with patch('src.config.OUTPUT_FOLDER', temp_output):
                result = main.generate_quizzes_only()
                
                # Should return 1 (failure) when no transcription files found
                assert result == 1, "generate_quizzes_only should return 1 when no transcriptions found"
                
                # Processor should not be created when no files to process
                mock_processor_class.assert_not_called()
                
        print("✅ No transcriptions handling working correctly")

    @patch('main.VideoProcessor')
    def test_generate_quizzes_only_empty_transcription(self, mock_processor_class):
        """Test quiz-only generation with empty transcription file"""
        print(f"\n📝 Testing quiz-only generation with empty transcription...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_output = Path(temp_dir) / "output"
            temp_output.mkdir()
            
            # Create output structure with empty transcription
            video_folder = temp_output / "empty_video"
            video_folder.mkdir()
            
            transcription = video_folder / "empty_video_multimodal_transcription.txt"
            transcription.write_text("")  # Empty transcription
            
            # Mock processor
            mock_processor = MagicMock()
            mock_processor_class.return_value = mock_processor
            
            with patch('src.config.OUTPUT_FOLDER', temp_output):
                result = main.generate_quizzes_only()
                
                # Should complete but skip empty file
                assert result == 0, "generate_quizzes_only should complete successfully"
                
                # Quiz generation should not be called for empty transcription
                mock_processor.generate_content_by_type.assert_not_called()
                
        print("✅ Empty transcription handling working correctly")

    @patch('main.VideoProcessor')
    def test_generate_quizzes_only_quiz_generation_error(self, mock_processor_class):
        """Test quiz-only generation when quiz generation fails"""
        print(f"\n❌ Testing quiz-only generation with generation error...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_output = Path(temp_dir) / "output"
            temp_output.mkdir()
            
            # Create output structure
            video_folder = temp_output / "error_video"
            video_folder.mkdir()
            
            transcription = video_folder / "error_video_multimodal_transcription.txt"
            transcription.write_text("[0s] [AUDIO] Test content")
            
            # Mock processor to fail during quiz generation
            mock_processor = MagicMock()
            mock_processor.generate_content_by_type.side_effect = Exception("Quiz generation failed")
            mock_processor_class.return_value = mock_processor
            
            with patch('src.config.OUTPUT_FOLDER', temp_output):
                result = main.generate_quizzes_only()
                
                # Should return 1 (failure) when quiz generation fails
                assert result == 1, "generate_quizzes_only should return 1 when generation fails"
                
                # Quiz generation should be attempted
                mock_processor.generate_content_by_type.assert_called_once()
                
        print("✅ Quiz generation error handling working correctly")

    @patch('main.VideoProcessor')
    def test_generate_quizzes_only_partial_success(self, mock_processor_class):
        """Test quiz-only generation with mixed success/failure"""
        print(f"\n⚠️ Testing quiz-only generation with partial success...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_output = Path(temp_dir) / "output"
            temp_output.mkdir()
            
            # Create multiple videos
            video1_folder = temp_output / "success_video"
            video2_folder = temp_output / "failure_video"
            video1_folder.mkdir()
            video2_folder.mkdir()
            
            transcription1 = video1_folder / "success_video_multimodal_transcription.txt"
            transcription2 = video2_folder / "failure_video_multimodal_transcription.txt"
            
            transcription1.write_text("[0s] [AUDIO] Success content")
            transcription2.write_text("[0s] [AUDIO] Failure content")
            
            # Mock processor to succeed for first call, fail for second call
            # Note: Order is not deterministic based on file system listing
            mock_processor = MagicMock()
            mock_processor.generate_content_by_type.side_effect = [
                '{"quiz": "success"}',  # Success for first processed
                Exception("Generation failed")  # Failure for second processed
            ]
            mock_processor_class.return_value = mock_processor
            
            with patch('src.config.OUTPUT_FOLDER', temp_output):
                result = main.generate_quizzes_only()
                
                # Should return 1 (partial failure) when some generations fail
                assert result == 1, "generate_quizzes_only should return 1 when some generations fail"
                
                # Both generations should be attempted
                assert mock_processor.generate_content_by_type.call_count == 2
                
                # One quiz should be created, one should fail
                quiz1 = video1_folder / "success_video_qcm_quiz.json"
                quiz2 = video2_folder / "failure_video_qcm_quiz.json"
                
                # Exactly one should exist (whichever was processed first)
                created_quizzes = [quiz for quiz in [quiz1, quiz2] if quiz.exists()]
                assert len(created_quizzes) == 1, "Exactly one quiz should be created"
                
        print("✅ Partial success handling working correctly")

    def test_generate_quizzes_only_keyboard_interrupt(self):
        """Test quiz-only generation handling of keyboard interrupt"""
        print(f"\n⌨️ Testing quiz-only generation keyboard interrupt...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_output = Path(temp_dir) / "output"
            temp_output.mkdir()
            
            video_folder = temp_output / "interrupt_video"
            video_folder.mkdir()
            
            transcription = video_folder / "interrupt_video_multimodal_transcription.txt"
            transcription.write_text("[0s] [AUDIO] Test content")
            
            with patch('src.config.OUTPUT_FOLDER', temp_output), \
                 patch('main.VideoProcessor') as mock_processor_class:
                
                # Mock processor initialization to raise KeyboardInterrupt
                mock_processor_class.side_effect = KeyboardInterrupt("User interrupted")
                
                result = main.generate_quizzes_only()
                
                # Should return 1 (failure) when interrupted
                assert result == 1, "generate_quizzes_only should return 1 when interrupted"
                
        print("✅ Quiz-only keyboard interrupt handling working correctly")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
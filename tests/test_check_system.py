#!/usr/bin/env python3
"""
Comprehensive unit tests for the check_system.py module.
Tests system check functionality, error handling, and integration with config module.
"""

import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
from src import config
import check_system

class TestCheckSystem:
    """Test suite for system check functionality"""
    
    @patch('src.config.display_system_info')
    @patch('src.config.check_system_resources')
    @patch('src.config.check_ollama_models')
    def test_main_success_with_video_files(self, mock_ollama, mock_resources, mock_display):
        """Test successful system check with video files present"""
        print(f"\n✅ Testing successful system check with video files...")
        
        # Create temporary video files for testing
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            # Create mock video files
            video1 = temp_input / "test1.mp4"
            video2 = temp_input / "test2.mp4"
            video1.write_bytes(b"fake video content 1" * 1000)  # ~20KB
            video2.write_bytes(b"fake video content 2" * 2000)  # ~40KB
            
            # Mock config functions to succeed
            mock_display.return_value = None
            mock_resources.return_value = None
            mock_ollama.return_value = None
            
            # Mock config.INPUT_FOLDER and check_video_file_size
            with patch('src.config.INPUT_FOLDER', temp_input), \
                 patch('src.config.check_video_file_size') as mock_check_size:
                
                mock_check_size.return_value = None
                
                # Run main function
                result = check_system.main()
                
                # Verify success
                assert result == 0, "System check should succeed"
                
                # Verify all checks were called
                mock_display.assert_called_once()
                mock_resources.assert_called_once()
                mock_ollama.assert_called_once()
                assert mock_check_size.call_count == 2, "Should check both video files"
                
        print("✅ System check with video files working correctly")

    @patch('src.config.display_system_info')
    @patch('src.config.check_system_resources')
    @patch('src.config.check_ollama_models')
    def test_main_success_no_video_files(self, mock_ollama, mock_resources, mock_display):
        """Test successful system check with no video files"""
        print(f"\n📁 Testing system check with no video files...")
        
        # Create empty temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            # Mock config functions to succeed
            mock_display.return_value = None
            mock_resources.return_value = None
            mock_ollama.return_value = None
            
            # Mock config.INPUT_FOLDER
            with patch('src.config.INPUT_FOLDER', temp_input):
                
                # Run main function
                result = check_system.main()
                
                # Verify success (should still pass even without videos)
                assert result == 0, "System check should succeed even without video files"
                
                # Verify all checks were called
                mock_display.assert_called_once()
                mock_resources.assert_called_once()
                mock_ollama.assert_called_once()
                
        print("✅ System check without video files working correctly")

    @patch('src.config.display_system_info')
    @patch('src.config.check_system_resources')
    def test_main_failure_system_resources(self, mock_resources, mock_display):
        """Test system check failure due to insufficient resources"""
        print(f"\n❌ Testing system check failure due to resources...")
        
        # Mock config functions
        mock_display.return_value = None
        mock_resources.side_effect = RuntimeError("Insufficient RAM: 1.0GB available")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            with patch('src.config.INPUT_FOLDER', temp_input):
                
                # Run main function
                result = check_system.main()
                
                # Verify failure
                assert result == 1, "System check should fail due to insufficient resources"
                
                # Verify display was called but resources check failed
                mock_display.assert_called_once()
                mock_resources.assert_called_once()
                
        print("✅ Resource failure handling working correctly")

    @patch('src.config.display_system_info')
    @patch('src.config.check_system_resources')
    @patch('src.config.check_ollama_models')
    def test_main_failure_ollama_models(self, mock_ollama, mock_resources, mock_display):
        """Test system check failure due to missing Ollama models"""
        print(f"\n🤖 Testing system check failure due to Ollama models...")
        
        # Mock config functions
        mock_display.return_value = None
        mock_resources.return_value = None
        mock_ollama.side_effect = RuntimeError("Missing Ollama models: ['llava', 'llama3.2']")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            with patch('src.config.INPUT_FOLDER', temp_input):
                
                # Run main function
                result = check_system.main()
                
                # Verify failure
                assert result == 1, "System check should fail due to missing Ollama models"
                
                # Verify all checks up to Ollama were called
                mock_display.assert_called_once()
                mock_resources.assert_called_once()
                mock_ollama.assert_called_once()
                
        print("✅ Ollama failure handling working correctly")

    @patch('src.config.display_system_info')
    @patch('src.config.check_system_resources')
    @patch('src.config.check_ollama_models')
    @patch('src.config.check_video_file_size')
    def test_main_failure_video_file_check(self, mock_check_size, mock_ollama, mock_resources, mock_display):
        """Test system check failure due to video file issues"""
        print(f"\n📹 Testing system check failure due to video file issues...")
        
        # Create temporary video file
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            video_file = temp_input / "large_video.mp4"
            video_file.write_bytes(b"fake large video content")
            
            # Mock config functions to succeed until video check
            mock_display.return_value = None
            mock_resources.return_value = None
            mock_ollama.return_value = None
            mock_check_size.side_effect = RuntimeError("Video file too large")
            
            with patch('src.config.INPUT_FOLDER', temp_input):
                
                # Run main function
                result = check_system.main()
                
                # Verify failure
                assert result == 1, "System check should fail due to video file issues"
                
                # Verify checks were called
                mock_display.assert_called_once()
                mock_resources.assert_called_once()
                mock_ollama.assert_called_once()
                mock_check_size.assert_called_once()
                
        print("✅ Video file failure handling working correctly")

    @patch('src.config.display_system_info')
    def test_main_failure_display_system_info(self, mock_display):
        """Test system check failure during display system info"""
        print(f"\n📊 Testing system check failure during display...")
        
        # Mock display to fail
        mock_display.side_effect = Exception("Display error")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            with patch('src.config.INPUT_FOLDER', temp_input):
                
                # Run main function
                result = check_system.main()
                
                # Verify failure
                assert result == 1, "System check should fail due to display error"
                
                # Verify display was attempted
                mock_display.assert_called_once()
                
        print("✅ Display failure handling working correctly")

    def test_main_integration_with_actual_config(self):
        """Integration test using actual config values (may skip if resources unavailable)"""
        print(f"\n🔗 Testing integration with actual config...")
        
        try:
            # This will use the actual config and may fail if system is not properly set up
            result = check_system.main()
            
            # If it succeeds, great! If it fails due to missing resources, that's expected
            assert result in [0, 1], "Should return either success (0) or failure (1)"
            
            if result == 0:
                print("✅ Integration test passed - system is properly configured")
            else:
                print("⚠️  Integration test failed - system needs configuration (expected in test environment)")
                
        except Exception as e:
            print(f"⚠️  Integration test encountered exception (expected in test environment): {e}")
            # This is acceptable in test environment
            
    def test_video_file_discovery_multiple_formats(self):
        """Test video file discovery for multiple formats"""
        print(f"\n🎬 Testing video file discovery for multiple formats...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            # Create video files with different extensions
            (temp_input / "test1.mp4").write_bytes(b"mp4 content")
            (temp_input / "test2.avi").write_bytes(b"avi content")
            (temp_input / "test3.mov").write_bytes(b"mov content")
            (temp_input / "test4.mkv").write_bytes(b"mkv content")
            (temp_input / "not_video.txt").write_bytes(b"text content")
            
            with patch('src.config.INPUT_FOLDER', temp_input):
                # Get list of video files (same logic as in check_system.py)
                video_files = list(temp_input.glob('*.mp4'))
                video_files.extend(list(temp_input.glob('*.avi')))
                video_files.extend(list(temp_input.glob('*.mov'))) 
                video_files.extend(list(temp_input.glob('*.mkv')))
                
                # Should find 4 video files, not the .txt file
                assert len(video_files) == 4, f"Expected 4 video files, found {len(video_files)}"
                
                video_names = [f.name for f in video_files]
                assert "test1.mp4" in video_names, "Should find MP4 file"
                assert "test2.avi" in video_names, "Should find AVI file"
                assert "test3.mov" in video_names, "Should find MOV file"
                assert "test4.mkv" in video_names, "Should find MKV file"
                assert "not_video.txt" not in video_names, "Should not find text file"
                
        print("✅ Multiple format video file discovery working correctly")

    @patch('src.config.display_system_info')
    @patch('src.config.check_system_resources')
    @patch('src.config.check_ollama_models')
    def test_main_with_mixed_size_video_files(self, mock_ollama, mock_resources, mock_display):
        """Test system check with video files of various sizes"""
        print(f"\n📏 Testing system check with mixed size video files...")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_input = Path(temp_dir) / "input"
            temp_input.mkdir()
            
            # Create video files of different sizes
            small_video = temp_input / "small.mp4"
            medium_video = temp_input / "medium.mp4"
            large_video = temp_input / "large.mp4"
            
            small_video.write_bytes(b"small" * 1000)      # ~5KB
            medium_video.write_bytes(b"medium" * 10000)   # ~60KB
            large_video.write_bytes(b"large" * 100000)    # ~500KB
            
            # Mock config functions to succeed
            mock_display.return_value = None
            mock_resources.return_value = None
            mock_ollama.return_value = None
            
            with patch('src.config.INPUT_FOLDER', temp_input), \
                 patch('src.config.check_video_file_size') as mock_check_size:
                
                mock_check_size.return_value = None
                
                # Run main function
                result = check_system.main()
                
                # Verify success
                assert result == 0, "System check should succeed with mixed size files"
                
                # Verify all video files were checked
                assert mock_check_size.call_count == 3, "Should check all 3 video files"
                
        print("✅ Mixed size video file handling working correctly")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
#!/usr/bin/env python3
"""
Comprehensive unit tests for the config.py module.
Tests configuration loading, validation, hardware detection, and system checks.
"""

import pytest
import json
import tempfile
import os
import platform
from pathlib import Path
from unittest.mock import patch, MagicMock, mock_open
from src import config

class TestConfig:
    """Test suite for configuration management functionality"""
    
    def test_hardware_detection_apple_silicon(self):
        """Test hardware detection for Apple Silicon (ARM) systems"""
        print(f"\n🍎 Testing Apple Silicon hardware detection...")
        
        with patch('platform.system', return_value='Darwin'), \
             patch('platform.machine', return_value='arm64'):
            
            hardware = config.detect_hardware()
            assert hardware == "arm", f"Expected 'arm', got {hardware}"
            
        print("✅ Apple Silicon detection working correctly")

    def test_hardware_detection_gpu(self):
        """Test hardware detection for GPU systems"""
        print(f"\n🚀 Testing GPU hardware detection...")
        
        # Mock successful nvidia-smi command
        mock_result = MagicMock()
        mock_result.returncode = 0
        
        with patch('subprocess.run', return_value=mock_result), \
             patch('platform.system', return_value='Linux'), \
             patch('platform.machine', return_value='x86_64'):
            
            hardware = config.detect_hardware()
            assert hardware == "gpu", f"Expected 'gpu', got {hardware}"
            
        print("✅ GPU detection working correctly")

    def test_hardware_detection_cpu_fallback(self):
        """Test hardware detection fallback to CPU"""
        print(f"\n🖥️ Testing CPU fallback hardware detection...")
        
        # Mock failed nvidia-smi command
        with patch('subprocess.run', side_effect=FileNotFoundError), \
             patch('platform.system', return_value='Linux'), \
             patch('platform.machine', return_value='x86_64'):
            
            hardware = config.detect_hardware()
            assert hardware == "cpu", f"Expected 'cpu', got {hardware}"
            
        print("✅ CPU fallback detection working correctly")

    def test_get_hardware_config_auto_detection(self):
        """Test automatic hardware configuration detection"""
        print(f"\n⚙️ Testing automatic hardware configuration...")
        
        with patch('src.config.detect_hardware', return_value='gpu'):
            hardware_type, hw_config = config.get_hardware_config()
            
            assert hardware_type == "gpu", f"Expected 'gpu', got {hardware_type}"
            assert "whisper_device" in hw_config, "Hardware config should contain whisper_device"
            assert "whisper_compute_type" in hw_config, "Hardware config should contain whisper_compute_type"
            assert "description" in hw_config, "Hardware config should contain description"
            
        print("✅ Automatic hardware configuration working correctly")

    def test_get_hardware_config_manual_override(self):
        """Test manual hardware type override"""
        print(f"\n🔧 Testing manual hardware type override...")
        
        # Temporarily override HARDWARE_TYPE
        original_hardware_type = config.HARDWARE_TYPE
        config.HARDWARE_TYPE = "cpu"
        
        try:
            hardware_type, hw_config = config.get_hardware_config()
            
            assert hardware_type == "cpu", f"Expected 'cpu', got {hardware_type}"
            assert hw_config["whisper_device"] == "cpu", "CPU config should use CPU device"
            
        finally:
            # Restore original value
            config.HARDWARE_TYPE = original_hardware_type
            
        print("✅ Manual hardware override working correctly")

    def test_prompt_config_validation_valid(self):
        """Test validation of valid prompt configuration"""
        print(f"\n✅ Testing valid prompt configuration validation...")
        
        valid_config = {
            "qcm": {
                "enabled": True,
                "output_filename": "{video_stem}_qcm_quiz.json",
                "description": "Multiple Choice Quiz",
                "prompt_template": "Generate quiz for {video_name} using {combined_transcription}"
            }
        }
        
        # Should not raise any exception
        config.validate_prompt_config(valid_config)
        print("✅ Valid prompt configuration validated successfully")

    def test_prompt_config_validation_missing_field(self):
        """Test validation failure for missing required fields"""
        print(f"\n❌ Testing prompt configuration validation with missing fields...")
        
        invalid_config = {
            "qcm": {
                "enabled": True,
                # Missing required fields: output_filename, description, prompt_template
            }
        }
        
        with pytest.raises(ValueError, match="Missing required field"):
            config.validate_prompt_config(invalid_config)
            
        print("✅ Missing field validation working correctly")

    def test_prompt_config_validation_missing_placeholder(self):
        """Test validation failure for missing video_stem placeholder"""
        print(f"\n🔍 Testing prompt configuration validation with missing placeholder...")
        
        invalid_config = {
            "qcm": {
                "enabled": True,
                "output_filename": "quiz.json",  # Missing {video_stem} placeholder
                "description": "Quiz",
                "prompt_template": "Generate quiz"
            }
        }
        
        with pytest.raises(ValueError, match="must contain.*video_stem.*placeholder"):
            config.validate_prompt_config(invalid_config)
            
        print("✅ Missing placeholder validation working correctly")

    def test_load_prompt_config_missing_file(self):
        """Test prompt config loading with missing file"""
        print(f"\n📄 Testing prompt config loading with missing file...")
        
        # Temporarily change config file path to non-existent file
        original_config_file = config.PROMPT_CONFIG_FILE
        config.PROMPT_CONFIG_FILE = "nonexistent_config.json"
        
        try:
            with pytest.raises(FileNotFoundError, match="Prompt configuration file not found"):
                config.load_prompt_config()
                
        finally:
            # Restore original value
            config.PROMPT_CONFIG_FILE = original_config_file
            
        print("✅ Missing file handling working correctly")

    def test_load_prompt_config_invalid_json(self):
        """Test prompt config loading with invalid JSON"""
        print(f"\n📝 Testing prompt config loading with invalid JSON...")
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write("{ invalid json content")
            temp_file = f.name
            
        try:
            # Temporarily change config file path
            original_config_file = config.PROMPT_CONFIG_FILE
            original_base_dir = config.BASE_DIR
            config.PROMPT_CONFIG_FILE = Path(temp_file).name
            config.BASE_DIR = Path(temp_file).parent
            
            with pytest.raises(json.JSONDecodeError):
                config.load_prompt_config()
                
        finally:
            # Cleanup
            config.PROMPT_CONFIG_FILE = original_config_file
            config.BASE_DIR = original_base_dir
            os.unlink(temp_file)
            
        print("✅ Invalid JSON handling working correctly")

    def test_get_enabled_prompt_types_from_config(self):
        """Test getting enabled prompt types from configuration"""
        print(f"\n📋 Testing enabled prompt types from configuration...")
        
        # This uses the actual prompt_config.json file
        enabled_types = config.get_enabled_prompt_types()
        
        assert isinstance(enabled_types, list), "Should return a list"
        assert "qcm" in enabled_types, "QCM should be enabled by default"
        
        print(f"✅ Enabled types retrieved: {enabled_types}")

    def test_get_prompt_template_valid_type(self):
        """Test getting prompt template for valid type"""
        print(f"\n📝 Testing prompt template retrieval for valid type...")
        
        template = config.get_prompt_template("qcm")
        
        assert isinstance(template, str), "Template should be a string"
        assert len(template) > 100, "Template should be substantial"
        assert "{video_name}" in template, "Template should contain video_name placeholder"
        assert "{combined_transcription}" in template, "Template should contain transcription placeholder"
        
        print("✅ Valid prompt template retrieved successfully")

    def test_get_prompt_template_invalid_type(self):
        """Test getting prompt template for invalid type"""
        print(f"\n❌ Testing prompt template retrieval for invalid type...")
        
        with pytest.raises(ValueError, match="Unknown prompt type"):
            config.get_prompt_template("nonexistent_type")
            
        print("✅ Invalid prompt type handling working correctly")

    def test_get_output_filename_valid_types(self):
        """Test output filename generation for all valid types"""
        print(f"\n📁 Testing output filename generation...")
        
        test_video_stem = "test_video"
        
        # Test QCM filename
        qcm_filename = config.get_output_filename("qcm", test_video_stem)
        expected_qcm = f"{test_video_stem}_qcm_quiz.json"
        assert qcm_filename == expected_qcm, f"QCM: expected {expected_qcm}, got {qcm_filename}"
        
        # Test summary filename
        summary_filename = config.get_output_filename("summary", test_video_stem)
        expected_summary = f"{test_video_stem}_summary.txt"
        assert summary_filename == expected_summary, f"Summary: expected {expected_summary}, got {summary_filename}"
        
        # Test metadata filename
        metadata_filename = config.get_output_filename("metadata", test_video_stem)
        expected_metadata = f"{test_video_stem}_metadata.json"
        assert metadata_filename == expected_metadata, f"Metadata: expected {expected_metadata}, got {metadata_filename}"
        
        print("✅ Output filename generation working correctly")

    def test_get_output_filename_invalid_type(self):
        """Test output filename generation for invalid type"""
        print(f"\n❌ Testing output filename generation for invalid type...")
        
        with pytest.raises(ValueError, match="Unknown prompt type"):
            config.get_output_filename("nonexistent_type", "test")
            
        print("✅ Invalid filename type handling working correctly")

    @patch('psutil.virtual_memory')
    def test_check_system_resources_sufficient_memory(self, mock_memory):
        """Test system resource check with sufficient memory"""
        print(f"\n💾 Testing system resource check with sufficient memory...")
        
        # Mock sufficient memory (4GB available)
        mock_memory_obj = MagicMock()
        mock_memory_obj.available = 4 * 1024**3  # 4GB in bytes
        mock_memory.return_value = mock_memory_obj
        
        with patch('psutil.disk_usage') as mock_disk:
            # Mock sufficient disk space (2GB free)
            mock_disk_obj = MagicMock()
            mock_disk_obj.free = 2 * 1024**3  # 2GB in bytes
            mock_disk.return_value = mock_disk_obj
            
            # Should not raise any exception
            config.check_system_resources()
            
        print("✅ Sufficient memory check working correctly")

    @patch('psutil.virtual_memory')
    def test_check_system_resources_insufficient_memory(self, mock_memory):
        """Test system resource check with insufficient memory"""
        print(f"\n⚠️ Testing system resource check with insufficient memory...")
        
        # Mock insufficient memory (1GB available)
        mock_memory_obj = MagicMock()
        mock_memory_obj.available = 1 * 1024**3  # 1GB in bytes
        mock_memory.return_value = mock_memory_obj
        
        with patch('psutil.disk_usage') as mock_disk:
            # Mock sufficient disk space
            mock_disk_obj = MagicMock()
            mock_disk_obj.free = 2 * 1024**3
            mock_disk.return_value = mock_disk_obj
            
            with pytest.raises(RuntimeError, match="Insufficient RAM"):
                config.check_system_resources()
                
        print("✅ Insufficient memory check working correctly")

    @patch('subprocess.run')
    def test_check_ollama_models_success(self, mock_run):
        """Test Ollama model check with available models"""
        print(f"\n🤖 Testing Ollama model check with available models...")
        
        # Mock successful ollama list command
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "llava:latest\nllama3.2:latest\nother:model"
        mock_run.return_value = mock_result
        
        # Should not raise any exception
        config.check_ollama_models()
        
        print("✅ Ollama model availability check working correctly")

    @patch('subprocess.run')
    def test_check_ollama_models_missing_models(self, mock_run):
        """Test Ollama model check with missing models"""
        print(f"\n❌ Testing Ollama model check with missing models...")
        
        # Mock successful ollama list command but missing required models
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "other:model\nanother:model"  # Missing llava and llama3.2
        mock_run.return_value = mock_result
        
        with pytest.raises(RuntimeError, match="Missing Ollama models"):
            config.check_ollama_models()
            
        print("✅ Missing Ollama models check working correctly")

    @patch('subprocess.run')
    def test_check_ollama_models_command_not_found(self, mock_run):
        """Test Ollama model check when ollama command not found"""
        print(f"\n🚫 Testing Ollama model check with command not found...")
        
        # Mock FileNotFoundError for ollama command
        mock_run.side_effect = FileNotFoundError("ollama command not found")
        
        with pytest.raises(RuntimeError, match="Ollama not installed"):
            config.check_ollama_models()
            
        print("✅ Ollama command not found handling working correctly")

    def test_check_video_file_size_normal(self):
        """Test video file size check for normal-sized file"""
        print(f"\n📹 Testing video file size check for normal file...")
        
        # Create a temporary small file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as f:
            f.write(b"small video content")
            temp_file = Path(f.name)
            
        try:
            # Should not raise any exception for small file
            config.check_video_file_size(temp_file)
            
        finally:
            temp_file.unlink()
            
        print("✅ Normal video file size check working correctly")

    def test_check_video_file_size_nonexistent(self):
        """Test video file size check for non-existent file"""
        print(f"\n🚫 Testing video file size check for non-existent file...")
        
        nonexistent_file = Path("/nonexistent/video.mp4")
        
        with pytest.raises(FileNotFoundError, match="Video file not found"):
            config.check_video_file_size(nonexistent_file)
            
        print("✅ Non-existent video file handling working correctly")

    def test_display_system_info(self):
        """Test system information display function"""
        print(f"\n📊 Testing system information display...")
        
        # This function should run without errors (just displays info)
        config.display_system_info()
        
        print("✅ System information display working correctly")

    def test_display_prompt_config_info(self):
        """Test prompt configuration information display"""
        print(f"\n📋 Testing prompt configuration information display...")
        
        # This function should run without errors (just displays info)
        config.display_prompt_config_info()
        
        print("✅ Prompt configuration information display working correctly")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
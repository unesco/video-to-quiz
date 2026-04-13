#!/usr/bin/env python3
"""
Configuration Module for Video-to-LLM Processing Pipeline

This module handles all configuration management including:
- Environment variable loading and validation
- Hardware detection and optimization
- System resource monitoring  
- Ollama model availability checking
- Prompt configuration management
- Directory structure setup

The configuration system supports both environment variables and JSON-based
prompt templates, allowing flexible customization without code changes.
"""

import os
import platform
import subprocess
import psutil
import json
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# DIRECTORY CONFIGURATION
# =============================================================================

# Project base directory (parent of src/)
BASE_DIR = Path(__file__).parent.parent

# Core processing directories - configurable via environment variables
INPUT_FOLDER = BASE_DIR / os.getenv("INPUT_FOLDER", "input")      # Input video files
OUTPUT_FOLDER = BASE_DIR / os.getenv("OUTPUT_FOLDER", "output")  # Final processed outputs  
TEMP_FOLDER = BASE_DIR / os.getenv("TEMP_FOLDER", "temp")        # Temporary processing files

# =============================================================================
# PIPELINE PROCESSING CONFIGURATION
# =============================================================================

# Frame extraction interval in seconds (higher = fewer frames, faster processing)
FRAME_INTERVAL_SECONDS = int(os.getenv("FRAME_INTERVAL_SECONDS", "30"))

# Whisper model size for audio transcription (tiny/base/small/medium/large)
# tiny = fastest, least accurate | large = slowest, most accurate
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "tiny")

# Ollama model names for multimodal processing
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "llava")      # Frame analysis model
OLLAMA_TEXT_MODEL = os.getenv("OLLAMA_TEXT_MODEL", "llama3.2")       # Content generation model

# =============================================================================
# HARDWARE & PERFORMANCE CONFIGURATION  
# =============================================================================

# Hardware type detection and optimization (auto/cpu/gpu/arm)
HARDWARE_TYPE = os.getenv("HARDWARE_TYPE", "auto")

# Network and connectivity settings
OFFLINE_MODE = os.getenv("OFFLINE_MODE", "true").lower() == "true"   # Use local models only
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")     # Ollama server URL

# Resource limits and constraints
MAX_MEMORY_GB = float(os.getenv("MAX_MEMORY_GB", "8"))               # Maximum memory usage
MAX_VIDEO_SIZE_MB = int(os.getenv("MAX_VIDEO_SIZE_MB", "500"))       # Video file size limit

# =============================================================================
# DEBUG & DEVELOPMENT CONFIGURATION
# =============================================================================

# Debug mode for faster development (processes only first N seconds of video)
DEBUG_MODE = os.getenv("DEBUG_MODE", "false").lower() == "true"
DEBUG_DURATION_SECONDS = int(os.getenv("DEBUG_DURATION_SECONDS", "60"))

# Chunked processing for memory-constrained systems
ENABLE_CHUNKED_PROCESSING = os.getenv("ENABLE_CHUNKED_PROCESSING", "false").lower() == "true"
CHUNK_SIZE_SECONDS = int(os.getenv("CHUNK_SIZE_SECONDS", "120"))

# =============================================================================  
# CONTENT GENERATION CONFIGURATION
# =============================================================================

# Path to JSON prompt configuration file containing templates
PROMPT_CONFIG_FILE = os.getenv("PROMPT_CONFIG_FILE", "prompt_config.json")

# Prompt configuration name to use from the configurations in prompt_config.json
# Available configurations: educational_qcm, content_analysis, quick_summary
PROMPT_CONFIG_NAME = os.getenv("PROMPT_CONFIG_NAME", "educational_qcm")

# Initialize Rich console for formatted output
console = Console()

# =============================================================================
# HARDWARE DETECTION & OPTIMIZATION
# =============================================================================

def detect_hardware():
    """
    Automatically detect the optimal hardware configuration for the system.
    
    Performs hardware detection in this priority order:
    1. Apple Silicon (ARM) - Detects M1/M2 Macs for optimized processing
    2. NVIDIA GPU - Checks for CUDA-capable GPU via nvidia-smi command
    3. CPU fallback - Default option when no specialized hardware detected
    
    Returns:
        str: Hardware type identifier ('arm', 'gpu', or 'cpu')
        
    Note:
        - ARM detection is based on Darwin + ARM architecture
        - GPU detection requires nvidia-smi command availability
        - All detection failures default to CPU for maximum compatibility
    """
    system = platform.system().lower()
    machine = platform.machine().lower()
    
    # Check for Apple Silicon
    if system == "darwin" and ("arm" in machine or "m1" in machine or "m2" in machine):
        return "arm"
    
    # Check for NVIDIA GPU (basic check)
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            return "gpu"
    except (subprocess.SubprocessError, FileNotFoundError, subprocess.TimeoutExpired):
        pass
    
    # Default to CPU
    return "cpu"

def get_hardware_config():
    """
    Get hardware-optimized configuration settings for the detected or specified hardware.
    
    Returns optimized settings for Whisper model processing based on hardware type.
    Supports manual override via HARDWARE_TYPE environment variable.
    
    Returns:
        tuple: (hardware_type: str, config: dict) where config contains:
            - whisper_device: Device type for Whisper model ('cpu', 'cuda')  
            - whisper_compute_type: Computation precision ('int8', 'float16')
            - description: Human-readable hardware description
            
    Hardware Configurations:
        - CPU: Uses int8 precision for memory efficiency
        - GPU: Uses float16 precision for speed with CUDA
        - ARM: Uses int8 precision optimized for Apple Silicon
    """
    hardware = HARDWARE_TYPE if HARDWARE_TYPE != "auto" else detect_hardware()
    
    configs = {
        "cpu": {
            "whisper_device": "cpu",
            "whisper_compute_type": "int8",
            "description": "🖥️  CPU-optimized processing"
        },
        "gpu": {
            "whisper_device": "cuda",
            "whisper_compute_type": "float16", 
            "description": "🚀 GPU-accelerated processing"
        },
        "arm": {
            "whisper_device": "cpu",
            "whisper_compute_type": "int8",
            "description": "🍎 Apple Silicon optimized"
        }
    }
    
    return hardware, configs.get(hardware, configs["cpu"])

def check_system_resources():
    """Check system resources and raise errors if insufficient"""
    # Check available memory
    memory = psutil.virtual_memory()
    available_gb = memory.available / (1024**3)
    
    if available_gb < 1:
        console.print(Panel(
            f"❌ Insufficient RAM: {available_gb:.1f}GB available (minimum 1GB required for sequential model loading)",
            style="red"
        ))
        raise RuntimeError(f"Insufficient RAM: {available_gb:.1f}GB available")
    elif available_gb < 2:
        console.print(Panel(
            f"⚠️  Low RAM: {available_gb:.1f}GB available. Using sequential model loading to minimize memory usage.",
            style="yellow"
        ))
    
    # Check disk space
    disk = psutil.disk_usage(str(BASE_DIR))
    available_disk_gb = disk.free / (1024**3)
    
    if available_disk_gb < 1:
        console.print(Panel(
            f"❌ Insufficient disk space: {available_disk_gb:.1f}GB available (minimum 1GB required)",
            style="red"
        ))
        raise RuntimeError(f"Insufficient disk space: {available_disk_gb:.1f}GB available")

def check_ollama_models():
    """Check if required Ollama models are available"""
    try:
        # Check if ollama command exists
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            console.print(Panel(
                "❌ Ollama not found or not running. Please install and start Ollama:\n"
                "• Install: https://ollama.ai/download\n"
                "• Start: ollama serve",
                title="Ollama Error",
                style="red"
            ))
            raise RuntimeError("Ollama not available")
        
        # Check for required models
        models_output = result.stdout.lower()
        required_models = [OLLAMA_VISION_MODEL.lower(), OLLAMA_TEXT_MODEL.lower()]
        missing_models = []
        
        for model in required_models:
            if model not in models_output:
                missing_models.append(model)
        
        if missing_models:
            console.print(Panel(
                f"❌ Missing Ollama models: {', '.join(missing_models)}\n"
                f"Please install with:\n" +
                '\n'.join(f"• ollama pull {model}" for model in missing_models),
                title="Missing Models",
                style="red"
            ))
            raise RuntimeError(f"Missing Ollama models: {missing_models}")
        
        console.print(f"✅ Ollama models available: {', '.join(required_models)}")
        
    except subprocess.TimeoutExpired:
        console.print(Panel(
            "❌ Ollama command timeout. Check if Ollama server is running:\n"
            "• ollama serve",
            title="Ollama Timeout",
            style="red"
        ))
        raise RuntimeError("Ollama timeout")
    except FileNotFoundError:
        console.print(Panel(
            "❌ Ollama command not found. Please install Ollama:\n"
            "• https://ollama.ai/download",
            title="Ollama Not Found",
            style="red"
        ))
        raise RuntimeError("Ollama not installed")

def check_video_file_size(video_path: Path):
    """Check if video file size is within limits"""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    size_mb = video_path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_VIDEO_SIZE_MB:
        console.print(Panel(
            f"⚠️  Large video file: {size_mb:.1f}MB (limit: {MAX_VIDEO_SIZE_MB}MB)\n"
            f"Processing may be slow or fail. Consider:\n"
            f"• Using a smaller video file\n" 
            f"• Increasing MAX_VIDEO_SIZE_MB in .env",
            title="Large Video Warning",
            style="yellow"
        ))

def display_system_info():
    """Display system information"""
    hardware_type, hw_config = get_hardware_config()
    memory = psutil.virtual_memory()
    
    table = Table(title="System Configuration")
    table.add_column("Component", style="cyan")
    table.add_column("Configuration", style="green")
    
    table.add_row("Hardware Type", f"{hw_config['description']}")
    table.add_row("Available RAM", f"{memory.available / (1024**3):.1f}GB")
    table.add_row("Whisper Model", WHISPER_MODEL)
    table.add_row("Ollama Models", f"{OLLAMA_VISION_MODEL}, {OLLAMA_TEXT_MODEL}")
    table.add_row("Offline Mode", "✅ Enabled" if OFFLINE_MODE else "❌ Disabled")
    
    console.print(table)

def load_prompt_config():
    """
    Load and validate prompt configuration from JSON file.
    
    Loads the prompt configuration file specified by PROMPT_CONFIG_FILE environment
    variable (default: prompt_config.json). The file should contain prompt templates
    for different content generation types (QCM, summary, metadata, etc.).
    
    Returns:
        dict: Parsed and validated prompt configuration containing prompt types
              as keys and their configuration objects as values
              
    Raises:
        FileNotFoundError: If prompt configuration file doesn't exist
        json.JSONDecodeError: If file contains invalid JSON
        ValueError: If configuration fails validation checks
        
    Example:
        config = load_prompt_config()
        qcm_template = config['qcm']['prompt_template']
    """
    config_path = BASE_DIR / PROMPT_CONFIG_FILE
    
    if not config_path.exists():
        console.print(Panel(
            f"❌ Prompt configuration file not found: {config_path}\n"
            f"Please ensure {PROMPT_CONFIG_FILE} exists in the project root.",
            title="Prompt Config Error",
            style="red"
        ))
        raise FileNotFoundError(f"Prompt configuration file not found: {config_path}")
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        # Validate configuration structure
        validate_prompt_config(config)
        return config
        
    except json.JSONDecodeError as e:
        console.print(Panel(
            f"❌ Invalid JSON in prompt configuration file: {e}",
            title="Prompt Config Error",
            style="red"
        ))
        raise
    except Exception as e:
        console.print(Panel(
            f"❌ Error loading prompt configuration: {e}",
            title="Prompt Config Error", 
            style="red"
        ))
        raise

def validate_prompt_config(config):
    """
    Validate the new prompt configuration structure.
    
    The new structure expects:
    - configurations: dict of configuration sets
    - each configuration has: name, description, outputs
    - each output has: filename, description, prompt_template
    """
    if "configurations" not in config:
        raise ValueError("Prompt configuration must contain 'configurations' section")
    
    configurations = config["configurations"]
    if not isinstance(configurations, dict):
        raise ValueError("'configurations' must be a dictionary")
    
    for config_name, config_data in configurations.items():
        # Validate configuration structure
        required_config_fields = ["name", "description", "outputs"]
        for field in required_config_fields:
            if field not in config_data:
                raise ValueError(f"Missing required field '{field}' in configuration '{config_name}'")
        
        # Validate outputs structure
        if not isinstance(config_data["outputs"], dict):
            raise ValueError(f"'outputs' in configuration '{config_name}' must be a dictionary")
        
        for output_name, output_data in config_data["outputs"].items():
            required_output_fields = ["filename", "description", "prompt_template"]
            for field in required_output_fields:
                if field not in output_data:
                    raise ValueError(f"Missing required field '{field}' in output '{output_name}' of configuration '{config_name}'")
            
            # Validate filename pattern
            if "{video_stem}" not in output_data["filename"]:
                raise ValueError(f"Output filename for '{output_name}' in '{config_name}' must contain '{{video_stem}}' placeholder")

def get_selected_prompt_config():
    """
    Get the selected prompt configuration based on PROMPT_CONFIG_NAME.
    
    Returns:
        dict: The selected configuration data containing name, description, and outputs
        
    Raises:
        ValueError: If selected configuration name doesn't exist
    """
    prompt_config = load_prompt_config()
    configurations = prompt_config["configurations"]
    
    if PROMPT_CONFIG_NAME not in configurations:
        available_configs = list(configurations.keys())
        console.print(Panel(
            f"❌ Configuration '{PROMPT_CONFIG_NAME}' not found.\n"
            f"Available configurations: {', '.join(available_configs)}",
            title="Configuration Error",
            style="red"
        ))
        raise ValueError(f"Configuration '{PROMPT_CONFIG_NAME}' not found. Available: {available_configs}")
    
    return configurations[PROMPT_CONFIG_NAME]

def get_enabled_prompt_types():
    """
    Get list of enabled prompt types (output names) from selected configuration.
    
    Returns:
        list: List of output type names (e.g., ['quiz'], ['summary', 'metadata'])
    """
    selected_config = get_selected_prompt_config()
    output_types = list(selected_config["outputs"].keys())
    
    if not output_types:
        console.print(Panel(
            f"⚠️  No output types found in configuration '{PROMPT_CONFIG_NAME}'.",
            title="Configuration Warning",
            style="yellow"
        ))
    
    return output_types

def get_prompt_template(output_type):
    """
    Get prompt template for specific output type from selected configuration.
    
    Args:
        output_type (str): Output type name (e.g., 'quiz', 'summary', 'metadata')
        
    Returns:
        str: Formatted prompt template ready for use
        
    Raises:
        ValueError: If output type doesn't exist in selected configuration
    """
    selected_config = get_selected_prompt_config()
    
    if output_type not in selected_config["outputs"]:
        available_types = list(selected_config["outputs"].keys())
        raise ValueError(f"Unknown output type '{output_type}' in configuration '{PROMPT_CONFIG_NAME}'. Available: {available_types}")
    
    return selected_config["outputs"][output_type]["prompt_template"]

def get_output_filename(output_type, video_stem):
    """
    Get output filename for specific output type and video.
    
    Args:
        output_type (str): Output type name (e.g., 'quiz', 'summary', 'metadata')
        video_stem (str): Video filename without extension
        
    Returns:
        str: Generated filename with video_stem placeholder replaced
        
    Raises:
        ValueError: If output type doesn't exist in selected configuration
    """
    selected_config = get_selected_prompt_config()
    
    if output_type not in selected_config["outputs"]:
        available_types = list(selected_config["outputs"].keys())
        raise ValueError(f"Unknown output type '{output_type}' in configuration '{PROMPT_CONFIG_NAME}'. Available: {available_types}")
    
    filename_pattern = selected_config["outputs"][output_type]["filename"]
    return filename_pattern.format(video_stem=video_stem)

def display_prompt_config_info():
    """Display information about selected prompt configuration and its outputs"""
    try:
        selected_config = get_selected_prompt_config()
        output_types = get_enabled_prompt_types()
        
        # Display selected configuration info
        console.print(Panel(
            f"📄 **Selected Configuration:** {selected_config['name']}\n"
            f"**Description:** {selected_config['description']}\n"
            f"**Configuration Name:** {PROMPT_CONFIG_NAME}",
            title="Content Generation Configuration",
            style="blue"
        ))
        
        if not output_types:
            return
        
        # Display output types table
        table = Table(title="Output Types in Selected Configuration")
        table.add_column("Output Type", style="cyan")
        table.add_column("Description", style="green")
        table.add_column("Output File Pattern", style="yellow")
        
        for output_type in output_types:
            output_data = selected_config["outputs"][output_type]
            table.add_row(
                output_type.upper(),
                output_data["description"],
                output_data["filename"]
            )
        
        console.print(table)
        
    except Exception as e:
        console.print(Panel(
            f"❌ Error loading prompt configuration: {e}",
            title="Configuration Error",
            style="red"
        ))

# Initialize hardware configuration
HARDWARE_DETECTED, HARDWARE_CONFIG = get_hardware_config()

# Create directories
OUTPUT_FOLDER.mkdir(exist_ok=True)
TEMP_FOLDER.mkdir(exist_ok=True)
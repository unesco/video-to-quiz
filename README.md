# Video to Quiz

> Convert educational videos into structured quizzes and content using AI-powered transcription and analysis

[![UNESCO Data & AI](https://img.shields.io/badge/UNESCO-Data%20%26%20AI-0077B6?logo=united-nations&logoColor=white)](https://github.com/unesco)
[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Quick Start](#quick-start)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)
- [Credits](#credits)

---

## Overview

A multimodal AI pipeline that converts video files into structured educational content. The pipeline extracts audio and visual information, processes them through AI models, and generates quizzes, summaries, or metadata in structured formats.

```
Video (.mp4) --> Audio + Frames --> AI Analysis --> Structured JSON Output
                                   (Whisper +
                                    LLaVA +
                                    Llama3.2)
```

## Features

- Audio transcription using faster-whisper (hardware-optimized)
- Visual frame analysis with LLaVA vision model
- Configurable content generation with Llama3.2:
  - Multiple choice quizzes (QCM format)
  - Video metadata extraction
  - Content summaries
- JSON output for web integration
- Hardware optimization (CPU / NVIDIA GPU / Apple Silicon)
- Memory-efficient chunked processing
- Debug mode for fast iteration (60s processing)

## Quick Start

```bash
# 1. Install dependencies
git clone https://github.com/unesco/video-to-quiz.git
cd video-to-quiz
poetry install

# 2. Install AI models
ollama pull llava llama3.2

# 3. Configure
cp .env-example .env

# 4. Place videos in input/ folder and run
poetry run python main.py
```

## Installation

### Prerequisites

- Python 3.11+
- [Poetry](https://python-poetry.org/docs/#installation)
- [Ollama](https://ollama.ai/) installed and running

### Steps

1. Clone the repository:
   ```bash
   git clone https://github.com/unesco/video-to-quiz.git
   cd video-to-quiz
   ```

2. Install Python dependencies:
   ```bash
   poetry install
   ```

3. Install required Ollama models:
   ```bash
   ollama pull llava
   ollama pull llama3.2
   ```

4. Create your configuration:
   ```bash
   cp .env-example .env
   ```

5. Validate your setup:
   ```bash
   poetry run python check_system.py
   ```

## Usage

### Basic Processing

```bash
# Place video files in input/ folder, then:
poetry run python main.py
```

### Options

```bash
poetry run python main.py --debug          # Process only first 60s
poetry run python main.py --quiz-only      # Generate content from existing transcriptions
poetry run python main.py --clear          # Clean output/temp folders
```

### Output

Results are saved to `output/[video_name]/`:

| File | Description |
|------|-------------|
| `*_qcm_quiz.json` | Multiple choice quiz (educational_qcm) |
| `*_summary.txt` | Content summary (content_analysis, quick_summary) |
| `*_metadata.json` | Video metadata (content_analysis) |
| `*_multimodal_transcription.txt` | Combined audio + visual timeline |
| `*_audio_transcription.txt` | Audio-only transcription |

## Configuration

Copy `.env-example` to `.env` and customize. Key settings:

| Variable | Default | Description |
|----------|---------|-------------|
| `PROMPT_CONFIG_NAME` | `educational_qcm` | Content type: `educational_qcm`, `content_analysis`, `quick_summary` |
| `WHISPER_MODEL` | `tiny` | Audio model: `tiny`, `base`, `small`, `medium`, `large` |
| `FRAME_INTERVAL_SECONDS` | `30` | Seconds between frame extractions |
| `HARDWARE_TYPE` | `auto` | Hardware: `auto`, `cpu`, `gpu`, `arm` |
| `DEBUG_MODE` | `false` | Process only first 60s of video |
| `OFFLINE_MODE` | `true` | Use local models only |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |

See `.env-example` for the complete list of configuration options.

## Project Structure

```
video-to-quiz/
├── main.py                    # CLI entry point
├── check_system.py            # Environment validation
├── prompt_config.json         # Content generation templates
├── .env-example               # Configuration template
├── pyproject.toml             # Dependencies
├── src/
│   ├── video_processor.py     # Main processing pipeline
│   ├── config.py              # Hardware detection & config
│   └── json_validator.py      # Output validation
├── tests/                     # Test suite
├── input/                     # Video input (gitignored)
├── output/                    # Generated content (gitignored)
└── temp/                      # Temporary files (auto-cleaned)
```

## Testing

```bash
# Run all tests
poetry run pytest tests/ -v

# Run specific tests
poetry run pytest tests/test_video_processor.py -v
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Ollama not running | Start with `ollama serve` |
| Model not found | Install with `ollama pull llava` and `ollama pull llama3.2` |
| Out of memory | Use `WHISPER_MODEL=tiny` and increase `FRAME_INTERVAL_SECONDS` |
| No output generated | Check `input/` folder has supported video files (.mp4, .avi, .mov, .mkv) |
| Slow processing | Enable debug mode or reduce frame interval |
| GPU not detected | Set `HARDWARE_TYPE=cpu` in `.env` as fallback |

## Contributing

Contributions are welcome. Please read the [contributing guidelines](https://github.com/unesco/.github/blob/main/CONTRIBUTING.md) before submitting a pull request.

## License

This project is licensed under the [MIT License](LICENSE).

## Credits

- [Ollama](https://ollama.ai/) — Local LLM inference
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — Audio transcription
- [LLaVA](https://llava-vl.github.io/) — Vision-language model
- [Llama 3.2](https://ai.meta.com/llama/) — Text generation model
- [MoviePy](https://zulko.github.io/moviepy/) — Video processing
- [OpenCV](https://opencv.org/) — Frame extraction

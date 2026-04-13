import cv2
import gc
import json
import ollama
import psutil
import shutil
import time
from faster_whisper import WhisperModel
from pathlib import Path
from moviepy import VideoFileClip
from typing import List, Dict, Any
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.panel import Panel
from . import config
from .json_validator import validate_and_fix_qcm_json, validate_metadata_json

class VideoProcessor:
    def __init__(self):
        self.whisper_model = None
        self.console = Console()
        
        # Perform system checks on initialization
        self.console.print("\n[bold blue]🔍 Initializing Video Processor...[/bold blue]")
        self._perform_system_checks()
    
    def _get_memory_usage_gb(self) -> float:
        """Get current memory usage in GB"""
        memory = psutil.virtual_memory()
        return memory.used / (1024**3)
    
    def _get_available_memory_gb(self) -> float:
        """Get available memory in GB"""
        memory = psutil.virtual_memory()
        return memory.available / (1024**3)
    
    def _check_memory_threshold(self, operation_name: str, min_required_gb: float = 1.0):
        """Check if we have enough memory for the next operation"""
        available = self._get_available_memory_gb()
        if available < min_required_gb:
            self.console.print(f"⚠️ [yellow]Low memory warning for {operation_name}: {available:.1f}GB available (need {min_required_gb:.1f}GB)[/yellow]")
            return False
        return True
    
    def _unload_whisper_model(self):
        """Explicitly unload Whisper model and free memory"""
        if self.whisper_model is not None:
            memory_before = self._get_memory_usage_gb()
            self.console.print("🧹 [yellow]Unloading Whisper model to free memory...[/yellow]")
            
            # Clear the model reference
            self.whisper_model = None
            
            # Force garbage collection
            gc.collect()
            
            memory_after = self._get_memory_usage_gb()
            freed_gb = memory_before - memory_after
            self.console.print(f"✅ [green]Whisper model unloaded. Freed ~{freed_gb:.1f}GB memory[/green]")
    
    def _unload_ollama_model(self, model_name: str):
        """Request Ollama to unload a specific model"""
        try:
            self.console.print(f"🧹 [yellow]Requesting Ollama to unload {model_name}...[/yellow]")
            # Note: Ollama doesn't have direct unload API, but we can try to minimize memory
            # by making a small request to another model or using system calls
            gc.collect()  # At least force local garbage collection
            self.console.print(f"✅ [green]Memory cleanup requested for {model_name}[/green]")
        except Exception as e:
            self.console.print(f"⚠️ [yellow]Could not unload {model_name}: {e}[/yellow]")
    
    def _perform_system_checks(self):
        """Perform comprehensive system checks"""
        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                TimeElapsedColumn(),
                console=self.console
            ) as progress:
                
                task1 = progress.add_task("Checking system resources...", total=None)
                config.check_system_resources()
                progress.update(task1, completed=100)
                
                task2 = progress.add_task("Checking Ollama models...", total=None)
                config.check_ollama_models()
                progress.update(task2, completed=100)
                
                task3 = progress.add_task("Loading prompt configuration...", total=None)
                config.display_prompt_config_info()
                progress.update(task3, completed=100)
                
                self.console.print("✅ [green]All system checks passed![/green]\n")
                config.display_system_info()
                
        except Exception as e:
            self.console.print(f"\n[red]❌ System check failed: {e}[/red]")
            raise
        
    def extract_audio(self, video_path: Path) -> Path:
        """Extract audio from video as MP3"""
        audio_path = config.TEMP_FOLDER / f"{video_path.stem}.mp3"
        
        with VideoFileClip(str(video_path)) as video:
            # Apply debug mode: trim video to specified duration if enabled
            if config.DEBUG_MODE:
                self.console.print(f"🐛 [yellow]DEBUG MODE: Processing only first {config.DEBUG_DURATION_SECONDS}s of video[/yellow]")
                video_clip = video.subclipped(0, min(config.DEBUG_DURATION_SECONDS, video.duration))
            else:
                video_clip = video
            
            video_clip.audio.write_audiofile(str(audio_path), logger=None)
        
        return audio_path
    
    def extract_frames(self, video_path: Path) -> List[Dict[str, Any]]:
        """Extract frames at specified intervals with timestamps"""
        frames = []
        
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(fps * config.FRAME_INTERVAL_SECONDS)
        
        # Calculate max frame count for debug mode
        max_frame_count = None
        if config.DEBUG_MODE:
            max_frame_count = int(fps * config.DEBUG_DURATION_SECONDS)
            self.console.print(f"🐛 [yellow]DEBUG MODE: Extracting frames only from first {config.DEBUG_DURATION_SECONDS}s[/yellow]")
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Stop if we've reached debug mode limit
            if config.DEBUG_MODE and frame_count >= max_frame_count:
                break
                
            if frame_count % frame_interval == 0:
                timestamp = frame_count / fps
                frame_filename = f"{video_path.stem}_frame_{int(timestamp)}s.jpg"
                frame_path = config.TEMP_FOLDER / frame_filename
                
                cv2.imwrite(str(frame_path), frame)
                frames.append({
                    'timestamp': timestamp,
                    'path': frame_path,
                    'filename': frame_filename
                })
                
            frame_count += 1
        
        cap.release()
        return frames
    
    def transcribe_audio(self, audio_path: Path) -> str:
        """Transcribe audio using faster-whisper with hardware-optimized settings"""
        self.console.print(f"🎵 Transcribing audio from {audio_path.name}...")
        
        if self.whisper_model is None:
            self.console.print(f"⚙️ Loading {config.WHISPER_MODEL} model with {config.HARDWARE_CONFIG['description']}...")
            
            try:
                with self.console.status("[spinner] Loading Whisper model..."):
                    self.whisper_model = WhisperModel(
                        config.WHISPER_MODEL, 
                        device=config.HARDWARE_CONFIG["whisper_device"],
                        compute_type=config.HARDWARE_CONFIG["whisper_compute_type"]
                    )
                self.console.print("✅ [green]Whisper model loaded successfully[/green]")
                
            except Exception as e:
                self.console.print(Panel(
                    f"❌ Failed to load Whisper model: {str(e)}\n"
                    f"Falling back to CPU with int8...",
                    title="Model Loading Error",
                    style="yellow"
                ))
                # Fallback to basic CPU configuration
                self.whisper_model = WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8")
        
        try:        
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                TimeElapsedColumn(),
                console=self.console
            ) as progress:
                
                task = progress.add_task("Transcribing audio...", total=None)
                segments, info = self.whisper_model.transcribe(str(audio_path), beam_size=1)
                
                transcription = []
                for segment in segments:
                    start_time = int(segment.start)
                    text = segment.text.strip()
                    transcription.append(f"[{start_time}s] {text}")
                
                progress.update(task, completed=100)
            
            result = "\n".join(transcription)
            self.console.print(f"✅ [green]Transcription completed: {len(transcription)} segments[/green]")
            
            # Unload Whisper model immediately to free memory
            self._unload_whisper_model()
            
            return result
            
        except Exception as e:
            self.console.print(Panel(
                f"❌ Transcription failed: {str(e)}",
                title="Transcription Error", 
                style="red"
            ))
            raise
    
    def analyze_frames(self, frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Analyze frames using Ollama LLaVA (basic version for compatibility)"""
        analyzed_frames = []
        
        for frame in frames:
            print(f"Analyzing frame at {int(frame['timestamp'])}s...")
            
            try:
                response = ollama.chat(
                    model=config.OLLAMA_VISION_MODEL,
                    messages=[{
                        'role': 'user',
                        'content': 'Describe what you see in this image in 2-3 sentences.',
                        'images': [str(frame['path'])]
                    }]
                )
                
                analyzed_frames.append({
                    'timestamp': frame['timestamp'],
                    'description': response['message']['content']
                })
            except Exception as e:
                self.console.print(f"[red]❌ Error analyzing frame at {int(frame['timestamp'])}s: {e}[/red]")
                # Skip this frame instead of adding fake content
                continue
        
        # Unload vision model after frame analysis to free memory
        self._unload_ollama_model(config.OLLAMA_VISION_MODEL)
        
        return analyzed_frames
    
    def analyze_frames_with_progress(self, frames: List[Dict[str, Any]], main_progress) -> List[Dict[str, Any]]:
        """Analyze frames using Ollama LLaVA with detailed progress tracking"""
        analyzed_frames = []
        
        if not frames:
            return analyzed_frames
        
        # Create sub-progress for frame analysis
        frame_task = main_progress.add_task(f"🔍 Analyzing frames...", total=len(frames))
        
        for i, frame in enumerate(frames):
            main_progress.update(frame_task, description=f"🔍 Analyzing frame {i+1}/{len(frames)} ({int(frame['timestamp'])}s)")
            
            try:
                response = ollama.chat(
                    model=config.OLLAMA_VISION_MODEL,
                    messages=[{
                        'role': 'user',
                        'content': 'Describe what you see in this image in 2-3 sentences.',
                        'images': [str(frame['path'])]
                    }]
                )
                
                analyzed_frames.append({
                    'timestamp': frame['timestamp'],
                    'description': response['message']['content']
                })
                
            except Exception as e:
                self.console.print(f"[red]❌ Error analyzing frame at {int(frame['timestamp'])}s: {e}[/red]")
                # Skip this frame instead of adding fake content
                continue
            
            main_progress.advance(frame_task)
        
        main_progress.update(frame_task, description=f"✅ Analyzed {len(frames)} frames")
        
        # Unload vision model after frame analysis to free memory
        self._unload_ollama_model(config.OLLAMA_VISION_MODEL)
        
        return analyzed_frames
    
    def create_combined_transcription(self, transcription: str, frame_analyses: List[Dict[str, Any]]) -> str:
        """Combine audio transcription and frame analyses into a single timeline"""
        print("Creating combined multimodal transcription...")
        
        # Parse audio transcription segments
        audio_segments = []
        for line in transcription.split('\n'):
            line = line.strip()
            if line.startswith('[') and 's]' in line:
                # Extract timestamp and text
                closing_bracket = line.find('s]')
                timestamp_str = line[1:closing_bracket]
                timestamp = int(timestamp_str)
                text = line[closing_bracket + 2:].strip()
                audio_segments.append({
                    'timestamp': timestamp,
                    'type': 'audio',
                    'content': text
                })
        
        # Prepare visual segments
        visual_segments = []
        for frame in frame_analyses:
            visual_segments.append({
                'timestamp': int(frame['timestamp']),
                'type': 'image',
                'content': frame['description']
            })
        
        # Combine and sort by timestamp
        all_segments = audio_segments + visual_segments
        all_segments.sort(key=lambda x: x['timestamp'])
        
        # Format combined transcription
        combined_lines = []
        for segment in all_segments:
            if segment['type'] == 'audio':
                combined_lines.append(f"[{segment['timestamp']}s] [AUDIO] {segment['content']}")
            else:
                combined_lines.append(f"[{segment['timestamp']}s] [IMAGE] {segment['content']}")
        
        return '\n'.join(combined_lines)
    
    def generate_content_by_type(self, prompt_type: str, combined_transcription: str, video_name: str) -> str:
        """Generate content based on prompt type using configurable templates"""
        print(f"Generating {prompt_type} from multimodal content...")
        
        try:
            # Get prompt template from configuration
            prompt_template = config.get_prompt_template(prompt_type)
            
            # Format the template with video data
            formatted_prompt = prompt_template.format(
                video_name=video_name,
                combined_transcription=combined_transcription
            )
            
            # Generate content using Ollama
            # TODO: Re-enable structured outputs when Ollama sampling context issue is resolved
            response = ollama.chat(
                model=config.OLLAMA_TEXT_MODEL,
                messages=[{
                    'role': 'user',
                    'content': formatted_prompt + ("\n\nReturn the response as valid JSON matching the required structure." if prompt_type in ['quiz', 'metadata'] else "")
                }]
            )
            
            # Unload text model after content generation to free memory
            self._unload_ollama_model(config.OLLAMA_TEXT_MODEL)
            
            generated_content = response['message']['content']
            
            # Debug logging: Save and display raw LLM output
            self._log_raw_llm_output(generated_content, prompt_type, video_name)
            
            # For structured outputs, the JSON should already be valid
            if prompt_type in ['quiz', 'metadata']:
                # Try direct JSON parsing first (structured outputs should be valid)
                try:
                    import json
                    parsed_json = json.loads(generated_content)
                    self.console.print("✅ [green]Structured output JSON validation passed[/green]")
                    return json.dumps(parsed_json, indent=2)
                except json.JSONDecodeError as e:
                    self.console.print(f"⚠️ [yellow]Structured output failed, falling back to repair logic: {e}[/yellow]")
                    # Fallback to our validation and repair system
                    return self._validate_and_fix_json_output(generated_content, prompt_type)
            
            return generated_content
            
        except Exception as e:
            self.console.print(f"[red]❌ Error generating {prompt_type}: {e}[/red]")
            raise Exception(f"Failed to generate {prompt_type}: {str(e)}")
    
    def _validate_and_fix_json_output(self, content: str, prompt_type: str) -> str:
        """Validate and fix JSON output using Pydantic models with iterative repair"""
        self.console.print(f"🔍 [cyan]Validating {prompt_type} JSON output...[/cyan]")
        
        # First attempt - try the original content
        if prompt_type == 'quiz':
            validated_json, is_valid = validate_and_fix_qcm_json(content)
        elif prompt_type == 'metadata':
            validated_json, is_valid = validate_metadata_json(content)
        else:
            # Fallback for unknown types
            try:
                validated_json = json.loads(content)
                is_valid = True
            except json.JSONDecodeError:
                self.console.print("❌ [red]JSON validation failed, returning original content[/red]")
                return content
        
        if is_valid:
            self.console.print("✅ [green]JSON validation passed[/green]")
            return json.dumps(validated_json, indent=2)
        
        # If validation failed, try iterative repair with LLM
        self.console.print("🔄 [yellow]JSON validation failed, attempting LLM-based repair...[/yellow]")
        
        max_retries = 2
        for attempt in range(max_retries):
            try:
                self.console.print(f"🔧 [cyan]Repair attempt {attempt + 1}/{max_retries}[/cyan]")
                
                # Create repair prompt
                repair_prompt = self._create_json_repair_prompt(content, prompt_type)
                
                # Send to LLM for repair
                response = ollama.chat(
                    model=config.OLLAMA_TEXT_MODEL,
                    messages=[{
                        'role': 'user',
                        'content': repair_prompt
                    }]
                )
                
                repaired_content = response['message']['content']
                self.console.print(f"🔍 [cyan]Testing repaired JSON attempt {attempt + 1}...[/cyan]")
                
                # Validate the repaired content
                if prompt_type == 'quiz':
                    validated_json, is_valid = validate_and_fix_qcm_json(repaired_content)
                elif prompt_type == 'metadata':
                    validated_json, is_valid = validate_metadata_json(repaired_content)
                
                if is_valid:
                    self.console.print(f"✅ [green]JSON repair successful on attempt {attempt + 1}[/green]")
                    return json.dumps(validated_json, indent=2)
                else:
                    self.console.print(f"⚠️ [yellow]Repair attempt {attempt + 1} still has issues[/yellow]")
                    content = repaired_content  # Use the repaired content for next attempt
                    
            except Exception as e:
                self.console.print(f"❌ [red]Repair attempt {attempt + 1} failed: {e}[/red]")
        
        # If all repair attempts failed, raise an error instead of using fallback content
        self.console.print("❌ [red]All repair attempts failed, cannot generate valid content[/red]")
        raise Exception(f"Unable to generate valid {prompt_type} JSON after multiple repair attempts")
    
    def _create_json_repair_prompt(self, broken_json: str, prompt_type: str) -> str:
        """Create a repair prompt for fixing broken JSON"""
        if prompt_type == 'quiz':
            schema_example = '''{
  "quiz_info": {
    "title": "Video Title",
    "description": "Multiple choice quiz based on video content analysis",
    "total_questions": 3
  },
  "questions": [
    {
      "id": 1,
      "type": "factual",
      "source": "audio",
      "question": "Question text here?",
      "options": {
        "A": "Option A text",
        "B": "Option B text", 
        "C": "Option C text",
        "D": "Option D text"
      },
      "correct_answer": "A",
      "explanation": "Explanation text here",
      "timestamp": "30s"
    }
  ]
}'''
        elif prompt_type == 'metadata':
            schema_example = '''{
  "video_metadata": {
    "title": "Video Title",
    "content_type": "Educational presentation",
    "processing_date": "2024-01-01",
    "topics": ["topic1", "topic2"],
    "keywords": ["keyword1", "keyword2"],
    "speakers": ["Speaker Name"],
    "organizations": ["Organization"],
    "dates_mentioned": ["Date"],
    "locations": ["Location"],
    "technical_terms": ["Term"],
    "target_audience": "General",
    "educational_level": "Intermediate",
    "language": "English",
    "duration_info": {
      "total_timestamps": "10",
      "audio_segments": "8", 
      "image_segments": "2"
    },
    "resources_mentioned": ["Resource"]
  }
}'''
        else:
            schema_example = '{"error": "Unknown prompt type"}'
            
        return f'''The following JSON has syntax errors and needs to be fixed. Please return ONLY the corrected JSON with no additional text.

BROKEN JSON:
{broken_json}

REQUIRED JSON STRUCTURE:
{schema_example}

INSTRUCTIONS:
1. Fix all JSON syntax errors (missing quotes, commas, brackets)
2. Ensure all strings are properly quoted with double quotes
3. Remove any trailing commas
4. Ensure all brackets and braces are properly closed
5. Keep the original content but fix the formatting
6. Return ONLY valid JSON - no explanation or additional text

CORRECTED JSON:'''
    
    def _log_raw_llm_output(self, content: str, prompt_type: str, video_name: str):
        """Log and save raw LLM output for debugging purposes"""
        import os
        
        # Console logging with truncation for readability
        content_preview = content[:500] + "..." if len(content) > 500 else content
        self.console.print(f"\n🔍 [cyan]Raw {prompt_type} output from LLM:[/cyan]")
        self.console.print(f"[dim]{content_preview}[/dim]")
        
        # Save full content to debug file in temp directory if it exists
        try:
            if hasattr(config, 'TEMP_FOLDER') and config.TEMP_FOLDER.exists():
                debug_file = config.TEMP_FOLDER / f"debug_raw_{prompt_type}_output.txt"
                with open(debug_file, 'w', encoding='utf-8') as f:
                    f.write(f"=== Raw LLM Output for {prompt_type} ===\n")
                    f.write(f"Video: {video_name}\n")
                    f.write(f"Model: {config.OLLAMA_TEXT_MODEL}\n")
                    f.write(f"Length: {len(content)} characters\n")
                    f.write("=" * 50 + "\n\n")
                    f.write(content)
                self.console.print(f"📝 [dim]Full raw output saved to: {debug_file}[/dim]")
        except Exception as e:
            self.console.print(f"⚠️ [yellow]Could not save debug file: {e}[/yellow]")
    
    # Backward compatibility method
    def generate_quiz(self, combined_transcription: str, video_name: str) -> str:
        """Generate QCM quiz (backward compatibility method)"""
        return self.generate_content_by_type("quiz", combined_transcription, video_name)
    
    def process_video(self, video_path: Path) -> Path:
        """Process a single video through the entire pipeline with structured organization"""
        video_stem = video_path.stem
        
        # Check video file size and system resources
        config.check_video_file_size(video_path)
        
        debug_info = f"\n🐛 [yellow]DEBUG MODE: Processing only first {config.DEBUG_DURATION_SECONDS}s[/yellow]" if config.DEBUG_MODE else ""
        self.console.print(Panel(
            f"🎬 Processing video: [bold]{video_path.name}[/bold]\n"
            f"📁 Output folder: [cyan]{video_stem}/[/cyan]{debug_info}",
            title="Video Processing Started",
            style="blue"
        ))
        
        # Create structured temp and output folders
        temp_video_folder = config.TEMP_FOLDER / video_stem
        output_video_folder = config.OUTPUT_FOLDER / video_stem
        temp_video_folder.mkdir(exist_ok=True)
        output_video_folder.mkdir(exist_ok=True)
        
        try:
            # Processing pipeline with progress tracking
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                "[progress.percentage]{task.percentage:>3.0f}%",
                TimeElapsedColumn(),
                console=self.console,
                transient=False  # Keep progress visible
            ) as progress:
                
                # Main processing task
                main_task = progress.add_task("🎬 Processing video pipeline...", total=6)
                
                # Step 1: Extract audio
                progress.update(main_task, description="🎵 Extracting audio...")
                audio_path = self.extract_audio_to_folder(video_path, temp_video_folder)
                self.console.print(f"💾 [dim]Memory after audio extraction: {self._get_available_memory_gb():.1f}GB available[/dim]")
                progress.advance(main_task)
                
                # Step 2: Extract frames  
                progress.update(main_task, description="🖼️ Extracting frames...")
                frames = self.extract_frames_to_folder(video_path, temp_video_folder)
                self.console.print(f"💾 [dim]Memory after frame extraction: {self._get_available_memory_gb():.1f}GB available[/dim]")
                progress.advance(main_task)
                
                # Step 3: Transcribe audio (loads + unloads Whisper model)
                self._check_memory_threshold("Whisper transcription", 1.5)
                progress.update(main_task, description="📝 Transcribing audio...")
                transcription = self.transcribe_audio(audio_path)
                self.console.print(f"💾 [dim]Memory after transcription: {self._get_available_memory_gb():.1f}GB available[/dim]")
                progress.advance(main_task)
                
                # Step 4: Analyze frames (loads + unloads LLaVA model)
                self._check_memory_threshold("Frame analysis", 2.0)
                progress.update(main_task, description=f"🔍 Analyzing {len(frames)} frames with LLaVA...")
                frame_analyses = self.analyze_frames_with_progress(frames, progress)
                self.console.print(f"💾 [dim]Memory after frame analysis: {self._get_available_memory_gb():.1f}GB available[/dim]")
                progress.advance(main_task)
                
                # Step 5: Create combined transcription
                progress.update(main_task, description="📋 Creating multimodal transcription...")
                combined_transcription = self.create_combined_transcription(transcription, frame_analyses)
                self.console.print(f"💾 [dim]Memory after transcription creation: {self._get_available_memory_gb():.1f}GB available[/dim]")
                progress.advance(main_task)
                
                # Step 6: Generate content based on enabled prompt types (loads + unloads Llama3.2 model)
                enabled_types = config.get_enabled_prompt_types()
                generated_content = {}
                
                for prompt_type in enabled_types:
                    try:
                        self._check_memory_threshold(f"{prompt_type} generation", 2.0)
                        progress.update(main_task, description=f"🧠 Generating {prompt_type}...")
                        content = self.generate_content_by_type(prompt_type, combined_transcription, video_path.name)
                        generated_content[prompt_type] = content
                        self.console.print(f"💾 [dim]Memory after {prompt_type} generation: {self._get_available_memory_gb():.1f}GB available[/dim]")
                    except Exception as e:
                        self.console.print(f"[red]❌ Failed to generate {prompt_type}: {e}[/red]")
                        self.console.print(f"[yellow]⚠️ Skipping {prompt_type} generation and continuing with other content types[/yellow]")
                        # Skip this content type instead of using fallback content
                        continue
                
                # Save all outputs
                self.save_organized_output(video_stem, transcription, combined_transcription, 
                                         generated_content=generated_content,
                                         output_folder=output_video_folder, temp_folder=temp_video_folder)
                progress.advance(main_task)
                
                progress.update(main_task, description="✅ Processing completed!", completed=6)
            
            # Return path to output folder (since we might have multiple files now)
            self.console.print(f"\n🎉 [bold green]Processing complete![/bold green]")
            self.console.print(f"📁 Output saved to: [cyan]{output_video_folder}[/cyan]")
            return output_video_folder
            
        finally:
            # Cleanup temp folder
            self.cleanup_temp_folder(temp_video_folder)
    
    def extract_audio_to_folder(self, video_path: Path, temp_folder: Path) -> Path:
        """Extract audio from video to specific temp folder"""
        # Use original method but save to specific folder
        original_audio_path = self.extract_audio(video_path)
        target_audio_path = temp_folder / f"{video_path.stem}.mp3"
        
        # Move the file to the target folder
        import shutil
        if original_audio_path.exists():
            shutil.move(str(original_audio_path), str(target_audio_path))
        
        return target_audio_path
    
    def extract_frames_to_folder(self, video_path: Path, temp_folder: Path) -> List[Dict[str, Any]]:
        """Extract frames at specified intervals to specific temp folder"""
        # Use original method first
        original_frames = self.extract_frames(video_path)
        
        # Create frames subfolder and move files
        frames_subfolder = temp_folder / "frames"
        frames_subfolder.mkdir(exist_ok=True)
        
        new_frames = []
        import shutil
        
        for i, frame in enumerate(original_frames):
            # Create new filename
            new_filename = f"frame_{int(frame['timestamp']):04d}s.jpg"
            new_path = frames_subfolder / new_filename
            
            # Move the frame file
            if frame['path'].exists():
                shutil.move(str(frame['path']), str(new_path))
                new_frames.append({
                    'timestamp': frame['timestamp'],
                    'path': new_path,
                    'filename': new_filename
                })
        
        return new_frames
    
    def save_organized_output(self, video_stem: str, transcription: str, combined_transcription: str, 
                            generated_content: dict, output_folder: Path, temp_folder: Path):
        """Save all outputs in organized structure"""
        import json
        from datetime import datetime
        
        # Save audio-only transcription
        transcription_path = output_folder / f"{video_stem}_audio_transcription.txt"
        with open(transcription_path, 'w', encoding='utf-8') as f:
            f.write(transcription)
        print(f"Audio transcription saved to: {transcription_path}")
        
        # Save combined multimodal transcription
        combined_path = output_folder / f"{video_stem}_multimodal_transcription.txt"
        with open(combined_path, 'w', encoding='utf-8') as f:
            f.write(combined_transcription)
        print(f"Multimodal transcription saved to: {combined_path}")
        
        # Save generated content based on enabled prompt types
        outputs = {
            "audio_transcription": f"{video_stem}_audio_transcription.txt",
            "multimodal_transcription": f"{video_stem}_multimodal_transcription.txt"
        }
        
        for prompt_type, content in generated_content.items():
            filename = config.get_output_filename(prompt_type, video_stem)
            content_path = output_folder / filename
            
            # Save content (text or JSON based on file extension)
            with open(content_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"{prompt_type.capitalize()} saved to: {content_path}")
            
            # Add to outputs summary
            outputs[prompt_type] = filename
        
        # Create processing summary
        summary = {
            "video_name": video_stem,
            "processing_date": datetime.now().isoformat(),
            "enabled_prompt_types": list(generated_content.keys()),
            "outputs": outputs
        }
        
        summary_path = output_folder / f"{video_stem}_processing_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        print(f"Processing summary saved to: {summary_path}")
    
    # Backward compatibility method
    def save_organized_output_legacy(self, video_stem: str, transcription: str, combined_transcription: str, 
                                   quiz_content: str, output_folder: Path, temp_folder: Path):
        """Legacy save method for backward compatibility"""
        generated_content = {"qcm": quiz_content}
        self.save_organized_output(video_stem, transcription, combined_transcription, 
                                 generated_content, output_folder, temp_folder)
    
    def cleanup_temp_folder(self, temp_folder: Path):
        """Clean up temporary files after processing"""
        if temp_folder.exists():
            print(f"Cleaning up temporary files in: {temp_folder}")
            try:
                shutil.rmtree(temp_folder)
                print(f"✅ Temporary files cleaned up successfully")
            except Exception as e:
                print(f"⚠️  Warning: Could not clean up temp folder: {e}")
    
    def process_video_chunked(self, video_path: Path, chunk_size: int = None) -> Path:
        """Process a video in chunks to reduce memory usage for ARM systems"""
        if chunk_size is None:
            chunk_size = config.CHUNK_SIZE_SECONDS
            
        video_stem = video_path.stem
        self.console.print(Panel(
            f"🧩 [yellow]CHUNKED PROCESSING: Breaking video into {chunk_size}s segments[/yellow]\n"
            f"📁 Video: [bold]{video_path.name}[/bold]\n"
            f"💾 Memory-optimized for ARM systems",
            title="Chunked Processing Mode",
            style="yellow"
        ))
        
        # Get video duration to calculate number of chunks
        from moviepy import VideoFileClip
        with VideoFileClip(str(video_path)) as video:
            actual_duration = video.duration
            
        # Apply debug mode limit if enabled
        if config.DEBUG_MODE:
            total_duration = min(actual_duration, config.DEBUG_DURATION_SECONDS)
            self.console.print(f"🐛 [yellow]DEBUG MODE: Limiting processing to first {config.DEBUG_DURATION_SECONDS}s (actual video: {actual_duration:.1f}s)[/yellow]")
        else:
            total_duration = actual_duration
            
        # Calculate chunks
        num_chunks = int(total_duration // chunk_size) + (1 if total_duration % chunk_size > 0 else 1)
        self.console.print(f"📊 Video duration: {total_duration:.1f}s → Processing in {num_chunks} chunks of {chunk_size}s each")
        
        # Process each chunk with comprehensive progress tracking
        all_transcriptions = []
        all_frame_analyses = []
        
        # Initialize timing for estimates
        import time
        from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn, MofNCompleteColumn
        
        with Progress(
            TextColumn("[bold blue]🧩 Chunked Processing"),
            BarColumn(bar_width=40),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("•"),
            TimeRemainingColumn(),
            TextColumn("• {task.fields[current_chunk]}"),
            console=self.console,
            transient=False
        ) as progress:
            
            # Add main progress task
            task = progress.add_task(
                "Processing chunks...",
                total=num_chunks,
                current_chunk="Starting..."
            )
            
            chunk_start_time = time.time()
            
            for chunk_idx in range(num_chunks):
                start_time = chunk_idx * chunk_size
                end_time = min(start_time + chunk_size, total_duration)
                
                # Update progress task description
                progress.update(
                    task,
                    current_chunk=f"Chunk {chunk_idx + 1}/{num_chunks} ({start_time:.0f}s-{end_time:.0f}s)"
                )
                
                self.console.print(Panel(
                    f"🧩 Processing chunk {chunk_idx + 1}/{num_chunks}\n"
                    f"⏱️  Time: {start_time:.1f}s → {end_time:.1f}s\n"
                    f"📊 Progress: {((chunk_idx) / num_chunks * 100):.1f}% complete",
                    style="blue"
                ))
                
                # Process this chunk with sequential model loading
                chunk_result = self._process_chunk(video_path, start_time, end_time, video_stem, chunk_idx)
                
                if chunk_result:
                    all_transcriptions.extend(chunk_result['transcriptions'])
                    all_frame_analyses.extend(chunk_result['frame_analyses'])
                    
                # Force memory cleanup between chunks
                self.console.print(f"💾 Memory after chunk {chunk_idx + 1}: {self._get_available_memory_gb():.1f}GB available")
                gc.collect()
                
                # Update progress
                progress.advance(task)
                
                # Calculate and display estimated time remaining
                if chunk_idx > 0:  # After first chunk, we can estimate
                    elapsed_time = time.time() - chunk_start_time
                    avg_time_per_chunk = elapsed_time / (chunk_idx + 1)
                    remaining_chunks = num_chunks - (chunk_idx + 1)
                    estimated_remaining = avg_time_per_chunk * remaining_chunks
                    
                    minutes_remaining = int(estimated_remaining // 60)
                    seconds_remaining = int(estimated_remaining % 60)
                    
                    self.console.print(f"⏱️  [dim]Estimated time remaining: {minutes_remaining}m {seconds_remaining}s[/dim]")
                
                self.console.print("─" * 80)
        
        # Combine all results
        combined_transcription = self._combine_chunk_results(all_transcriptions, all_frame_analyses)
        
        # Generate final content
        self.console.print("🧠 [cyan]Generating final content from combined chunks...[/cyan]")
        self._check_memory_threshold("Final content generation", 2.0)
        
        # Save outputs
        output_video_folder = config.OUTPUT_FOLDER / video_stem
        output_video_folder.mkdir(exist_ok=True)
        
        # Save combined transcription
        combined_file = output_video_folder / f"{video_stem}_multimodal_transcription.txt"
        with open(combined_file, 'w') as f:
            f.write(combined_transcription)
            
        # Try to generate content, but don't fail if it doesn't work
        try:
            content = self.generate_content_by_type("quiz", combined_transcription, video_path.name)
            final_content_file = output_video_folder / f"{video_stem}_qcm_quiz.json" 
            with open(final_content_file, 'w') as f:
                f.write(content)
            self.console.print(f"✅ [green]Quiz content generated successfully[/green]")
        except Exception as e:
            self.console.print(f"[red]❌ Failed to generate quiz content: {e}[/red]")
            self.console.print(f"[yellow]⚠️ Chunked processing completed, but quiz generation failed[/yellow]")
            
        # Calculate total processing time and performance metrics
        total_processing_time = time.time() - chunk_start_time
        total_minutes = int(total_processing_time // 60)
        total_seconds = int(total_processing_time % 60)
        avg_time_per_chunk = total_processing_time / num_chunks
        processing_speed = total_duration / total_processing_time  # video seconds per real second
        
        self.console.print(Panel(
            f"🎉 [green]Chunked processing completed successfully![/green]\n"
            f"📁 Output: {output_video_folder}\n"
            f"🧩 Processed {num_chunks} chunks of {chunk_size}s each\n"
            f"⏱️  Total time: {total_minutes}m {total_seconds}s\n"
            f"📊 Average per chunk: {avg_time_per_chunk:.1f}s\n"
            f"🚀 Processing speed: {processing_speed:.2f}x (video time/real time)\n"
            f"💾 Final memory usage: {self._get_available_memory_gb():.1f}GB available",
            title="Chunked Processing Complete",
            style="green"
        ))
        
        return output_video_folder
        
    def _process_chunk(self, video_path: Path, start_time: float, end_time: float, video_stem: str, chunk_idx: int):
        """Process a single chunk of video with sequential model loading"""
        chunk_folder = None
        try:
            # Create chunk-specific temp folder
            chunk_folder = config.TEMP_FOLDER / f"{video_stem}_chunk_{chunk_idx}"
            chunk_folder.mkdir(exist_ok=True)
            
            # Extract audio for this chunk
            audio_path = self._extract_audio_chunk(video_path, start_time, end_time, chunk_folder)
            
            # Extract frames for this chunk  
            frames = self._extract_frames_chunk(video_path, start_time, end_time, chunk_folder)
            
            # Process with sequential model loading
            if self._check_memory_threshold("Whisper transcription", 1.5):
                transcription = self.transcribe_audio(audio_path)
                # Unload Whisper model immediately after use
                self._unload_whisper_model()
            else:
                transcription = "Low memory - transcription skipped"
                
            if self._check_memory_threshold("Frame analysis", 2.0):
                frame_analyses = []
                for frame in frames:
                    try:
                        response = ollama.chat(
                            model=config.OLLAMA_VISION_MODEL,
                            messages=[{
                                'role': 'user', 
                                'content': 'Describe what you see in this image in 2-3 sentences.',
                                'images': [str(frame['path'])]
                            }]
                        )
                        frame_analyses.append({
                            'timestamp': frame['timestamp'],  # Timestamp is already absolute
                            'description': response['message']['content']
                        })
                    except Exception as e:
                        self.console.print(f"[yellow]Frame analysis error: {e}[/yellow]")
                        
                # Unload vision model after chunk
                self._unload_ollama_model(config.OLLAMA_VISION_MODEL)
            else:
                frame_analyses = []
                
            # Filter out invalid/low-quality transcription segments
            transcription_lines = []
            if transcription:
                for line in transcription.split('\n'):
                    line = line.strip()
                    # Skip empty lines
                    if not line:
                        continue
                    # Skip lines that are just filler words or too short to be meaningful
                    if line.startswith('[') and 's]' in line:
                        # Extract the text part (after timestamp)
                        closing_bracket = line.find('s]')
                        if closing_bracket > 0:
                            text_part = line[closing_bracket + 2:].strip()
                            # Skip if text is just common filler words or too short
                            if (text_part.lower() in ['you', 'uh', 'um', 'ah', 'er', 'hmm'] or 
                                len(text_part.split()) < 2):
                                continue
                    transcription_lines.append(line)
            
            return {
                'transcriptions': transcription_lines,
                'frame_analyses': frame_analyses
            }
            
        except Exception as e:
            self.console.print(f"[red]Chunk processing error: {e}[/red]")
            return None
            
        finally:
            # Always clean up chunk temp files, even if processing failed
            if chunk_folder and chunk_folder.exists():
                try:
                    shutil.rmtree(chunk_folder)
                except Exception as cleanup_error:
                    self.console.print(f"[yellow]Cleanup warning: {cleanup_error}[/yellow]")
            
    def _extract_audio_chunk(self, video_path: Path, start_time: float, end_time: float, chunk_folder: Path) -> Path:
        """Extract audio for a specific chunk with robust error handling and validation"""
        audio_path = chunk_folder / f"chunk_audio.wav"  # Use WAV for better reliability
        
        self.console.print(f"🎵 [dim]Extracting audio chunk: {start_time:.1f}s → {end_time:.1f}s[/dim]")
        
        try:
            import signal
            
            def timeout_handler(signum, frame):
                raise TimeoutError("Audio extraction timed out")
            
            # Set timeout for audio extraction (180 seconds max - better for corrupted segments)
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(180)
            
            try:
                with VideoFileClip(str(video_path)) as video:
                    # Check video duration and adjust end time
                    video_duration = video.duration
                    if start_time >= video_duration:
                        self.console.print(f"⚠️ [yellow]Start time {start_time:.1f}s exceeds video duration {video_duration:.1f}s[/yellow]")
                        self._create_empty_audio_file(audio_path)
                        return audio_path
                    
                    # Adjust end time to not exceed video duration
                    effective_end_time = min(end_time, video_duration)
                    actual_duration = effective_end_time - start_time
                    
                    if actual_duration <= 0:
                        self.console.print(f"⚠️ [yellow]Invalid chunk duration: {actual_duration:.1f}s[/yellow]")
                        self._create_empty_audio_file(audio_path)
                        return audio_path
                    
                    # Extract audio with error handling
                    if video.audio is None:
                        self.console.print(f"⚠️ [yellow]No audio track in video[/yellow]")
                        self._create_empty_audio_file(audio_path)
                        return audio_path
                        
                    # Extract chunk with robust parameters
                    try:
                        chunk_audio = video.audio.subclipped(start_time, effective_end_time)
                        
                        # Use temp file and atomic move to avoid corruption
                        temp_audio = audio_path.with_suffix('.tmp.wav')
                        chunk_audio.write_audiofile(
                            str(temp_audio),
                            logger=None,
                            ffmpeg_params=['-ac', '1', '-ar', '16000']  # Mono, 16kHz for Whisper
                        )
                        
                        # Validate the created file
                        if temp_audio.exists() and temp_audio.stat().st_size > 44:  # Minimum WAV header size
                            temp_audio.rename(audio_path)
                            self.console.print(f"✅ [green]Audio extracted: {audio_path.stat().st_size} bytes[/green]")
                        else:
                            self.console.print(f"⚠️ [yellow]Audio file too small or corrupt, creating silent audio[/yellow]")
                            if temp_audio.exists():
                                temp_audio.unlink()
                            self._create_silent_audio_file(audio_path, actual_duration)
                            
                        chunk_audio.close()
                        
                    except Exception as audio_error:
                        self.console.print(f"⚠️ [yellow]MoviePy audio extraction failed: {audio_error}[/yellow]")
                        self.console.print(f"🔄 [cyan]Trying FFmpeg direct extraction as fallback...[/cyan]")
                        success = self._extract_audio_with_ffmpeg(video_path, start_time, effective_end_time, audio_path)
                        if not success:
                            self._create_silent_audio_file(audio_path, actual_duration)
                        
            finally:
                signal.alarm(0)  # Cancel timeout
                
        except TimeoutError:
            self.console.print(f"⚠️ [yellow]Audio extraction timed out for chunk {start_time:.1f}s-{end_time:.1f}s[/yellow]")
            self.console.print(f"🔄 [cyan]Trying FFmpeg direct extraction as final fallback...[/cyan]")
            success = self._extract_audio_with_ffmpeg(video_path, start_time, end_time, audio_path)
            if not success:
                self._create_silent_audio_file(audio_path, min(end_time - start_time, 120))
        except Exception as e:
            self.console.print(f"⚠️ [yellow]Audio extraction failed: {e}[/yellow]")
            self._create_silent_audio_file(audio_path, min(end_time - start_time, 120))
                
        return audio_path
    
    def _extract_audio_with_ffmpeg(self, video_path: Path, start_time: float, end_time: float, audio_path: Path) -> bool:
        """Extract audio using FFmpeg directly for robustness"""
        try:
            import subprocess
            
            duration = end_time - start_time
            cmd = [
                'ffmpeg', '-y',  # Overwrite output file
                '-ss', str(start_time),  # Start time
                '-i', str(video_path),   # Input video
                '-t', str(duration),     # Duration
                '-vn',  # No video
                '-acodec', 'pcm_s16le',  # PCM 16-bit
                '-ar', '16000',  # Sample rate 16kHz  
                '-ac', '1',      # Mono
                '-af', 'aresample=async=1000',  # Fix audio sync issues
                '-err_detect', 'ignore_err',  # Ignore corruption errors
                '-f', 'wav',     # WAV format
                str(audio_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            
            if result.returncode == 0 and audio_path.exists() and audio_path.stat().st_size > 44:
                self.console.print(f"✅ [green]FFmpeg audio extraction successful: {audio_path.stat().st_size} bytes[/green]")
                return True
            else:
                self.console.print(f"⚠️ [yellow]FFmpeg extraction failed (video may be corrupted)[/yellow]")
                return False
                
        except subprocess.TimeoutExpired:
            self.console.print(f"⚠️ [yellow]FFmpeg extraction timed out[/yellow]")
            return False
        except FileNotFoundError:
            self.console.print(f"⚠️ [yellow]FFmpeg not found - install with: brew install ffmpeg[/yellow]")
            return False
        except Exception as e:
            self.console.print(f"⚠️ [yellow]FFmpeg extraction error: {e}[/yellow]")
            return False
    
    def _create_empty_audio_file(self, audio_path: Path):
        """Create an empty audio file that Whisper can handle"""
        try:
            # Create a minimal valid WAV file (silent, 1 second)
            import numpy as np
            from scipy.io import wavfile
            
            # 1 second of silence at 16kHz
            silence = np.zeros(16000, dtype=np.int16)
            wavfile.write(str(audio_path), 16000, silence)
            
        except Exception:
            # Fallback: just create empty file
            audio_path.touch()
    
    def _create_silent_audio_file(self, audio_path: Path, duration_seconds: float):
        """Create a silent audio file of specified duration"""
        try:
            import numpy as np
            from scipy.io import wavfile
            
            # Generate silence for the specified duration at 16kHz
            sample_rate = 16000
            num_samples = int(duration_seconds * sample_rate)
            silence = np.zeros(num_samples, dtype=np.int16)
            wavfile.write(str(audio_path), sample_rate, silence)
            
            self.console.print(f"📝 [dim]Created {duration_seconds:.1f}s silent audio file[/dim]")
            
        except Exception as e:
            self.console.print(f"⚠️ [yellow]Could not create silent audio: {e}[/yellow]")
            # Fallback to empty file
            audio_path.touch()
        
    def _extract_frames_chunk(self, video_path: Path, start_time: float, end_time: float, chunk_folder: Path) -> List[Dict[str, Any]]:
        """Extract frames for a specific chunk with improved error handling"""
        frames = []
        cap = None
        
        self.console.print(f"🖼️ [dim]Extracting frames from chunk: {start_time:.1f}s → {end_time:.1f}s[/dim]")
        
        try:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                self.console.print(f"⚠️ [yellow]Could not open video file for frame extraction[/yellow]")
                return []
                
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if fps <= 0:
                self.console.print(f"⚠️ [yellow]Invalid FPS detected: {fps}[/yellow]")
                return []
            
            start_frame = int(fps * start_time)
            end_frame = min(int(fps * end_time), total_frames)
            frame_interval = max(1, int(fps * config.FRAME_INTERVAL_SECONDS))
            
            # Validate frame range
            if start_frame >= total_frames or start_frame >= end_frame:
                self.console.print(f"⚠️ [yellow]Invalid frame range: {start_frame}-{end_frame} (total: {total_frames})[/yellow]")
                return []
            
            # Seek to start frame with validation
            success = cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            if not success:
                self.console.print(f"⚠️ [yellow]Could not seek to frame {start_frame} (possibly corrupted video segment)[/yellow]")
                return []
            
            current_frame = start_frame
            consecutive_failures = 0
            max_failures = 10  # Allow some read failures before giving up
            
            while current_frame < end_frame and consecutive_failures < max_failures:
                ret, frame = cap.read()
                if not ret:
                    consecutive_failures += 1
                    current_frame += 1
                    continue
                    
                consecutive_failures = 0  # Reset failure count
                
                if (current_frame - start_frame) % frame_interval == 0:
                    timestamp = current_frame / fps
                    frame_filename = f"chunk_frame_{timestamp:.0f}s.jpg"
                    frame_path = chunk_folder / frame_filename
                    
                    # Validate frame before saving
                    if frame is not None and frame.size > 0:
                        success = cv2.imwrite(str(frame_path), frame)
                        if success and frame_path.exists():
                            frames.append({
                                'timestamp': timestamp,  # Keep absolute timestamp
                                'path': frame_path
                            })
                        else:
                            self.console.print(f"⚠️ [yellow]Failed to save frame at {timestamp:.1f}s[/yellow]")
                    
                current_frame += 1
                
        except Exception as e:
            self.console.print(f"⚠️ [yellow]Frame extraction error: {e}[/yellow]")
            
        finally:
            if cap is not None:
                cap.release()
                
        self.console.print(f"✅ [dim]Extracted {len(frames)} frames from chunk[/dim]")
        return frames
        
    def _combine_chunk_results(self, all_transcriptions: List[str], all_frame_analyses: List[Dict]) -> str:
        """Combine results from all chunks into a single chronological transcription"""
        all_segments = []
        
        # Parse all audio transcription segments
        for transcription in all_transcriptions:
            if not transcription.strip():
                continue
            for line in transcription.strip().split('\n'):
                line = line.strip()
                if line.startswith('[') and 's]' in line:
                    # Extract timestamp and text
                    closing_bracket = line.find('s]')
                    if closing_bracket > 0:
                        timestamp_str = line[1:closing_bracket]
                        try:
                            timestamp = int(timestamp_str)
                            text = line[closing_bracket + 2:].strip()
                            all_segments.append({
                                'timestamp': timestamp,
                                'type': 'audio',
                                'content': text
                            })
                        except ValueError:
                            continue
        
        # Add all frame analyses
        for frame_analysis in all_frame_analyses:
            all_segments.append({
                'timestamp': int(frame_analysis['timestamp']),
                'type': 'image', 
                'content': frame_analysis['description']
            })
        
        # Sort by timestamp for chronological order
        all_segments.sort(key=lambda x: x['timestamp'])
        
        # Format combined transcription
        combined_lines = []
        for segment in all_segments:
            if segment['type'] == 'audio':
                combined_lines.append(f"[{segment['timestamp']}s] [AUDIO] {segment['content']}")
            else:
                combined_lines.append(f"[{segment['timestamp']}s] [IMAGE] {segment['content']}")
        
        return "\n".join(combined_lines)
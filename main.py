#!/usr/bin/env python3
"""
Video-to-QCM Processing Pipeline - Main Entry Point

This is the main entry point for the Video-to-LLM processing pipeline that converts
video files into structured educational content using multimodal AI models.

The pipeline processes videos through the following stages:
1. Video → MP3 audio extraction (MoviePy)
2. Video → Frame extraction every 30s (OpenCV) 
3. MP3 → Text transcription with timestamps (faster-whisper)
4. Frame analysis with detailed descriptions (Ollama LLaVA)
5. Combined multimodal transcription generation
6. Configurable content generation (QCM, summary, metadata) using Ollama Llama3.2

Features:
- Hardware optimization (CPU/GPU/Apple Silicon)
- Debug mode for faster development cycles
- Rich console interface with progress tracking
- Comprehensive error handling and recovery
- Configurable content generation via JSON templates
- Multiple video format support (.mp4, .avi, .mov, .mkv)

Usage:
    poetry run python main.py              # Process all videos in input/
    poetry run python main.py --debug      # Debug mode (1-minute processing)
    poetry run python main.py --quiz-only  # Generate quizzes from existing transcriptions
    poetry run python main.py --clear      # Clear output and temp folders
"""

import argparse
from pathlib import Path
from src.video_processor import VideoProcessor
from src import config
from rich.console import Console
from rich.panel import Panel
import shutil
import time

console = Console()

def parse_arguments():
    """
    Parse and validate command line arguments.
    
    Supports the following arguments:
    --debug: Enable debug mode for faster development (processes only first 60s of video)
    --clear: Clear output and temp folders, then exit
    --quiz-only: Generate quizzes only from existing transcription files
    
    Returns:
        argparse.Namespace: Parsed arguments with flags
        
    Example:
        args = parse_arguments()
        if args.debug:
            print("Debug mode enabled")
        if args.quiz_only:
            print("Quiz-only mode enabled")
    """
    parser = argparse.ArgumentParser(description="Video-to-QCM Processing Pipeline")
    parser.add_argument(
        "--debug", 
        action="store_true", 
        help=f"Enable debug mode (process only first {config.DEBUG_DURATION_SECONDS}s of video)"
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear output and temp folders, then exit"
    )
    parser.add_argument(
        "--quiz-only",
        action="store_true",
        help="Generate quizzes only from existing transcription files in output folders"
    )
    return parser.parse_args()

def clear_folders():
    """
    Clear output and temp folders with user confirmation.
    
    This function provides a safe way to clean up all generated files
    and temporary processing files from previous pipeline runs.
    
    Returns:
        int: Exit code (0 for success, 1 for cancellation/failure)
    """
    console.print(Panel(
        "🧹 [bold yellow]FOLDER CLEANUP UTILITY[/bold yellow]\n"
        f"This will permanently delete all contents of:\n"
        f"📁 Output folder: [cyan]{config.OUTPUT_FOLDER}[/cyan]\n"
        f"📁 Temp folder: [cyan]{config.TEMP_FOLDER}[/cyan]",
        title="Clear Folders",
        style="yellow"
    ))
    
    # Check what exists
    output_exists = config.OUTPUT_FOLDER.exists()
    temp_exists = config.TEMP_FOLDER.exists()
    
    if not output_exists and not temp_exists:
        console.print("✅ [green]No folders to clean - both output and temp folders are already empty[/green]")
        return 0
    
    # Show what will be deleted
    items_to_delete = []
    total_size = 0
    
    if output_exists:
        output_items = list(config.OUTPUT_FOLDER.iterdir())
        items_to_delete.extend(output_items)
        for item in output_items:
            if item.is_file():
                total_size += item.stat().st_size
            elif item.is_dir():
                for subitem in item.rglob('*'):
                    if subitem.is_file():
                        total_size += subitem.stat().st_size
    
    if temp_exists:
        temp_items = list(config.TEMP_FOLDER.iterdir())
        items_to_delete.extend(temp_items)
        for item in temp_items:
            if item.is_file():
                total_size += item.stat().st_size
            elif item.is_dir():
                for subitem in item.rglob('*'):
                    if subitem.is_file():
                        total_size += subitem.stat().st_size
    
    if items_to_delete:
        total_size_mb = total_size / (1024 * 1024)
        console.print(f"\n📊 [cyan]Found {len(items_to_delete)} items to delete (~{total_size_mb:.1f} MB)[/cyan]")
        
        # List some items as examples
        console.print("\n🗂️  Items to be deleted:")
        for item in items_to_delete[:5]:  # Show first 5 items
            if item.is_file():
                size_mb = item.stat().st_size / (1024 * 1024)
                console.print(f"   📄 {item.name} ({size_mb:.1f} MB)")
            else:
                console.print(f"   📁 {item.name}/")
        
        if len(items_to_delete) > 5:
            console.print(f"   ... and {len(items_to_delete) - 5} more items")
    
    # Ask for confirmation
    console.print(f"\n⚠️  [bold red]This action cannot be undone![/bold red]")
    try:
        response = input("Do you want to proceed? [y/N]: ").strip().lower()
        if response not in ['y', 'yes']:
            console.print("❌ [yellow]Cleanup cancelled by user[/yellow]")
            return 1
    except KeyboardInterrupt:
        console.print("\n❌ [yellow]Cleanup cancelled by user[/yellow]")
        return 1
    
    # Perform cleanup
    try:
        deleted_count = 0
        
        if output_exists:
            for item in config.OUTPUT_FOLDER.iterdir():
                if item.is_file():
                    item.unlink()
                    deleted_count += 1
                elif item.is_dir():
                    shutil.rmtree(item)
                    deleted_count += 1
        
        if temp_exists:
            for item in config.TEMP_FOLDER.iterdir():
                if item.is_file():
                    item.unlink()
                    deleted_count += 1
                elif item.is_dir():
                    shutil.rmtree(item)
                    deleted_count += 1
        
        console.print(Panel(
            f"✅ [bold green]Cleanup completed successfully![/bold green]\n"
            f"🗑️  Deleted {deleted_count} items\n"
            f"💾 Freed ~{total_size_mb:.1f} MB of disk space\n"
            f"📁 Output and temp folders are now clean",
            title="Cleanup Complete",
            style="green"
        ))
        return 0
        
    except Exception as e:
        console.print(f"❌ [red]Error during cleanup: {e}[/red]")
        return 1

def generate_quizzes_only():
    """
    Generate quizzes from existing transcription files in output folders.
    
    This function scans all output folders for multimodal transcription files
    and generates quiz content from them without re-processing videos.
    
    Returns:
        int: Exit code (0 for success, 1 for failure)
    """
    console.print(Panel(
        "🧠 [bold blue]QUIZ-ONLY GENERATION MODE[/bold blue]\n"
        "Generating quizzes from existing transcription files",
        title="Quiz Generation",
        style="blue"
    ))
    
    # Find all multimodal transcription files in output folders
    transcription_files = list(config.OUTPUT_FOLDER.glob('**/*_multimodal_transcription.txt'))
    
    if not transcription_files:
        console.print(f"[red]❌ No transcription files found in {config.OUTPUT_FOLDER}[/red]")
        console.print("[yellow]💡 Run the full pipeline first to generate transcription files[/yellow]")
        return 1
    
    console.print(f"[green]📄 Found {len(transcription_files)} transcription file(s) to process[/green]\n")
    
    try:
        # Initialize processor for content generation
        processor = VideoProcessor()
        
        processed_count = 0
        failed_count = 0
        
        for i, transcription_file in enumerate(transcription_files, 1):
            # Extract video name from transcription filename
            video_name = transcription_file.name.replace('_multimodal_transcription.txt', '')
            output_folder = transcription_file.parent
            
            console.print(f"[bold cyan]Processing {i}/{len(transcription_files)}:[/bold cyan] {video_name}")
            
            try:
                # Read the existing transcription
                with open(transcription_file, 'r', encoding='utf-8') as f:
                    combined_transcription = f.read()
                
                if not combined_transcription.strip():
                    console.print(f"[yellow]⚠️ Empty transcription file, skipping: {transcription_file.name}[/yellow]")
                    continue
                
                start_time = time.time()
                
                # Generate quiz content
                console.print("🧠 [cyan]Generating quiz from existing transcription...[/cyan]")
                quiz_content = processor.generate_content_by_type("quiz", combined_transcription, video_name)
                
                # Save quiz file
                quiz_file = output_folder / f"{video_name}_qcm_quiz.json"
                with open(quiz_file, 'w', encoding='utf-8') as f:
                    f.write(quiz_content)
                
                processing_time = time.time() - start_time
                processed_count += 1
                
                console.print(f"✅ [bold green]Quiz generated:[/bold green] {quiz_file.name}")
                console.print(f"   ⏱️  Generation time: {processing_time:.1f}s")
                console.print(f"   📁 Saved to: {quiz_file}")
                
            except Exception as e:
                console.print(f"❌ [red]Error generating quiz for {video_name}: {e}[/red]")
                failed_count += 1
                continue
            
            console.print("─" * 60)
        
        # Final summary
        console.print(Panel(
            f"🎉 [bold green]Quiz generation completed![/bold green]\n"
            f"✅ Successfully processed: {processed_count} files\n" + 
            (f"❌ Failed: {failed_count} files\n" if failed_count > 0 else "") +
            f"📁 Output location: {config.OUTPUT_FOLDER}",
            title="Generation Complete",
            style="green"
        ))
        
        return 0 if failed_count == 0 else 1
        
    except KeyboardInterrupt:
        console.print("\n[yellow]⚠️  Quiz generation interrupted by user[/yellow]")
        return 1
    except Exception as e:
        console.print(f"\n[red]❌ Quiz generation failed: {e}[/red]")
        return 1

def main():
    """
    Main entry point for the video processing pipeline.
    
    Orchestrates the complete video-to-content generation pipeline:
    1. Parse command line arguments
    2. Initialize VideoProcessor with system checks
    3. Discover video files in input folder
    4. Process each video through the multimodal AI pipeline
    5. Generate configurable content types (QCM, summary, metadata)
    6. Handle errors gracefully and continue processing
    
    Returns:
        int: Exit code (0 for success, 1 for failure)
        
    The function handles:
    - Multiple video formats (.mp4, .avi, .mov, .mkv)
    - Debug mode override via command line
    - Graceful error handling for individual videos
    - Progress tracking and timing information
    - Keyboard interrupt handling
    """
    # Parse command line arguments
    args = parse_arguments()
    
    # Handle clear flag - exit after cleanup
    if args.clear:
        return clear_folders()
    
    # Handle quiz-only flag - generate quizzes from existing transcriptions
    if args.quiz_only:
        return generate_quizzes_only()
    
    # Override config if debug flag is provided
    if args.debug:
        config.DEBUG_MODE = True
        console.print(f"🐛 [bold yellow]DEBUG MODE ENABLED via --debug flag[/bold yellow]")
    
    console.print("\n[bold blue]🎬 Video-to-QCM Pipeline[/bold blue]")
    console.print("[dim]Enhanced with hardware optimization and error handling[/dim]")
    
    # Display debug mode status
    if config.DEBUG_MODE:
        console.print(f"🐛 [yellow]DEBUG MODE: Processing only first {config.DEBUG_DURATION_SECONDS}s of videos[/yellow]")
    console.print()
    
    try:
        # Initialize processor (includes system checks)
        processor = VideoProcessor()
        
        # Find video files in input folder
        video_files = list(config.INPUT_FOLDER.glob('*.mp4'))
        video_files.extend(list(config.INPUT_FOLDER.glob('*.avi')))
        video_files.extend(list(config.INPUT_FOLDER.glob('*.mov')))
        video_files.extend(list(config.INPUT_FOLDER.glob('*.mkv')))
        
        if not video_files:
            console.print(f"[red]❌ No video files found in {config.INPUT_FOLDER}[/red]")
            console.print("[yellow]💡 Please add video files (.mp4, .avi, .mov, .mkv) to the input folder[/yellow]")
            return 1
        
        console.print(f"[green]📹 Found {len(video_files)} video file(s) to process[/green]\n")
        
        for i, video_file in enumerate(video_files, 1):
            console.print(f"[bold cyan]Processing {i}/{len(video_files)}:[/bold cyan] {video_file.name}")
            
            try:
                start_time = time.time()
                
                # Use chunked processing if enabled (better for ARM systems)
                if config.ENABLE_CHUNKED_PROCESSING:
                    output_path = processor.process_video_chunked(video_file)
                else:
                    output_path = processor.process_video(video_file)
                    
                processing_time = time.time() - start_time
                
                console.print(f"✅ [bold green]Successfully processed:[/bold green] {video_file.name}")
                console.print(f"   ⏱️  Processing time: {processing_time:.1f}s")
                console.print(f"   📁 Output: {output_path.parent}")
                
            except Exception as e:
                console.print(f"❌ [red]Error processing {video_file.name}: {e}[/red]")
                continue
            
            console.print("─" * 60)
        
        console.print("\n[bold green]🎉 Pipeline completed![/bold green]")
        
    except KeyboardInterrupt:
        console.print("\n[yellow]⚠️  Processing interrupted by user[/yellow]")
        return 1
    except Exception as e:
        console.print(f"\n[red]❌ Pipeline failed: {e}[/red]")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
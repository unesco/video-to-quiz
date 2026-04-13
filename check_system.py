#!/usr/bin/env python3
"""
System check script to verify hardware configuration and model availability
"""

from src import config
from rich.console import Console

console = Console()

def main():
    console.print("\n[bold blue]🔍 Video-to-LLM System Check[/bold blue]\n")
    
    try:
        # Display system info
        config.display_system_info()
        
        # Run all checks
        console.print("\n[bold yellow]🧪 Running System Checks...[/bold yellow]\n")
        
        console.print("1️⃣ Checking system resources...")
        config.check_system_resources()
        console.print("   ✅ System resources OK\n")
        
        console.print("2️⃣ Checking Ollama models...")
        config.check_ollama_models()
        console.print("   ✅ Ollama models OK\n")
        
        # Check for video files
        console.print("3️⃣ Checking for video files...")
        video_files = list(config.INPUT_FOLDER.glob('*.mp4'))
        if video_files:
            console.print(f"   ✅ Found {len(video_files)} video file(s)")
            for video in video_files:
                size_mb = video.stat().st_size / (1024 * 1024)
                console.print(f"     • {video.name} ({size_mb:.1f}MB)")
                config.check_video_file_size(video)
        else:
            console.print("   ⚠️  No video files found in input/ folder")
        
        console.print("\n[bold green]🎉 All system checks passed! Ready to process videos.[/bold green]")
        
    except Exception as e:
        console.print(f"\n[red]❌ System check failed: {e}[/red]")
        console.print("\n[yellow]💡 Please resolve the issues above before running the pipeline.[/yellow]")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
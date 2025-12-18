#!/usr/bin/env python3
"""
Quick Start Script for Optimized MkTrslate
Runs with all macOS optimizations enabled
"""

import sys
import os

# Add project to path
sys.path.insert(0, os.path.dirname(__file__))

from app_rvc import SoniTranslate
import gradio as gr

print("=" * 70)
print("🚀 MkTrslate - macOS Optimized Version")
print("=" * 70)
print()
print("Optimizations enabled:")
print("  ✓ MPS Acceleration (Apple Silicon)")
print("  ✓ VAD Speaker Detection (10-20x faster)")
print("  ✓ Qwen2.5 Local Translation (offline, context-aware)")
print("  ✓ Whisper Medium (2-3x faster transcription)")
print("  ✓ Auto Voice Extraction for XTTS v2")
print()
print("Recommended settings:")
print("  • Whisper Model: medium")
print("  • Translation: local_qwen")
print("  • Max Speakers: 1 (for VAD speed)")
print("  • Diarization: disable (for single speaker)")
print()
print("=" * 70)
print()

# Initialize with MPS enabled
print("Initializing SoniTranslate with MPS...")
soni = SoniTranslate(cpu_mode=False)  # Enable GPU (MPS on macOS)

# Example usage function
def quick_translate(
    video_file,
    target_language="Spanish (es)",
    whisper_model="medium",
    use_local_translation=True
):
    """
    Quick translation with optimized defaults
    
    Args:
        video_file: Path to video file
        target_language: Target language (default: Spanish)
        whisper_model: Whisper model size (default: medium)
        use_local_translation: Use local Qwen translation (default: True)
    """
    
    translate_option = "local_qwen" if use_local_translation else "google_translator_batch"
    
    print(f"\n📹 Processing: {os.path.basename(video_file)}")
    print(f"   Target: {target_language}")
    print(f"   Whisper: {whisper_model}")
    print(f"   Translation: {translate_option}")
    print()
    
    result = soni.multilingual_media_conversion(
        media_file=video_file,
        transcriber_model=whisper_model,
        target_language=target_language,
        translate_process=translate_option,
        max_speakers=1,  # VAD mode
        diarization_model="disable",  # Fastest
        output_type="video (mp4)",
        is_gui=False
    )
    
    print(f"\n✅ Done! Output: {result}")
    return result

# Interactive mode
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="MkTrslate Optimized Runner")
    parser.add_argument("--video", type=str, help="Video file to process")
    parser.add_argument("--target", type=str, default="Spanish (es)", help="Target language")
    parser.add_argument("--whisper", type=str, default="medium", help="Whisper model")
    parser.add_argument("--gui", action="store_true", help="Launch Gradio UI")
    
    args = parser.parse_args()
    
    if args.gui:
        print("Launching Gradio UI...")
        print("Navigate to the URL shown below")
        print()
        os.system("python3 app_rvc.py")
    elif args.video:
        quick_translate(args.video, args.target, args.whisper)
    else:
        print("Usage:")
        print("  # Process a video:")
        print("  python3 run_optimized.py --video myvideo.mp4 --target 'French (fr)'")
        print()
        print("  # Launch GUI:")
        print("  python3 run_optimized.py --gui")
        print()
        print("  # Or directly:")
        print("  python3 app_rvc.py")

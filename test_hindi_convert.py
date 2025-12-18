#!/usr/bin/env python3
"""
Test API for MkTrslate - Convert video to Hindi
"""

import sys
import os

# Add project to path
sys.path.insert(0, os.path.dirname(__file__))

# Fix PyTorch 2.6+ serialization for Pyannote models
# Must monkey-patch torch.load BEFORE any imports that use it
import torch
_original_torch_load = torch.load

def _patched_torch_load(*args, **kwargs):
    """Patched torch.load to ALWAYS use weights_only=False for audio models"""
    # ALWAYS override weights_only to False for Pyannote compatibility
    kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)

torch.load = _patched_torch_load
print("[INFO] Patched torch.load for PyTorch 2.6+ compatibility (weights_only=False)")

print("=" * 60)
print("🎬 MkTrslate Test - English to Hindi Conversion")
print("=" * 60)

# Import after path setup and patching
from app_rvc import SoniTranslate

# Initialize with MPS (Apple Silicon GPU)
print("\n📱 Initializing with MPS acceleration...")
soni = SoniTranslate(cpu_mode=False)

# Test video
VIDEO_FILE = "/Users/mukundsoni/Downloads/Ani.mp4"

print(f"\n📹 Input: {VIDEO_FILE}")
print("🎯 Target: Hindi (hi)")
print("🎤 Whisper: medium")
print("🔊 Translation: local_qwen (offline)")
print("\n" + "=" * 60)
print("Starting conversion... (this may take a few minutes)")
print("=" * 60 + "\n")

try:
    result = soni.multilingual_media_conversion(
        media_file=VIDEO_FILE,
        transcriber_model="medium",
        target_language="Hindi (hi)",
        translate_process="local_qwen",  # Use local Qwen for offline translation
        max_speakers=1,  # VAD mode (faster)
        min_speakers=1,
        diarization_model="disable",  # Fastest option
        output_type="video (mp4)",
        tts_voice00="hi-IN-SwaraNeural-Female",  # Hindi TTS voice
        is_gui=False
    )
    
    print("\n" + "=" * 60)
    print("✅ CONVERSION COMPLETE!")
    print(f"📁 Output: {result}")
    print("=" * 60)
    
except Exception as e:
    print("\n" + "=" * 60)
    print(f"❌ ERROR: {e}")
    print("=" * 60)
    import traceback
    traceback.print_exc()

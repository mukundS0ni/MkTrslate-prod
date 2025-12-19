#!/usr/bin/env python3
"""
Test API for MkTrslate - Convert video to Hindi with Auto VAD + XTTS v2
Using Qwen 3B with time-aware translation to prevent audio overlap
"""

import sys
import os

# Add project to path
sys.path.insert(0, os.path.dirname(__file__))

# Fix PyTorch 2.6+ serialization for Pyannote models
import torch
_original_torch_load = torch.load

def _patched_torch_load(*args, **kwargs):
    """Patched torch.load to ALWAYS use weights_only=False for audio models"""
    kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)

torch.load = _patched_torch_load
print("[INFO] Patched torch.load for PyTorch 2.6+ compatibility")

print("=" * 60)
print("🎬 MkTrslate Test - Hindi (Qwen 3B + XTTS v2)")
print("=" * 60)

# Import after patching
from app_rvc import SoniTranslate

# Initialize with MPS
print("\n📱 Initializing with MPS acceleration...")
soni = SoniTranslate(cpu_mode=False)

# Test video
VIDEO_FILE = "/Users/mukundsoni/Downloads/Ani.mp4"

print(f"\n📹 Input: {VIDEO_FILE}")
print("🎯 Target: Hindi (hi)")
print("🎤 Whisper: medium")
print("🔊 Translation: Qwen 3B (time-aware, concise)")
print("🎙️ TTS: XTTS v2 (voice cloning)")
print("👥 Speaker Detection: Auto VAD")
print("\n" + "=" * 60)
print("Starting conversion...")
print("=" * 60 + "\n")

try:
    result = soni.multilingual_media_conversion(
        media_file=VIDEO_FILE,
        transcriber_model="medium",
        target_language="Hindi (hi)",
        translate_process="local_qwen",  # Using upgraded Qwen 3B
        max_speakers=0,  # Auto VAD speaker detection
        min_speakers=1,
        diarization_model="disable",
        output_type="video (mp4)",
        # XTTS v2 for voice cloning for BOTH speakers
        tts_voice00="_XTTS_/AUTOMATIC.wav",
        tts_voice01="_XTTS_/AUTOMATIC.wav",
        voice_imitation=False,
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

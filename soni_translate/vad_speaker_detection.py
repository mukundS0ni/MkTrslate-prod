"""
Simple VAD-based Speaker Detection
Replaces heavy PyAnnote diarization with lightweight Silero VAD
10-20x faster, works offline, low VRAM
"""

import torch
import numpy as np
from typing import List, Dict
from soni_translate.logging_setup import logger


def vad_speaker_detection(
    audio_path: str,
    segments: List[Dict],
    max_speakers: int = 1,
    device: str = "auto"
) -> List[Dict]:
    """
    Simple VAD-based speaker detection
    
    Args:
        audio_path: Path to audio file
        segments: Whisper segments with timestamps
        max_speakers: Maximum number of speakers (for compatibility)
        device: Device to use ('cuda', 'mps', 'cpu', or 'auto')
        
    Returns:
        Segments with speaker labels assigned
    """
    import whisperx
    
    # Auto-detect device
    if device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
           device = "cuda"
        else:
            device = "cpu"
    
    logger.info(f"Using Simple VAD on {device}")
    
    # Load audio
    audio = whisperx.load_audio(audio_path)
    sample_rate = 16000
    
    # Load Silero VAD model
    try:
        from silero_vad import load_silero_vad, get_speech_timestamps
        
        vad_model = load_silero_vad()
        
        # Get speech timestamps
        speech_timestamps = get_speech_timestamps(
            audio,
            vad_model,
            sampling_rate=sample_rate,
            threshold=0.5,
            min_speech_duration_ms=250,
            min_silence_duration_ms=100
        )
        
        logger.info(f"Detected {len(speech_timestamps)} speech segments")
        
    except Exception as e:
        logger.warning(f"VAD failed: {e}, assigning all to SPEAKER_00")
        # Fallback: assign all to single speaker
        for segment in segments:
            segment["speaker"] = "SPEAKER_00"
        return segments
    
    # AUTO-DETECT number of speakers based on silence patterns
    if max_speakers == 0 or max_speakers is None:
        # Auto mode - detect speaker count
        detected_speakers = auto_detect_speaker_count(segments)
        logger.info(f"🎤 Auto-detected {detected_speakers} speaker(s)")
        max_speakers = detected_speakers
    
    # Simple speaker assignment logic
    if max_speakers == 1:
        # All segments to single speaker
        for segment in segments:
            segment["speaker"] = "SPEAKER_00"
    else:
        # Multi-speaker: alternate speakers on pauses (turn-taking dialogue pattern)
        current_speaker = 0
        last_end_time = 0
        # Shorter threshold for natural dialogue turn-taking
        turn_taking_threshold = 0.5  # 0.5s pause often indicates speaker change
        
        for i, segment in enumerate(segments):
            start_time = segment["start"]
            
            # Check for pause that might indicate speaker change
            silence_duration = start_time - last_end_time
            
            # Alternate speakers on pauses (for dialogue)
            if silence_duration > turn_taking_threshold:
                # Toggle between speakers for natural dialogue
                current_speaker = (current_speaker + 1) % max_speakers
                logger.debug(f"Speaker change to {current_speaker} at {start_time}s (pause: {silence_duration:.1f}s)")
            
            segment["speaker"] = f"SPEAKER_{current_speaker:02d}"
            last_end_time = segment["end"]
    
    logger.info(f"Assigned speakers: {set([s['speaker'] for s in segments])}")
    
    return segments


def auto_detect_speaker_count(segments: List[Dict], max_detect: int = 4) -> int:
    """
    Automatically detect the number of speakers based on silence patterns
    
    Args:
        segments: Whisper segments with timestamps
        max_detect: Maximum speakers to detect (default: 4)
        
    Returns:
        Estimated number of speakers (1-max_detect)
    """
    if not segments or len(segments) < 2:
        return 1
    
    # Calculate silence durations between segments
    silences = []
    for i in range(len(segments) - 1):
        silence = segments[i+1]["start"] - segments[i]["end"]
        if silence > 0:
            silences.append(silence)
    
    if not silences:
        return 1
    
    # Count pauses that indicate speaker changes
    # Short pauses (0.3-1.5s) often indicate turn-taking in dialogue
    short_pauses = sum(1 for s in silences if 0.3 < s < 1.5)
    # Longer pauses might indicate scene changes
    long_pauses = sum(1 for s in silences if s >= 1.5)
    
    total_duration = segments[-1]["end"] - segments[0]["start"]
    
    # Calculate rate of turn-taking style pauses
    if total_duration > 0:
        short_pause_rate = short_pauses / (total_duration / 60)  # per minute
    else:
        short_pause_rate = 0
    
    logger.debug(f"Short pauses: {short_pauses}, Long pauses: {long_pauses}")
    logger.debug(f"Short pause rate: {short_pause_rate:.1f}/min")
    
    # Improved heuristics for dialogue detection
    # If there are many short pauses, it's likely a dialogue
    if short_pause_rate >= 3 or short_pauses >= 5:
        estimated = 2  # Dialogue between 2 people
    elif long_pauses >= 3 and short_pauses >= 2:
        estimated = 2  # Also likely dialogue
    elif short_pause_rate >= 1 or long_pauses >= 2:
        estimated = 2  # Possibly 2 speakers
    else:
        estimated = 1  # Likely monologue
    
    # Cap at max_detect
    estimated = min(estimated, max_detect)
    
    logger.debug(f"Estimated speakers: {estimated}")
    
    return estimated


def create_speaker_voice_samples(
    segments: List[Dict],
    audio_path: str,
    output_dir: str = "_XTTS_/VAD_SPEAKERS"
) -> Dict[str, str]:
    """
    Extract voice samples for each detected speaker
    
    Args:
        segments: Segments with speaker labels
        audio_path: Original audio file
        output_dir: Directory to save speaker samples
        
    Returns:
        Dictionary mapping speaker IDs to audio file paths
    """
    import os
    import whisperx
    import soundfile as sf
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load full audio
    audio = whisperx.load_audio(audio_path)
    sample_rate = 16000
    
    # Group segments by speaker
    speaker_segments = {}
    for segment in segments:
        speaker = segment["speaker"]
        if speaker not in speaker_segments:
            speaker_segments[speaker] = []
        speaker_segments[speaker].append(segment)
    
    # Extract sample for each speaker (use first segment with good duration)
    speaker_samples = {}
    
    for speaker, segs in speaker_segments.items():
        # Find a good segment (6-10 seconds long)
        best_seg = None
        for seg in segs:
            duration = seg["end"] - seg["start"]
            if 6.0 <= duration <= 10.0:
                best_seg = seg
                break
        
        # If no perfect segment, use the longest one (up to 10s)
        if best_seg is None:
            best_seg = max(segs, key=lambda s: min(s["end"] - s["start"], 10.0))
        
        # Extract audio sample
        start_sample = int(best_seg["start"] * sample_rate)
        end_sample = int(min(best_seg["end"], best_seg["start"] + 10.0) * sample_rate)
        
        audio_sample = audio[start_sample:end_sample]
        
        # Save
        output_path = os.path.join(output_dir, f"{speaker}.wav")
        sf.write(output_path, audio_sample, sample_rate)
        
        speaker_samples[speaker] = output_path
        logger.info(f"Created voice sample for {speaker}: {output_path}")
    
    return speaker_samples

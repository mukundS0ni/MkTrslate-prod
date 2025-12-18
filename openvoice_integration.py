"""
OpenVoice Cross-Lingual Voice Cloning Integration
==================================================

This module integrates OpenVoice v2 for direct speech-to-speech translation
while preserving the original speaker's voice characteristics across languages.

Usage:
    python openvoice_integration.py --test

Installation:
    OpenVoice is already in requirements.txt!
    Additional: pip install nest_asyncio
"""

import os
import asyncio
import torch
import numpy as np
from pathlib import Path
from soni_translate.logging_setup import logger
from soni_translate.utils import write_chunked


class OpenVoiceTranslator:
    """Cross-lingual voice cloning using OpenVoice v2"""
    
    def __init__(self, device="auto", base_model_dir="ckpts"):
        """
        Initialize OpenVoice translator
        
        Args:
            device: 'cuda', 'cpu', or 'auto' (auto-detect)
            base_model_dir: Directory containing OpenVoice models
        """
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Initializing OpenVoice on {self.device}")
        
        # Import OpenVoice components
        try:
            from openvoice import se_extractor
            from openvoice.api import ToneColorConverter
            self.se_extractor = se_extractor
            self.ToneColorConverter = ToneColorConverter
        except ImportError as e:
            raise ImportError(
                "OpenVoice not found! Install with: "
                "pip install git+https://github.com/myshell-ai/openvoice.git"
            ) from e
        
        # Initialize converter
        converter_path = os.path.join(base_model_dir, "converter")
        if not os.path.exists(converter_path):
            logger.warning(
                f"Converter model not found at {converter_path}. "
                "Downloading from HuggingFace..."
            )
            self._download_models(base_model_dir)
        
        self.converter = ToneColorConverter(
            f"{converter_path}/config.json",
            device=self.device
        )
        self.converter.load_ckpt(f"{converter_path}/checkpoint.pth")
        
        # Cache for voice embeddings
        self.voice_embeddings = {}
        
    def _download_models(self, base_dir):
        """Download OpenVoice models if not present"""
        from huggingface_hub import snapshot_download
        
        logger.info("Downloading OpenVoice models (one-time setup)...")
        snapshot_download(
            repo_id="myshell-ai/OpenVoiceV2",
            local_dir=base_dir,
            local_dir_use_symlinks=False
        )
        logger.info("Download complete!")
        
    def extract_voice_embedding(
        self, 
        audio_path, 
        output_dir="voice_embeddings",
        speaker_id="default"
    ):
        """
        Extract voice characteristics from audio
        
        Args:
            audio_path: Path to reference audio file
            output_dir: Directory to save embeddings
            speaker_id: Unique identifier for this speaker
            
        Returns:
            Path to saved embedding file
        """
        # Check cache
        if speaker_id in self.voice_embeddings:
            logger.info(f"Using cached embedding for {speaker_id}")
            return self.voice_embeddings[speaker_id]
        
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"Extracting voice embedding from {audio_path}")
        
        # Extract speaker embedding
        target_se, audio_name = self.se_extractor.get_se(
            audio_path,
            self.converter,
            vad=True  # Use voice activity detection
        )
        
        # Save embedding
        embedding_path = os.path.join(output_dir, f"{speaker_id}_se.pth")
        torch.save(target_se, embedding_path)
        
        # Cache it
        self.voice_embeddings[speaker_id] = embedding_path
        
        logger.info(f"Saved embedding to {embedding_path}")
        return embedding_path
        
    async def _generate_base_tts(
        self,
        text,
        target_lang,
        output_path
    ):
        """Generate base TTS using Edge-TTS"""
        import edge_tts
        
        # Language to voice mapping
        lang_voices = {
            'en': 'en-US-JennyNeural',
            'es': 'es-ES-ElviraNeural',
            'fr': 'fr-FR-DeniseNeural',
            'de': 'de-DE-KatjaNeural',
            'it': 'it-IT-ElsaNeural',
            'pt': 'pt-BR-FranciscaNeural',
            'zh': 'zh-CN-XiaoxiaoNeural',
            'ja': 'ja-JP-NanamiNeural',
            'ko': 'ko-KR-SunHiNeural',
            'ru': 'ru-RU-SvetlanaNeural',
            'ar': 'ar-SA-ZariyahNeural',
            'hi': 'hi-IN-SwaraNeural',
        }
        
        voice = lang_voices.get(target_lang[:2], 'en-US-JennyNeural')
        
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output_path)
        
    def translate_with_voice_preservation(
        self,
        translated_text,
        target_lang,
        output_path,
        voice_embedding=None,
        source_audio=None,
        speaker_id="default"
    ):
        """
        Generate speech in target language with source voice
        
        Args:
            translated_text: Text in target language
            target_lang: Target language code (e.g., 'en', 'es')
            output_path: Path to save output audio
            voice_embedding: Pre-extracted embedding path (optional)
            source_audio: Source audio to extract voice from (optional)
            speaker_id: Speaker identifier for caching
            
        Returns:
            Path to generated audio file
        """
        # Get voice embedding
        if voice_embedding is None:
            if source_audio is None:
                raise ValueError(
                    "Must provide either voice_embedding or source_audio"
                )
            voice_embedding = self.extract_voice_embedding(
                source_audio,
                speaker_id=speaker_id
            )
        
        # Load embedding
        target_se = torch.load(voice_embedding, map_location=self.device)
        
        # Generate base TTS
        temp_tts = "temp_base_tts.wav"
        logger.info(f"Generating base TTS for: {translated_text[:50]}...")
        
        # Run async TTS
        try:
            import nest_asyncio
            nest_asyncio.apply()
        except ImportError:
            pass
            
        asyncio.run(self._generate_base_tts(
            translated_text,
            target_lang,
            temp_tts
        ))
        
        # Apply voice conversion
        logger.info("Applying voice conversion...")
        
        # Get source audio for reference
        source_se = target_se  # Use same embedding
        
        # Convert
        self.converter.convert(
            audio_src_path=temp_tts,
            src_se=source_se,
            tgt_se=target_se,
            output_path=output_path,
            message="Converting"
        )
        
        # Cleanup
        if os.path.exists(temp_tts):
            os.remove(temp_tts)
        
        logger.info(f"✓ Generated: {output_path}")
        return output_path
    
    def batch_translate(
        self,
        segments,
        target_lang,
        source_audio,
        output_dir="audio",
        speaker_mapping=None
    ):
        """
        Batch process multiple segments with voice preservation
        
        Args:
            segments: List of dicts with 'text', 'start', 'speaker'
            target_lang: Target language code
            source_audio: Source audio file for voice extraction
            output_dir: Directory to save output files
            speaker_mapping: Dict mapping speaker IDs to audio files
            
        Returns:
            List of output file paths
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Extract voice embeddings for each speaker
        if speaker_mapping is None:
            # Single speaker - use source audio
            embedding = self.extract_voice_embedding(
                source_audio,
                speaker_id="SPEAKER_00"
            )
            embeddings = {"SPEAKER_00": embedding}
        else:
            # Multiple speakers
            embeddings = {}
            for speaker, audio_file in speaker_mapping.items():
                embeddings[speaker] = self.extract_voice_embedding(
                    audio_file,
                    speaker_id=speaker
                )
        
        # Process each segment
        output_files = []
        from tqdm import tqdm
        
        for segment in tqdm(segments, desc="Generating audio"):
            speaker = segment.get('speaker', 'SPEAKER_00')
            text = segment['text']
            start = segment['start']
            
            output_path = os.path.join(output_dir, f"{start}.wav")
            
            # Use speaker-specific embedding or default
            embedding = embeddings.get(speaker, list(embeddings.values())[0])
            
            self.translate_with_voice_preservation(
                translated_text=text,
                target_lang=target_lang,
                output_path=output_path,
                voice_embedding=embedding
            )
            
            output_files.append(output_path)
        
        return output_files


def test_openvoice():
    """Test OpenVoice integration"""
    print("🧪 Testing OpenVoice Cross-Lingual Voice Cloning")
    print("=" * 60)
    
    # Initialize
    translator = OpenVoiceTranslator()
    
    # Test with sample audio (you need to provide this)
    source_audio = "audio.wav"  # Your source audio
    
    if not os.path.exists(source_audio):
        print("❌ Please provide a source audio file: audio.wav")
        print("   This should be 3-10 seconds of speech in any language")
        return
    
    # Test translation
    test_segments = [
        {
            "text": "Hello, this is a test of cross-lingual voice cloning.",
            "start": 0.0,
            "speaker": "SPEAKER_00"
        },
        {
            "text": "The voice should sound similar to the original speaker.",
            "start": 3.5,
            "speaker": "SPEAKER_00"
        }
    ]
    
    # Process
    output_files = translator.batch_translate(
        segments=test_segments,
        target_lang="en",
        source_audio=source_audio,
        output_dir="test_output"
    )
    
    print(f"\n✅ Generated {len(output_files)} audio files:")
    for f in output_files:
        print(f"   - {f}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="OpenVoice Cross-Lingual Voice Cloning"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run test with sample audio"
    )
    
    args = parser.parse_args()
    
    if args.test:
        test_openvoice()
    else:
        print("OpenVoice integration module loaded.")
        print("Use --test to run a test, or import in your code:")
        print("\n  from openvoice_integration import OpenVoiceTranslator")
        print("  translator = OpenVoiceTranslator()")

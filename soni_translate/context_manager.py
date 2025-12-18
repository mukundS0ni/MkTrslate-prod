"""
Context Manager for Video Type Detection and Translation Prompts
Optimized for macOS with local LLM (Qwen2.5-1.5B)
"""

import json
from typing import List, Dict, Optional
from enum import Enum
from soni_translate.logging_setup import logger


class VideoType(Enum):
    """Video category types"""
    TECHNICAL_TUTORIAL = "technical_tutorial"
    COMEDY = "comedy"
    NEWS = "news"  
    DOCUMENTARY = "documentary"
    EDUCATIONAL = "educational"
    GAMING = "gaming"
    COOKING = "cooking"
    PODCAST = "podcast"
    CUSTOM = "custom"


class TranslationContext:
    """Holds context for context-aware translation"""
    
    def __init__(
        self,
        video_type: VideoType = VideoType.CUSTOM,
        custom_description: str = "",
        tone: str = "neutral",
    ):
        self.video_type = video_type
        self.custom_description = custom_description
        self.tone = tone
    
    def to_prompt(self, source_lang: str, target_lang: str) -> str:
        """Generate translation prompt"""
        
        # Video type specific instructions
        type_instructions = {
            VideoType.TECHNICAL_TUTORIAL: (
                "This is a technical tutorial. Maintain technical accuracy and "
                "use domain-specific terminology."
            ),
            VideoType.COMEDY: (
                "This is comedy content. Preserve humor and adapt jokes for the "
                "target culture when needed."
            ),
            VideoType.NEWS: (
                "This is news content. Use formal, objective language and maintain "
                "factual accuracy."
            ),
            VideoType.EDUCATIONAL: (
                "This is educational content. Use clear, accessible language while "
                "maintaining educational value."
            ),
            VideoType.GAMING: (
                "This is gaming content. Use casual, energetic language and preserve "
                "gaming terminology."
            ),
        }
        
        instruction = type_instructions.get(
            self.video_type,
            self.custom_description or "Translate accurately."
        )
        
        return f"{instruction} Translate from {source_lang} to {target_lang}."


def detect_video_type_simple(segments: List[Dict]) -> VideoType:
    """
    Simple keyword-based video type detection
    Fast, no LLM needed
    """
    # Get first 10 segments
    sample_texts = [seg["text"].lower() for seg in segments[:10]]
    combined = " ".join(sample_texts)
    
    # Keyword matching
    if any(word in combined for word in ["tutorial", "how to", "code", "function", "install"]):
        return VideoType.TECHNICAL_TUTORIAL
    elif any(word in combined for word in ["game", "level", "player", "boss"]):
        return VideoType.GAMING
    elif any(word in combined for word in ["news", "today", "report", "according"]):
        return VideoType.NEWS
    elif any(word in combined for word in ["funny", "joke", "laugh"]):
        return VideoType.COMEDY
    else:
        return VideoType.CUSTOM

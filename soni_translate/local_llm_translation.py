"""
Local Translation using Meta NLLB-200
Specifically designed for translation - better quality than general LLMs
Supports 200+ languages including Hindi
"""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from typing import List, Dict, Optional
from tqdm import tqdm
import copy
from soni_translate.logging_setup import logger
from soni_translate.context_manager import TranslationContext

# Global model cache for reuse
_MODEL_CACHE = {}

# NLLB language codes
NLLB_LANG_CODES = {
    "hi": "hin_Deva",  # Hindi
    "en": "eng_Latn",  # English
    "es": "spa_Latn",  # Spanish
    "fr": "fra_Latn",  # French
    "de": "deu_Latn",  # German
    "it": "ita_Latn",  # Italian
    "pt": "por_Latn",  # Portuguese
    "ru": "rus_Cyrl",  # Russian
    "ja": "jpn_Jpan",  # Japanese
    "ko": "kor_Hang",  # Korean
    "zh": "zho_Hans",  # Chinese Simplified
    "ar": "arb_Arab",  # Arabic
    "nl": "nld_Latn",  # Dutch
    "pl": "pol_Latn",  # Polish
    "tr": "tur_Latn",  # Turkish
    "cs": "ces_Latn",  # Czech
    "hu": "hun_Latn",  # Hungarian
}


def load_nllb_model(device="auto"):
    """Load NLLB-200 model for translation"""
    global _MODEL_CACHE
    
    # Use NLLB-200 distilled 600M - good balance of quality and speed
    model_name = "facebook/nllb-200-distilled-600M"
    
    # Check cache
    if model_name in _MODEL_CACHE:
        logger.info("Using cached NLLB-200 model")
        return _MODEL_CACHE[model_name]
    
    # Auto-detect device
    if device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
            logger.info("🍎 Using MPS acceleration for NLLB-200")
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    
    logger.info(f"Loading NLLB-200 translation model on {device}...")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        low_cpu_mem_usage=True,
    )
    
    # Move to device
    model = model.to(device)
    model.eval()
    
    # Cache it
    _MODEL_CACHE[model_name] = (tokenizer, model, device)
    
    logger.info(f"✓ NLLB-200 model loaded on {device}")
    
    return tokenizer, model, device


def translate_with_qwen(
    segments: List[Dict],
    target_lang: str,
    source_lang: str = "auto",
    context: Optional[TranslationContext] = None,
    device: str = "auto"
) -> List[Dict]:
    """
    Translate segments using NLLB-200.
    This is a dedicated translation model - much better for translations.
    """
    # Load model
    tokenizer, model, device = load_nllb_model(device)
    
    translated_segments = copy.deepcopy(segments)
    
    # Get NLLB language codes
    src_lang_code = NLLB_LANG_CODES.get(source_lang, "eng_Latn")
    tgt_lang_code = NLLB_LANG_CODES.get(target_lang, "hin_Deva")
    
    # Set source language for tokenizer
    tokenizer.src_lang = src_lang_code
    
    # Translate each segment
    progress_bar = tqdm(total=len(segments), desc=f"Translating to {target_lang}")
    
    for i, segment in enumerate(translated_segments):
        text = segment["text"].strip()
        
        if not text:
            progress_bar.update(1)
            continue
        
        try:
            # Tokenize
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=256
            ).to(device)
            
            # Generate translation
            with torch.no_grad():
                # Get target language token ID
                forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_lang_code)
                
                outputs = model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos_token_id,
                    max_new_tokens=256,
                    num_beams=5,
                    early_stopping=True,
                )
            
            # Decode
            translation = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            
            # Use translation if valid
            if translation and translation.lower() != text.lower():
                translated_segments[i]["text"] = translation
            else:
                logger.warning(f"Translation failed for: {text[:50]}...")
                translated_segments[i]["text"] = text
            
        except Exception as e:
            logger.error(f"Translation error for segment {i}: {e}")
            translated_segments[i]["text"] = text
        
        progress_bar.update(1)
    
    progress_bar.close()
    
    # Clear MPS cache
    if device == "mps":
        torch.mps.empty_cache()
    
    return translated_segments

"""
Local LLM Translation using Qwen2.5-1.5B-Instruct
Optimized for macOS/Apple Silicon MPS
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Optional
from tqdm import tqdm
import copy
import re
from soni_translate.logging_setup import logger
from soni_translate.context_manager import TranslationContext

# Global model cache for reuse
_MODEL_CACHE = {}


def load_qwen_model(device="auto"):
    """Load Qwen2.5-1.5B model with MPS optimization"""
    global _MODEL_CACHE
    
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    
    # Check cache
    if model_name in _MODEL_CACHE:
        logger.info("Using cached Qwen model")
        return _MODEL_CACHE[model_name]
    
    # Auto-detect device
    if device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
            logger.info("Using MPS acceleration for Qwen")
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    
    logger.info(f"Loading Qwen2.5-1.5B on {device}...")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Load model with MPS optimization
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        low_cpu_mem_usage=True,
    )
    
    # Move to device
    model = model.to(device)
    model.eval()  # Set to evaluation mode
    
    # Cache it
    _MODEL_CACHE[model_name] = (tokenizer, model, device)
    
    logger.info(f"Qwen model loaded on {device}")
    
    return tokenizer, model, device


def translate_with_qwen(
    segments: List[Dict],
    target_lang: str,
    source_lang: str = "auto",
    context: Optional[TranslationContext] = None,
    device: str = "auto"
) -> List[Dict]:
    """
    Translate segments using Qwen2.5-1.5B with context
    """
    # Load model
    tokenizer, model, device = load_qwen_model(device)
    
    translated_segments = copy.deepcopy(segments)
    
    # Get language name for clearer instructions
    LANG_NAMES = {
        "hi": "Hindi", "es": "Spanish", "fr": "French", "de": "German",
        "it": "Italian", "pt": "Portuguese", "ru": "Russian", "ja": "Japanese",
        "ko": "Korean", "zh": "Chinese", "ar": "Arabic", "en": "English",
        "nl": "Dutch", "pl": "Polish", "tr": "Turkish", "cs": "Czech",
        "hu": "Hungarian"
    }
    target_lang_name = LANG_NAMES.get(target_lang, target_lang)
    
    # System prompt
    system_prompt = f"Translate English to {target_lang_name}. Output ONLY the translation."
    
    # Translate each segment
    progress_bar = tqdm(total=len(segments), desc=f"Translating to {target_lang}")
    
    for i, segment in enumerate(translated_segments):
        text = segment["text"].strip()
        
        if not text:
            progress_bar.update(1)
            continue
        
        try:
            # Format messages
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text}
            ]
            
            # Apply chat template
            text_input = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            # Tokenize
            inputs = tokenizer(
                text_input,
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(device)
            
            input_len = inputs["input_ids"].shape[1]
            
            # Generate
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=min(len(text.split()) * 6 + 50, 256),
                    temperature=0.1,
                    do_sample=True,
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            
            # Decode only the new tokens (after input)
            new_tokens = outputs[0][input_len:]
            translation = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            
            # Clean up - take first line, remove quotes
            translation = translation.split('\n')[0].strip()
            translation = translation.strip('"').strip("'")
            
            # If translation is empty or same as input, keep original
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

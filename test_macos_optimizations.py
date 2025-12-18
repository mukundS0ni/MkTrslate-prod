#!/usr/bin/env python3
"""
Quick test script to verify macOS optimizations
Tests MPS, VAD, and Qwen model loading
"""

import torch
import platform

print("=" * 70)
print("MkTrslate macOS Optimization Test")
print("=" * 70)

# 1. System Info
print("\n📱 SYSTEM INFO:")
print(f"  Platform: {platform.system()} ({platform.processor()})")
print(f"  macOS: {platform.mac_ver()[0]}")
print(f"  Python: {platform.python_version()}")

# 2. PyTorch & MPS
print("\n🔥 PYTORCH:")
print(f"  Version: {torch.__version__}")
print(f"  MPS Available: {torch.backends.mps.is_available()}")
print(f"  MPS Built: {torch.backends.mps.is_built()}")

if torch.backends.mps.is_available():
    print("  ✅ MPS acceleration ready!")
    device = "mps"
else:
    print("  ⚠️  MPS not available")
    device = "cpu"

# 3. Test MPS
if device == "mps":
    print("\n⚡ TESTING MPS:")
    try:
        x = torch.randn(100, 100).to("mps")
        y = torch.randn(100, 100).to("mps")
        z = x @ y
        print("  ✅ MPS matmul test passed!")
    except Exception as e:
        print(f"  ❌ MPS test failed: {e}")

# 4. Test VAD
print("\n🎤 TESTING VAD:")
try:
    from silero_vad import load_silero_vad
    vad_model = load_silero_vad()
    print("  ✅ Silero VAD loaded successfully!")
except Exception as e:
    print(f"  ❌ VAD loading failed: {e}")

# 5. Test Qwen Model
print("\n🤖 TESTING QWEN2.5:")
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"  Loading {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )
    
    # Move to device
    model = model.to(device)
    
    print(f"  ✅ Qwen model loaded on {device}!")
    
    # Quick translation test
    print("\n  Testing translation...")
    messages = [
        {"role": "system", "content": "Translate to Spanish."},
        {"role": "user", "content": "Hello, how are you?"}
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = tokenizer(text, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=50)
    
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"  Translation result: {result[-50:]}")
    print("  ✅ Translation test passed!")
    
    # Delete model to free memory
    del model
    del tokenizer
    if device == "mps":
        torch.mps.empty_cache()
    
except Exception as e:
    print(f"  ❌ Qwen test failed: {e}")
    import traceback
    traceback.print_exc()

# 6. Memory Info
print("\n💾 MEMORY:")
try:
    import psutil
    mem = psutil.virtual_memory()
    print(f"  Total RAM: {mem.total / (1024**3):.1f} GB")
    print(f"  Available: {mem.available / (1024**3):.1f} GB")
except:
    pass

# 7. Recommendations
print("\n📊 RECOMMENDED CONFIG:")
try:
    import psutil
    ram_gb = psutil.virtual_memory().total / (1024**3)
    
    if ram_gb <= 8:
        print("  Whisper Model: medium")
        print("  Batch Size: 4")
        print("  Translation: local_qwen")
        print("  Speakers: 1 (VAD)")
    elif ram_gb <= 16:
        print("  Whisper Model: medium or large-v3")
        print("  Batch Size: 8")
        print("  Translation: local_qwen")
        print("  Speakers: 1-2 (VAD)")
    else:
        print("  Whisper Model: large-v3")
        print("  Batch Size: 12-16")
        print("  Translation: local_qwen")
        print("  Speakers: 1-3 (VAD)")
except:
    pass

print("\n" + "=" * 70)
print("✅ All tests completed!")
print("\nTo run MkTrslate:")
print("  python app_rvc.py")
print("\nOr with optimized defaults:")
print("  python app_rvc.py --cpu_mode=False")
print("=" * 70)

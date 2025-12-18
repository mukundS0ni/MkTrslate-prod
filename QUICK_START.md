# Quick Usage Guide for Optimized MkTrslate

## 🚀 Launch the GUI

```bash
cd /Users/mukundsoni/Desktop/MkTrslate-prod
./start_gui.sh
```

Then open: http://127.0.0.1:7860

---

## ⚡ For Fastest Processing (RECOMMENDED)

### Settings in UI:

**Transcription:**
- Whisper Model: **medium** (2-3x faster than large-v3)
- Batch Size: **12-16** (you have 32GB RAM)

**Speaker Detection (AUTO!):**
- Max Speakers: Set to **0** (zero) for AUTO-DETECT! 🎤
- Diarization Model: **disable** (uses fast VAD instead)

**Translation:**
- Translation Process: **local_qwen** ← Your new offline option!
- Target Language: (any language you want)

**TTS:**
- (Will automatically use XTTS v2 with extracted voices)

---

## 🎤 Auto Speaker Detection

**NEW FEATURE:** Set Max Speakers to **0** to automatically detect!

The VAD system will:
1. Analyze silence patterns in the audio
2. Detect natural speaker changes
3. Automatically assign voices per speaker
4. Extract voice samples for XTTS v2

**How it works:**
- Pause rate < 2/min → 1 speaker (monologue)
- Pause rate 2-6/min → 2 speakers (dialog)
- Pause rate 6-10/min → 3 speakers
- Pause rate > 10/min → 4 speakers

---

## 📊 Expected Performance (Your M2/32GB)

| Video Length | Processing Time | Speedup |
|--------------|-----------------|---------|
| 5 minutes | ~3-4 min | 4-5x faster |
| 10 minutes | ~6-8 min | 4-5x faster |
| 30 minutes | ~18-24 min | 4-5x faster |

---

## 🎯 Quick Test

1. Launch GUI: `./start_gui.sh`
2. Upload a video
3. Set:
   - Whisper: **medium**
   - Max Speakers: **0** (auto!)
   - Translation: **local_qwen**
4. Click **Start**
5. Watch it auto-detect speakers and translate!

---

## 💡 Tips

**Single Speaker (Tutorial/Vlog):**
- Max Speakers: **0** or **1**
- Fastest processing

**Dialog (Interview/Conversation):**
- Max Speakers: **0** (auto) or **2**
- Will detect speaker changes

**Multi-person (Podcast/Panel):**
- Max Speakers: **0** (auto) or **3-4**
- May need manual adjustment

**All videos benefit from:**
- Whisper: **medium**
- Translation: **local_qwen**  
- 100% offline, no API costs!

---

## 🆘 Troubleshooting

**"Not detecting speakers correctly?"**
- Set Max Speakers manually to expected number
- Or use PyAnnote (slower but more accurate)

**"Translation seems off?"**
- Check detected video type in logs
- Qwen adapts to context automatically

**"Slow on first run?"**
- First run downloads models (~1-2GB)
- Subsequent runs are fast!

---

**Enjoy your optimized MkTrslate!** 🎉

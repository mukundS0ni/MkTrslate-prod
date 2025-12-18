#!/bin/bash
# Quick launcher for MkTrslate with macOS optimizations

echo "🚀 MkTrslate-prod - macOS Optimized"
echo "===================================="
echo ""
echo "Starting Gradio UI with optimizations:"
echo "  ✓ MPS Acceleration (Apple Silicon)"
echo "  ✓ VAD Speaker Detection"
echo "  ✓ Qwen2.5 Local Translation"
echo "  ✓ XTTS v2 Voice Cloning"
echo ""
echo "Select in UI: Whisper=medium, Translation=local_qwen"
echo ""

# Set SSL certificate fix for macOS
export REQUESTS_CA_BUNDLE=/etc/ssl/cert.pem
export SSL_CERT_FILE=/etc/ssl/cert.pem

# Launch the app
python3 app_rvc.py --language english


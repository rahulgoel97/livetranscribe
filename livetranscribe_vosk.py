"""
Live audio transcription → terminal + transcribed.txt
Uses: vosk (offline, no API key) + sounddevice

Setup (run once):
    pip install vosk sounddevice
    # Download model from https://alphacephei.com/vosk/models
    # Recommended: vosk-model-en-us-0.22 (1.8GB, best quality)
    # Lightweight option: vosk-model-small-en-us-0.15 (~40MB)
    # Unzip and set MODEL_PATH below
"""

import json
import sys
import queue
import sounddevice as sd
from vosk import Model, KaldiRecognizer
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH = "vosk-model-en-us-0.22"   # ← change to your model folder path
SAMPLE_RATE = 16000
OUTPUT_FILE = "transcribed.txt"
# ─────────────────────────────────────────────────────────────────────────────

audio_queue = queue.Queue()

def audio_callback(indata, frames, time, status):
    """Called by sounddevice for each audio block."""
    if status:
        print(f"[audio status] {status}", file=sys.stderr)
    audio_queue.put(bytes(indata))

def main():
    print(f"Loading model from '{MODEL_PATH}'...")
    try:
        model = Model(MODEL_PATH)
    except Exception as e:
        print(f"\n❌ Could not load model: {e}")
        print("Download a model from: https://alphacephei.com/vosk/models")
        print("Then unzip and set MODEL_PATH in this script.")
        sys.exit(1)

    recognizer = KaldiRecognizer(model, SAMPLE_RATE)
    recognizer.SetWords(True)

    print(f"✅ Model loaded. Transcribing live audio → '{OUTPUT_FILE}'")
    print("Press Ctrl+C to stop.\n")

    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n--- Session started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---\n")

        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=8000,
            dtype="int16",
            channels=1,
            callback=audio_callback
        ):
            try:
                while True:
                    data = audio_queue.get()
                    if recognizer.AcceptWaveform(data):
                        result = json.loads(recognizer.Result())
                        text = result.get("text", "").strip()
                        if text:
                            print(f"  {text}")
                            f.write(text + "\n")
                            f.flush()
                    else:
                        # Partial result — show in terminal only, don't write to file
                        partial = json.loads(recognizer.PartialResult())
                        partial_text = partial.get("partial", "").strip()
                        if partial_text:
                            print(f"  [{partial_text}]", end="\r")

            except KeyboardInterrupt:
                print("\n\n🛑 Stopped. Transcript saved to:", OUTPUT_FILE)
                f.write(f"--- Session ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---\n")

if __name__ == "__main__":
    main()
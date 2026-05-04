"""
Live audio transcription using faster-whisper → terminal + transcribed.txt
On stop (Ctrl+C): sends transcript to Ollama for S&P500 earnings summary → summary.txt

Setup (run once):
    pip install faster-whisper sounddevice numpy requests

    1. Download & install Ollama: https://github.com/ollama/ollama/releases
    2. Run: ollama pull llama3.2
    3. First run will auto-download whisper large-v3 model (~3GB) from HuggingFace
"""

import sys
import queue
import threading
import numpy as np
import sounddevice as sd
import requests
import json
from datetime import datetime
from faster_whisper import WhisperModel

# ── Config ────────────────────────────────────────────────────────────────────
WHISPER_MODEL   = "large-v3"        # options: tiny, base, small, medium, large-v3
WHISPER_DEVICE  = "cuda"             # "cpu" for EliteBook; "cuda" if you have Nvidia GPU
WHISPER_COMPUTE = "int8"            # int8 = fastest on CPU, good accuracy tradeoff
CHUNK_SECONDS   = 10               # seconds of audio per transcription chunk
SAMPLE_RATE     = 16000
TRANSCRIPT_FILE = "transcribed.txt"
SUMMARY_FILE    = "summary.txt"
# ─────────────────────────────────────────────────────────────────────────────


audio_buffer = []
buffer_lock  = threading.Lock()
stop_event   = threading.Event()
full_transcript = []

def audio_callback(indata, frames, time, status):
    if status:
        print(f"[audio status] {status}", file=sys.stderr)
    with buffer_lock:
        audio_buffer.append(indata.copy())

def transcribe_loop(model, transcript_file):
    chunk_samples = SAMPLE_RATE * CHUNK_SECONDS
    accumulated   = np.array([], dtype=np.float32)

    print(f"🎙  Listening... (transcribing every {CHUNK_SECONDS}s)\n")

    while not stop_event.is_set():
        with buffer_lock:
            if audio_buffer:
                new_audio = np.concatenate(audio_buffer, axis=0).flatten()
                audio_buffer.clear()
                accumulated = np.concatenate([accumulated, new_audio])

        if len(accumulated) >= chunk_samples:
            chunk = accumulated[:chunk_samples]
            accumulated = accumulated[chunk_samples:]

            # Normalize to float32 [-1, 1]
            chunk = chunk.astype(np.float32) / 32768.0

            segments, _ = model.transcribe(
                chunk,
                language="en",
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500}
            )

            for segment in segments:
                text = segment.text.strip()
                if text:
                    print(f"  {text}")
                    transcript_file.write(text + "\n")
                    transcript_file.flush()
                    full_transcript.append(text)

    # Transcribe any remaining audio on stop
    if len(accumulated) > SAMPLE_RATE * 2:
        accumulated = accumulated.astype(np.float32) / 32768.0
        segments, _ = model.transcribe(accumulated, language="en", vad_filter=True)
        for segment in segments:
            text = segment.text.strip()
            if text:
                print(f"  {text}")
                transcript_file.write(text + "\n")
                transcript_file.flush()
                full_transcript.append(text)


def main():
    print("Loading Whisper large-v3 model (downloads ~3GB on first run)...")
    print("This may take a few minutes the first time.\n")

    try:
        model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
    except Exception as e:
        print(f"❌ Could not load Whisper model: {e}")
        sys.exit(1)

    print(f"✅ Whisper model loaded. Saving transcript to '{TRANSCRIPT_FILE}'")
    print("Press Ctrl+C to stop and generate earnings summary.\n")

    session_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    with open(TRANSCRIPT_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n--- Session started: {session_time} ---\n")

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=4000,
            dtype="int16",
            channels=1,
            callback=audio_callback
        ):
            transcribe_thread = threading.Thread(
                target=transcribe_loop, args=(model, f), daemon=True
            )
            transcribe_thread.start()

            try:
                transcribe_thread.join()
            except KeyboardInterrupt:
                stop_event.set()
                transcribe_thread.join(timeout=15)
                end_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                f.write(f"--- Session ended: {end_time} ---\n")
                print(f"\n\n🛑 Stopped. Transcript saved to: {TRANSCRIPT_FILE}")

if __name__ == "__main__":
    main()

# --- Translation/TTS Selection. 1 is Active, 0 is Inactive ---
ENABLE_TRANSLATION = 1
ENABLE_TTS = 1

import hashlib
import os
import requests
import simpleaudio as sa
import pyperclip
import configparser
from pathlib import Path
import sys
from transformers import MarianMTModel, MarianTokenizer

# --- Detect base folder and location of scripts, exe etc. ---
def get_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        # When compiled to one-file exe, sys.argv[0] points to the exe location
        return Path(sys.argv[0]).resolve().parent
    return Path(__file__).resolve().parent

BASE_DIR = get_base_dir()

# --- Load user-specific API for KurdishTTS.com ---
CONFIG_PATH = BASE_DIR / "config.ini"
cfg = configparser.ConfigParser()
if not CONFIG_PATH.exists():
    raise RuntimeError(f"⚠️ config.ini not found at {CONFIG_PATH}")
cfg.read(CONFIG_PATH)

if "api" not in cfg or "key" not in cfg["api"]:
    raise RuntimeError("⚠️ Missing [api] section or key in config.ini")

API_KEY = cfg["api"]["key"]

# --- Create Audio Cache folder if missing ---
CACHE_DIR = BASE_DIR / "audio_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# --- Define KurdishTTS.com API endpoint for text-to-speech requests ---
API_ENDPOINT = "https://www.kurdishtts.com/api/tts-proxy"

# --- Load local MarianMT translation model from ttssorani folder ---
LOCAL_PATH = BASE_DIR / "ttssorani"
if not LOCAL_PATH.exists():
    raise RuntimeError(f"⚠️ Model folder not found at {LOCAL_PATH}")

try:
    trans_model = MarianMTModel.from_pretrained(
        LOCAL_PATH.as_posix(), local_files_only=True
    )
    trans_tokenizer = MarianTokenizer.from_pretrained(
        LOCAL_PATH.as_posix(), local_files_only=True
    )
except Exception as e:
    raise RuntimeError(f"⚠️ Failed to load MarianMT model from {LOCAL_PATH}: {e}")

# --- Read text from clipboard (raises error if empty) ---
def get_clipboard_text():
    text = pyperclip.paste()
    if not text:
        raise RuntimeError("⚠️ Clipboard is empty")
    return text.strip()

# --- Translate English text into Sorani using MarianMT model ---
def translate_to_sorani(english_text: str) -> str:
    inputs = trans_tokenizer(
        english_text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )
    translated_tokens = trans_model.generate(**inputs)
    return trans_tokenizer.decode(translated_tokens[0], skip_special_tokens=True)

# --- Save and reuse audio files from cache ---
def get_sorani_tts(text, speaker_id="sorani_85", audio_format="wav"):
    cache_key = f"{text}_{speaker_id}_{audio_format}"
    filename = hashlib.md5(cache_key.encode("utf-8")).hexdigest() + f".{audio_format}"
    filepath = CACHE_DIR / filename

    if filepath.exists():
        print("Playing cached audio:", filepath)
        return filepath

    payload = {"text": text, "speaker_id": speaker_id, "format": audio_format}
    headers = {"x-api-key": API_KEY, "Content-Type": "application/json"}
    response = requests.post(API_ENDPOINT, json=payload, headers=headers)

    if response.status_code == 200:
        with open(filepath, "wb") as f:
            f.write(response.content)
        print("Saved new audio:", filepath)
        return filepath
    else:
        print("Error:", response.status_code, response.text)
        return None

# --- Play WAV audio directly inside Python using simpleaudio ---
def play_audio(filepath):
    wave_obj = sa.WaveObject.from_wave_file(str(filepath))
    play_obj = wave_obj.play()
    play_obj.wait_done()

# --- Main program flow ---
if __name__ == "__main__":
    english_input = get_clipboard_text().strip()
    if not english_input:
        english_input = input("✏️ Enter text to translate: ").strip()
        if not english_input:
            print("⚠️ No text provided. Exiting.")
            exit()

    print(f"📋 Clipboard text: {english_input}")

    sorani_text = english_input
    if ENABLE_TRANSLATION:
        sorani_text = translate_to_sorani(english_input)
        print("🌐 Translated Sorani text:", sorani_text)
        pyperclip.copy(sorani_text)  # update clipboard with Sorani

    if ENABLE_TTS:
        audio_file = get_sorani_tts(sorani_text, audio_format="wav")
        print("Audio file:", audio_file)
        if audio_file:
            play_audio(audio_file)

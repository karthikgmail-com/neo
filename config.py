# config.py
import os

# --- CONFIG ---
# IMPORTANT: Set your Gemini API key in an environment variable
# export GEMINI_API_KEY="your_api_key"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable not set.")

MODEL_ID = "gemini-2.5-flash"

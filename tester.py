# test_gemini_vision.py
# Tests ONLY Gemini API + gemini-pro-vision model with SDK 0.8.5

import google.generativeai as genai
import json
import re
from config import GEMINI_API_KEY, MODEL_ID

genai.configure(api_key=GEMINI_API_KEY)

# THIS IS THE ONLY VALID VISION MODEL FOR SDK 0.8.5
model = genai.GenerativeModel(MODEL_ID)

# Load ANY image you want for testing
IMAGE_PATH = "test.png"   # <-- put any image file here

def load_image_bytes(path):
    with open(path, "rb") as f:
        return f.read()

def test_gemini():
    print("[*] Loading image...")
    img_bytes = load_image_bytes(IMAGE_PATH)

    prompt = (
        "Describe this image in one short sentence.\n"
        "Return ONLY JSON: {\"desc\":\"...\"}"
    )

    print("[*] Sending request to Gemini...")
    try:
        resp = model.generate_content(
            [
                prompt,
                {"mime_type": "image/png", "data": img_bytes}
            ]
        )

        raw = resp.text
        print("\n--- RAW RESPONSE ---")
        print(raw)

        # Extract JSON
        match = re.search(r"\{.*\}", raw, re.S)
        if match:
            print("\n--- PARSED JSON ---")
            print(json.loads(match.group(0)))
        else:
            print("[!] No JSON found in response.")

    except Exception as e:
        print("\n[ERROR]", e)


if __name__ == "__main__":
    test_gemini()

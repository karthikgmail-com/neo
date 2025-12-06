import google.generativeai as genai
from config import GEMINI_API_KEY

genai.configure(api_key=GEMINI_API_KEY)

try:
    print("\n[*] Fetching model list...\n")
    models = genai.list_models()
    for m in models:
        print("ID:", m.name)
        print("Supported methods:", m.supported_generation_methods)
        print("-------")
except Exception as e:
    print("[ERROR]", e)

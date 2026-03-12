# save as check_quota.py
import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

genai.configure(api_key=api_key)
model = genai.GenerativeModel(model_name)

try:
    response = model.generate_content("Say hello in one word")
    print(f"✅ Quota available — Model: {model_name}")
    print(f"Response: {response.text}")
except Exception as e:
    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
        print(f"❌ Daily quota exceeded for {model_name}")
        print("Options:")
        print("  1. Wait until tomorrow (quota resets at midnight Pacific)")
        print("  2. Change GEMINI_MODEL=gemini-2.0-flash in your .env file")
    else:
        print(f"❌ Other error: {e}")
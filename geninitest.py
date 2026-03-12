from dotenv import load_dotenv
import os
import google.generativeai as genai

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

genai.configure(api_key=api_key)
model = genai.GenerativeModel(model_name)

response = model.generate_content(
    "You are a financial analyst. In one sentence, what is a 10-K filing?"
)

print("✅ Gemini connected successfully!")
print(f"Model: {model_name}")
print(f"Response: {response.text}")
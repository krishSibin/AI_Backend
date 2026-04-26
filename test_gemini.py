import os
from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
import google.generativeai as genai

try:
    print("Testing langchain llm...")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    print(llm.invoke("Hello").content)
except Exception as e:
    import traceback
    traceback.print_exc()

try:
    print("\nTesting google genai model...")
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    model = genai.GenerativeModel("gemini-2.0-flash")
    for chunk in model.generate_content("Hello", stream=True):
        print(chunk.text)
except Exception as e:
    import traceback
    traceback.print_exc()

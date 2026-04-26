import google.generativeai as genai
import os
import asyncio

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=GOOGLE_API_KEY)

model = genai.GenerativeModel("gemini-2.5-flash")

async def async_stream_answer(prompt):
    response = await model.generate_content_async(prompt, stream=True)
    async for chunk in response:
        if chunk.text:
            text = chunk.text
            words = text.split(" ")
            for i, word in enumerate(words):
                yield word + (" " if i < len(words) - 1 else "")
                await asyncio.sleep(0.02)
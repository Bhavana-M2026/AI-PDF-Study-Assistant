
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load API key from .env
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("API key not found. Check your .env file.")
else:
    try:
        # Connect to Gemini
        llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            temperature=0.2,
            max_output_tokens=200
        )

        # Send a test question
        response = llm.invoke(
            "Explain Artificial Intelligence in 3 simple sentences."
        )

        print("\nGemini Response:")
        if isinstance(response.content, list):
            for item in response.content:
                if item.get("type") == "text":
                    print(item["text"])
        else:
            print(response.content)

        print("\nGemini API connected successfully!")

    except Exception as e:
        print("Connection failed:")
        print(e)

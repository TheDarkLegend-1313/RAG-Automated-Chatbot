import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

def get_llm():
    return ChatOpenAI(
        model="openrouter/auto", 
        base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0.3,
        default_headers={
            "HTTP-Referer": "http://localhost:3000",
            "X-Title": "Local RAG Project",
        }
    )
"""First LLM call with LangChain.

Run from the repo root with the backend venv:
    backend/.venv/bin/python scripts/01_hello_llm.py
"""

import os

from dotenv import find_dotenv, load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

# Reads GOOGLE_API_KEY etc. from the repo-root .env into os.environ.
load_dotenv(find_dotenv())

MODEL = os.getenv("LLM_MODEL") or "gemini-3.1-flash-lite"
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))
TEMPERATURES = [0.0, 0.7, 1.5]

# Role -> rules -> output format. A fixed format makes answers easy to compare across temperatures.
SYSTEM_PROMPT = """You are a product-naming expert for B2B software.
Rules:
- Suggest exactly one name: short (1-2 words), easy to say, not an existing big brand.
- The tagline must be under 12 words and say what the app does.
- Do not explain your choice.
Output format (exactly two lines):
Name: <name>
Tagline: <tagline>"""

# Open-ended on purpose: a factual question ("capital of France") looks the same at every temperature.
QUESTION = "Suggest a name and a one-line tagline for an app that answers questions about PDFs."


def build_model(temperature: float) -> ChatGoogleGenerativeAI:
    """Create a Gemini chat model with the given temperature."""
    return ChatGoogleGenerativeAI(model=MODEL, temperature=temperature, max_tokens=MAX_TOKENS)


def main() -> None:
    """Ask the same question at several temperatures; print answers and token usage."""
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(QUESTION)]
    print(f"Model: {MODEL}\nQuestion: {QUESTION}")

    for temperature in TEMPERATURES:
        response = build_model(temperature).invoke(messages)
        usage = response.usage_metadata or {}
        print(f"\n--- temperature={temperature} ---")
        # .content can be a list of blocks (text + thinking signature); .text is just the answer.
        print(response.text)
        print(
            f"[tokens] in={usage.get('input_tokens')} "
            f"out={usage.get('output_tokens')} total={usage.get('total_tokens')}"
        )


if __name__ == "__main__":
    main()

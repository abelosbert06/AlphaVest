import os
import requests
import streamlit as st
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from config import OLLAMA_MODEL, OLLAMA_BASE_URL


def is_ollama_alive(base_url: str = OLLAMA_BASE_URL) -> bool:
    """
    Checks if local Ollama daemon server is responsive on localhost.
    Returns False when running in cloud deployment environments like Streamlit Community Cloud.
    """
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=1.5)
        return response.status_code == 200
    except Exception:
        return False


def get_llm(provider: str = "ollama", api_key: str = "", model_name: str = "", temperature: float = 0.2):
    """
    Dynamically returns an LLM instance based on user provider choice:
    - 'ollama': Local Ollama model
    - 'groq': Groq Cloud API using user's configured API Key and model name
    """
    provider_clean = (provider or "").lower().strip()

    # Resolve Groq key from parameter, .env, or Streamlit Cloud Secrets if configured
    groq_key = api_key or os.getenv("GROQ_API_KEY", "")
    try:
        if not groq_key and hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
            groq_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass

    groq_model = model_name or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    if provider_clean == "groq":
        if not groq_key:
            raise ValueError("Groq API Key is missing. Please enter your Groq API Key in ⚙️ Settings.")
        return ChatGroq(
            model_name=groq_model,
            api_key=groq_key,
            temperature=temperature
        )
    else:
        # Check if local Ollama server is reachable on localhost
        if not is_ollama_alive():
            if groq_key:
                # If Ollama daemon is unreachable (e.g. Streamlit Cloud deployment), use configured Groq Key
                return ChatGroq(
                    model_name=groq_model,
                    api_key=groq_key,
                    temperature=temperature
                )
            else:
                raise ConnectionError("Local Ollama daemon is not running on port 11434. If deployed on Streamlit Cloud, please enter your Groq API Key in ⚙️ Settings.")

        return ChatOllama(
            model=model_name or OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=temperature
        )

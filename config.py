import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
MEMORY_DB_DIR = BASE_DIR / "memory_db"

DATA_DIR.mkdir(exist_ok=True)
VECTOR_STORE_DIR.mkdir(exist_ok=True)
MEMORY_DB_DIR.mkdir(exist_ok=True)

SQLITE_DB_PATH = str(MEMORY_DB_DIR / "conversations.db")
CHROMA_PERSIST_DIR = str(VECTOR_STORE_DIR)

# LLM Provider Configuration (Ollama vs OpenAI)
USE_OLLAMA = os.getenv("USE_OLLAMA", "true").lower() in ["true", "1", "yes"]
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:14b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
DEFAULT_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

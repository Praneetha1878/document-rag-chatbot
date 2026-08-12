import os
from dotenv import load_dotenv

load_dotenv()

# -------------------------
# Groq
# -------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = "llama-3.3-70b-versatile"

# -------------------------
# Text Chunking
# -------------------------

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300

# -------------------------
# Vector Database
# -------------------------

VECTOR_DB_PATH = "vector_db"
import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]

MODEL_NAME = "openai/gpt-oss-120b"

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300

VECTOR_DB_PATH = "vector_db"
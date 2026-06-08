import os

import chromadb
from dotenv import load_dotenv
from mistralai.client import Mistral
from openai import OpenAI

_ = load_dotenv()

mistral_client = Mistral(api_key=os.getenv("MISTRALAI_API_KEY"))
chroma_client = chromadb.PersistentClient(path="chroma_db")

openai_api_key = os.getenv("OPENAI_API_KEY")
openai_client = OpenAI(api_key=openai_api_key) if openai_api_key else None

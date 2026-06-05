import os

import chromadb
from dotenv import load_dotenv
from mistralai.client import Mistral

load_dotenv()

mistral_client = Mistral(api_key=os.getenv("MISTRALAI_API_KEY"))
chroma_client = chromadb.PersistentClient(path="chroma_db")

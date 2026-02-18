from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

documents = [
    "What is the capital of India?",
    "What is the capital of France?",
    "What is the capital of Germany?",
    "What is the capital of Italy?"
    ]

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector = embeddings.embed_documents(documents)

print(len(vector))
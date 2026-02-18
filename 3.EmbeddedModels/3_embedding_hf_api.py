from dotenv import load_dotenv
from huggingface_hub import InferenceClient
import os

load_dotenv()


client = InferenceClient(
    model = "sentence-transformers/all-MiniLM-L6-v2",
    token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
)
vector = client.feature_extraction("What is the capital of India?")

print(len(vector))
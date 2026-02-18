from huggingface_hub import InferenceClient
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import os

load_dotenv()


documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query = "tell me about bumrah"

client = InferenceClient(
    model = "sentence-transformers/all-MiniLM-L6-v2",
    token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

document_vectors = [client.feature_extraction(doc) for doc in documents]
query_vector = client.feature_extraction(query)

similarity_scores = cosine_similarity([query_vector], document_vectors)[0]






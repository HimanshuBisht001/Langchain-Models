from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os



load_dotenv()
print(os.getenv("HUGGINGFACEHUB_API_TOKEN"))
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    # task="text-generation",
    # provider="hf-inference",  # required: TinyLlama isn't in "auto" provider mapping
)

model = ChatHuggingFace(llm = llm)
result = model.invoke("What is the capital of India")

print(result.content)
from langchain_openai import OpenAI
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI


load_dotenv()

llm = OpenAI(model="gpt-4o-mini")
result = llm.invoke("What is the capital of France?")
print(result)
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

chat_model = ChatOpenAI(model="gpt-4o-mini", temperature=0.0, max_completion_tokens=100)
result = chat_model.invoke("What is the capital of France?")
print(result.content)
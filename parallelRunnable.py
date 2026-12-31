from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

chat = init_chat_model("openai/gpt-oss-120b", model_provider="groq")
parser = StrOutputParser()

chat1 = ChatPromptTemplate.from_template("Explain {topic} in one simple sentence") | chat | parser
chat2 = ChatPromptTemplate.from_template("Give one real-life example of {topic}") | chat | parser

chain = RunnableParallel(explanation=chat1, example=chat2)

res = chain.invoke({"topic": "machine learning"})

print("Explanation:", res["explanation"])
print("Example:", res["example"])
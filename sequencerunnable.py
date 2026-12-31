from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chat = init_chat_model(
    "openai/gpt-oss-120b",
    model_provider="groq",
    max_tokens=500,
    temperature=0.7
)

prompt = ChatPromptTemplate.from_template("Explain {topic} in simple words")

parser = StrOutputParser()

# format_prompt = prompt.format_messages(topic="quantum computing")

chain = prompt | chat | parser
# res = chat.invoke(format_prompt)

# final_output = parser.parse(res)

# print(final_output)
res = chain.invoke({"topic": "quantum computing"})

print(res)
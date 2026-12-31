from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough, chain

# chain = RunnableParallel(
#     original=RunnablePassthrough(),
#     doubled=RunnableLambda(lambda x: x * 2),
# )
chain = RunnablePassthrough.assign(length=lambda x: len(x["topic"]))

print(chain.invoke({"topic": "RAG"}))   # {'topic': 'RAG', 'length': 3}

# print(chain.invoke(5))   # {'original': 5, 'doubled': 10}
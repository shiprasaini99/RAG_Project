from langchain_core.runnables import RunnableLambda, RunnableParallel

# def add_five(x):
#     return x + 5

# def double(x):
#     return x * 2

# chain = RunnableLambda(add_five) | RunnableLambda(double)

double = RunnableLambda(lambda x: x * 2)
print(double.invoke(5))    # 10

# Parallel: two steps on the same input
both = RunnableParallel(
    doubled=double,
    squared=RunnableLambda(lambda x: x ** 2),
)
print(both.invoke(5))  
# print(chain.invoke(3))        # 16
# print(chain.batch([1, 2, 3])) # [12, 14, 16]
from llm import LLMHandler

llm = LLMHandler(provider="local")

response = llm.generate(
    "Explain artificial intelligence in simple words."
)

print(response)
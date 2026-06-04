from google import genai

client = genai.Client(api_key="AIzaSyBUwJuNDMEE3yNLHNf5nvm_Na1XdYjWRTc")

models = client.models.list()

for m in models:
    print(m.name)
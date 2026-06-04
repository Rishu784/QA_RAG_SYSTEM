from google import genai
import ollama


class LLMHandler:
    def __init__(self, provider="gemini", api_key=None):
        self.provider = provider

        # Gemini Setup
        if provider == "gemini":
            self.client = genai.Client(api_key=api_key)

        # Local Phi-3 Setup
        elif provider == "local":
            self.model_name = "phi3:mini"

    def generate(self, prompt):

        # Gemini Response
        if self.provider == "gemini":

            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config={
                    "temperature": 0.2,
                    "max_output_tokens": 300
                }
            )

            return response.text

        # Local Phi-3 Response
        elif self.provider == "local":

            response = ollama.chat(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            return response["message"]["content"]
from google import genai

client = genai.Client(api_key="YOUR_KEY")

resp = client.models.generate_content(
    model="gemini-2.0-flash",
    contents="Say hello"
)

print(resp.text)
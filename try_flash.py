from google import genai

client = genai.Client(api_key="AIzaSyCkXKam8kK-eJw1C6lBZQZvjw3AOJq4Evw")
response = client.models.generate_content(
    model="gemini-2.0-flash", contents="Explain how AI works"
)
print(response.text)
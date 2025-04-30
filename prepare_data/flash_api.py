import time
from google import genai
from google.genai import types

MODEL = "gemini-2.0-flash"
CLIENT = genai.Client(api_key="AIzaSyCkXKam8kK-eJw1C6lBZQZvjw3AOJq4Evw")


def ask_flash(prompt, max_retries=3, retry_delay=2):
    retries = 0

    while retries <= max_retries:
        try:
            response = CLIENT.models.generate_content(
                model=MODEL,
                contents=[prompt],
                config=types.GenerateContentConfig(
                    max_output_tokens=10, temperature=0.1
                ),
            )
            return response.text

        except Exception as e:
            retries += 1
            if retries > max_retries:
                print(f"Failed after {max_retries} attempts. Error: {str(e)}")
                return None
            time.sleep(retry_delay)
            retry_delay *= 1.5
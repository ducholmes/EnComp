import time
from google import genai
from google.genai import types

DEFAULT_MODEL = "gemini-2.5-flash-lite"
CLIENT = genai.Client(
    vertexai=True,
    project="exalted-entry-468113-h3",
    location="us-central1",
)


def ask_vertex(prompt, 
               model=DEFAULT_MODEL,
               max_retries=4, 
               retry_delay=5, 
               mock=False,
               temperature=0.1,
               top_p=1.0,
               max_output_tokens=60):
    """ 
    Returns:
        Generated text response or None if failed
    """
    generate_content_config = types.GenerateContentConfig(
        temperature=temperature,
        top_p=top_p,
        max_output_tokens=max_output_tokens,
        thinking_config=types.ThinkingConfig(
            thinking_budget=0,
        ),
        response_mime_type="text/plain",
    )
    
    retries = 0
    if mock:
        return "This is a mock response."

    while retries <= max_retries:
        try:
            contents = [
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(text=prompt)
                    ]
                ),
            ]
            
            response_stream = CLIENT.models.generate_content_stream(
                model=model, 
                contents=contents, 
                config=generate_content_config
            )
            full_response = ""
            for chunk in response_stream:
                if chunk.text:
                    full_response += chunk.text
            
            return full_response.strip()

        except Exception as e:
            retries += 1
            if retries > max_retries:
                print(f"Failed after {max_retries} attempts. Error: {str(e)}")
                return None
            time.sleep(retry_delay)
            retry_delay *= 1.5


if __name__ == "__main__":
    # Example with custom parameters
    response = ask_vertex(
        "How close are dogs and wolves related?",
        model="gemini-2.5-flash-lite",  # or "gemini-1.5-pro" etc.
    )
    print(response)
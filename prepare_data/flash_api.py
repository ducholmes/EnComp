import time
from google import genai
from google.genai import types

MODEL = "gemini-2.5-flash-preview-05-20"
CLIENT = genai.Client(
    vertexai=True,
    project="savefiles-185217",
    location="global",
)

generate_content_config = types.GenerateContentConfig(
    temperature=0.1,
    max_output_tokens=30,
    thinking_config=types.ThinkingConfig(
        thinking_budget=0,
    ),
    response_mime_type="text/plain",
)


def extract_yes_no(full_response, prompt):
    if not full_response:
        return None

    start_text = full_response[:10].lower()
    if "yes" in start_text:
        return "yes"
    elif "no" in start_text:
        return "no"
    else:
        print(f"Failed at <{full_response}> for <{prompt}>")
        return None


def ask_flash(prompt, max_retries=8, retry_delay=30, test=False):
    retries = 0
    if test:
        return "no"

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
                model=MODEL, 
                contents=contents, 
                config=generate_content_config
            )
            full_response = ""
            for chunk in response_stream:
                if chunk.text:
                    full_response += chunk.text
            return extract_yes_no(full_response, prompt)

        except Exception as e:
            retries += 1
            if retries > max_retries:
                print(f"Failed after {max_retries} attempts. Error: {str(e)}")
                return None
            time.sleep(retry_delay)
            retry_delay *= 1.5


if __name__ == "__main__":
    print(ask_flash("How close dog and a wolf are related?"))

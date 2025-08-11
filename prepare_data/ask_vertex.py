import time
from google import genai
from google.genai import types
from openai import OpenAI
from pylatexenc.latex2text import LatexNodes2Text

DEFAULT_MODEL = "gemini-2.5-flash-lite"
CLIENT = genai.Client(
    vertexai=True,
    project="exalted-entry-468113-h3",
    location="us-central1", ## for llama 3 series
    # location="us-east5", ## for llama 4 series
)

OPENROUTER_CLIENT = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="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"
)
CONVERTER = LatexNodes2Text()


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
    
    retries = 0
    if mock:
        return "This is a mock response."

    # Check if model should use Vertex AI or OpenRouter
    use_vertex = "gemini" in model.lower() or "llama" in model.lower()
    
    while retries <= max_retries:
        try:
            if use_vertex:
                # Use Vertex AI for Gemini models
                generate_content_config = types.GenerateContentConfig(
                    temperature=temperature,
                    top_p=top_p,
                    max_output_tokens=max_output_tokens,
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=0,
                    ),
                    response_mime_type="text/plain",
                )
                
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
                
                return CONVERTER.latex_to_text(full_response.strip())
            
            else:
                # Use OpenRouter for other models
                completion = OPENROUTER_CLIENT.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_output_tokens,
                )
                return CONVERTER.latex_to_text(completion.choices[0].message.content.strip())

        except Exception as e:
            retries += 1
            if retries > max_retries:
                print(f"Failed after {max_retries} attempts. Error: {str(e)}")
                return None
            time.sleep(retry_delay)
            retry_delay *= 1.5


if __name__ == "__main__":
    # Example with Vertex AI (Gemini model)
    response = ask_vertex(
        "How close are dogs and wolves related?",
        model="gemini-2.5-flash-lite",
    )
    print("Vertex AI Response:", response)
    
    # Example with OpenRouter (non-Gemini/Llama model)
    response2 = ask_vertex(
        "What is the capital of France?",
        model="qwen/qwen3-30b-a3b-instruct-2507",
    )
    print("OpenRouter Response:", response2)
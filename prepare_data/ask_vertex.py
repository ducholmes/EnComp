import time
import requests
import os
from pathlib import Path

DEFAULT_MODEL = "gemini-2.5-flash"
CLIENT = None


def _get_vertex_client():
    global CLIENT
    if CLIENT is not None:
        return CLIENT

    from google import genai

    CLIENT = genai.Client(
        vertexai=True,
        project="savefiles-185217",
        location="us-central1", ## for llama 3 series
        # location="us-east5", ## for llama 4 series
    )
    return CLIENT


def _get_genai_types():
    from google.genai import types
    return types


def _load_openrouter_api_key():
    candidate_paths = [
        Path.cwd() / ".vscode" / "openrouter_api_key.txt",
        Path(__file__).resolve().parents[1] / ".vscode" / "openrouter_api_key.txt",
        Path.home() / ".vscode" / "openrouter_api_key.txt",
    ]

    for path in candidate_paths:
        if path.exists():
            with path.open() as f:
                key = f.read().strip()
            if key:
                return key

    raise FileNotFoundError(
        "Could not find a non-empty OpenRouter API key in .vscode/openrouter_api_key.txt"
    )


def ask_vertex(prompt, 
               model=DEFAULT_MODEL,
               max_retries=5, 
               retry_delay=5, 
               mock=False,
               temperature=0.0001,
               top_p=1.0,
               max_output_tokens=120,
               request_timeout=45):
    """ 
    Returns:
        Generated text response or None if failed
    """
    
    retries = 0
    if mock:
        return "This is a mock response."

    # Check if model should use Vertex AI or OpenRouter
    use_vertex = "gemini" in model.lower() or "maas" in model.lower()
    
    while retries <= max_retries:
        try:
            if use_vertex:
                types = _get_genai_types()
                client = _get_vertex_client()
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
                
                response_stream = client.models.generate_content_stream(
                    model=model, 
                    contents=contents, 
                    config=generate_content_config
                )
                full_response = ""
                for chunk in response_stream:
                    if chunk.text:
                        full_response += chunk.text
                return full_response.strip()
            else:
                # Use OpenRouter for other models
                openrouter_api_key = _load_openrouter_api_key()
                headers = {
                    'Authorization': f'Bearer {openrouter_api_key}',
                    'Content-Type': 'application/json',
                    'HTTP-Referer': 'https://github.com/openai/codex',
                    'X-Title': 'Compressor',
                }
                
                payload = {
                    'model': model,
                    'messages': [
                        {
                            'role': 'user',
                            'content': prompt
                        }
                    ],
                    'temperature': temperature,
                    'top_p': top_p,
                    'max_tokens': max_output_tokens,
                    'provider': {
                        'quantizations': ['bf16', 'fp16', 'fp8', 'int8']
                    }
                }
                
                response = requests.post(
                    'https://openrouter.ai/api/v1/chat/completions',
                    headers=headers,
                    json=payload,
                    timeout=request_timeout,
                )
                
                response.raise_for_status()
                response_data = response.json()
                
                return response_data['choices'][0]['message']['content'].strip()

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
        model="openai/gpt-oss-120b",
    )
    print("OpenRouter Response:", response2)

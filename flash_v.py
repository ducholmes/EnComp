import vertexai
from vertexai.generative_models import GenerativeModel, Part, GenerationConfig

# Constants
PROJECT_ID = "thao-455704"
LOCATION = "us-central1"
MODEL_ID = "gemini-2.0-flash-lite-001"
vertexai.init(project=PROJECT_ID, location=LOCATION)
model = GenerativeModel(MODEL_ID)


def ask_vertex(prompt: str) -> str:
    """Generates a response from the Vertex AI Gemini model using the given prompt."""
    prompt_part = Part.from_text(prompt)
    response = model.generate_content(
        [prompt_part], generation_config=GenerationConfig(temperature=0.1)
    )

    if response.candidates and response.candidates[0].content.parts:
        return response.candidates[0].content.parts[0].text
    return None

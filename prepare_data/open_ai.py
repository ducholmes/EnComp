import os
import time
from openai import OpenAI

MODEL = "gpt-4.1-mini"
CLIENT = OpenAI(api_key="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")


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


def ask_open(prompt, max_retries=8, retry_delay=10, test=False):
    retries = 0
    if test:
        return "no"

    while retries <= max_retries:
        try:
            response = CLIENT.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=30
            )
            full_response = response.choices[0].message.content.strip()
            return extract_yes_no(full_response, prompt)

        except Exception as e:
            retries += 1
            if retries > max_retries:
                print(f"Failed after {max_retries} attempts. Error: {str(e)}")
                return None
            time.sleep(retry_delay)
            retry_delay *= 1.5


if __name__ == "__main__":
    print(ask_open("Is dog and cat are related?"))

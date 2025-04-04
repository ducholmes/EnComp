from openai import OpenAI
import time

client = OpenAI(
    base_url="https://api.omnistack.sh/openai/v1",
    api_key="osk_d717bcd75843c64b32e651af2e89b404",
)


def ask_llama(prompt, max_retries=3, retry_delay=2):
    retries = 0
    while retries <= max_retries:
        try:
            completion = client.chat.completions.create(
                model="compressing_ft_gen",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=10,
            )
            return completion.choices[0].message.content

        except Exception as e:
            retries += 1
            if retries > max_retries:
                return None
            time.sleep(retry_delay)
            retry_delay *= 1.5


# Example usage
if __name__ == "__main__":
    question = "The capital of Vietnam is ?"
    response = ask_llama(question)
    print(response)

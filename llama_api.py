from openai import OpenAI
import time

client = OpenAI(
    base_url="http://79.160.189.79:14067/v1",
    # base_url="http://175.155.64.234:19300/v1",
    # api_key="osk_d717bcd75843c64b32e651af2e89b404",
    # api_key="0c59580ff9bf1c7c5f470b834f77d3eb76669e9136d56b08299a18aee8423c47",
    api_key="631167300bf1e9df53747886ecde50979ac9bbecfff02ac20ba28a19804ac642"
)


def ask_llama(prompt, max_retries=3, retry_delay=2):
    retries = 0
    while retries <= max_retries:
        try:
            completion = client.chat.completions.create(
                model="llama3.3:70b-instruct-q8_0",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=10,
            )
            return completion.choices[0].message.content

        except Exception as e:
            retries += 1
            if retries > max_retries:
                print("Gave up call llama")
                return None
            time.sleep(retry_delay)
            retry_delay *= 1.5


# Example usage
if __name__ == "__main__":
    question = "The capital of France is ?"
    response = ask_llama(question)
    print(response)

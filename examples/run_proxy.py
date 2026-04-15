import os
import sys

from dotenv import load_dotenv
# from openai import OpenAI
from langchain_openai import ChatOpenAI

def main():
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")

    # client = OpenAI(
    #     api_key=os.getenv("LITELLM_PROXY_API_KEY") or os.getenv("LITELLM_MASTER_KEY", "master_key_test"),
    #     base_url=os.getenv("LITELLM_PROXY_BASE_URL", "http://127.0.0.1:4000/v1"),
    # )
    # model = os.getenv("LITELLM_PROXY_MODEL", "chat-primary")

    # stream = client.chat.completions.create(
    #     model=model,
    #     messages=[{"role": "user", "content": "tell me a historical story"}],
    #     stream=True,
    # )

    # resolved_model = model
    # print("AI response: ", end="")
    # for chunk in stream:
    #     if chunk.model:
    #         resolved_model = chunk.model
    #     if chunk.choices:
    #         text = chunk.choices[0].delta.content or ""
    #         if text:
    #             print(text, end="", flush=True)

    # print(f"\nModel used: {resolved_model}")

llm=ChatOpenAI(model="chat-primary" , api_key="master_key_test" ,base_url=os.getenv("LITELLM_PROXY_BASE_URL" ,"http://127.0.0.1:4000/v1"))


if __name__ == "__main__":
    main()

    response=llm.invoke("Hello")
    print(response.content)
    print(response.response_metadata)

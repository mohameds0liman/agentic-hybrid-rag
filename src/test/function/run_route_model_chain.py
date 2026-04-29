from pathlib import Path
import sys

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.prompt_engineering.chainer import Chain


def main():
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")

    chain_builder = Chain()
    chain = chain_builder.route_model(chain_builder.llm_route)

    sample_input = {
        "question": "what RAG means?", # How tall Pyramids are
        "context": "RAG stands for Retrieval-Augmented Generation.",
    }
    output = chain.invoke(sample_input)

    # Expected output shape:
    # - list[str]: routing label split by newline, typically Knowledge_Base or General_Conversation.
    print(output)


if __name__ == "__main__":
    main()


import asyncio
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
    chain = chain_builder.retrieve()

    sample_input = {
        "question": ["What is Retrieval-Augmented Generation?"],
        "multi_question" : ['What are the best practices for deploying FastAPI in a high-traffic production environment?' , 'What is the most stable Front Framework At scaling?' ,'who is Alice'],
        "top_k": 10,
        "top_rank": 3,
        "collection_name": "base",
        "graph_name": "base",
        "graph_top_k": 10,
    }
    output = asyncio.run(chain.ainvoke(sample_input))

    # Expected output shape:
    # - dict: original input keys + context key.
    # - output["context"] is a combined string with [GRAPH_FACTS] and [DOC_CHUNKS] sections.
    print(output)


if __name__ == "__main__":
    main()


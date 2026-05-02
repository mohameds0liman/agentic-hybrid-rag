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
    chain = chain_builder.load_memory_chain()

    sample_input = {
        "question": "Hello, please remember that I like Python and FastAPI.",
    }
    output = chain.invoke(sample_input)

    # Expected output shape:
    # - PromptValue/text built from MemoryPrompt with history, summary_buffer, and recent_history sections.
    print(output)


if __name__ == "__main__":
    main()


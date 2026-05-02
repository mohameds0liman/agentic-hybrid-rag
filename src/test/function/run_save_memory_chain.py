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
    # chain = chain_builder.save_memory_chain(
    #     answer="Noted. I will remember that you like Python and FastAPI."
    # )

    test_output=chain_builder.save_memory_from_state(
        "Please remember this: I like Python and FastAPI.",    # String
        "Noted. I will remember that you like Python and FastAPI."                # String
    )

    # sample_input = {
    #     "question": "Please remember this: I like Python and FastAPI.",
    # }
    # output = chain.invoke(sample_input)

    # Expected output shape:
    # - str: exactly the same answer passed to save_memory_chain(...).
    print(test_output)


if __name__ == "__main__":
    main()


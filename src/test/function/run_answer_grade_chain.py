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
    chain = chain_builder.answer_grade(chain_builder.llm_flag)

    sample_input = {
        "question": "What is the capital of France?",
        "answer": "The capital of France is Paris.",
    }
    output = chain.invoke(sample_input)

    
    print(output)


if __name__ == "__main__":
    main()


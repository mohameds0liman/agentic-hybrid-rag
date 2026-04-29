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
    chain = chain_builder.multi_query(chain_builder.llm_primary)
## Give him unrelated Question and over 5 Question and see if he will cluster them and combine for similar question 
    sample_input = {
        "question": "How can I scale a FastAPI app for production?, And What is the most stable Front Framework At scaling , How tall are the Pyramids of Egypt , How many of Pyramids Exist in Egypt and out of Egypt ",
    }
    output = chain.invoke(sample_input)

    
    print(output)


if __name__ == "__main__":
    main()


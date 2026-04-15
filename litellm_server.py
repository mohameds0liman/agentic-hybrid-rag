import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

# Prevent LiteLLM from auto-loading .env (and reintroducing DATABASE_URL)
# when it imports its own package internals.
os.environ.setdefault("LITELLM_MODE", "PROD")
load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
config_path = os.path.join(ROOT_DIR, "config", "litellm_proxy.yaml")

# LiteLLM proxy reads config from env. Newer versions expose a module-level `app`
# instead of `create_app`.
os.environ.setdefault("CONFIG_FILE_PATH", config_path)

# Prevent LiteLLM from trying to initialize Prisma/DB (DATABASE_URL is from Langfuse .env).
# LiteLLM sees DATABASE_URL in your .env (set for Langfuse) and tries to
# initialize its own Prisma DB. Since the Python prisma client isn't installed/generated, it crashes.
os.environ.pop("DATABASE_URL", None)

from litellm.proxy.proxy_server import app  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=4000)

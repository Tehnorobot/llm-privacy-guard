import os

from dotenv import load_dotenv

load_dotenv(".env")

LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL")
LITELLM_API_KEY = os.getenv("LITELLM_API_KEY")
LITELLM_MODEL = os.getenv("LITELLM_MODEL")
HYBRID_NER_ROOT = os.getenv("HYBRID_NER_ROOT")
HYBRID_NER_DEVICE = os.getenv("HYBRID_NER_DEVICE", "cpu")
HYBRID_LLM_TIMEOUT_SECONDS = os.getenv("HYBRID_LLM_TIMEOUT_SECONDS", "600")

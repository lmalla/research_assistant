"""Environment configuration and constants for the research assistant."""
import os
import sys

from dotenv import load_dotenv

load_dotenv()

TRUST_THRESHOLD = 5
MIN_GOOD_SOURCES = 2
MAX_RETRIES = 2
SEARCH_RESULT_COUNT = 8
MODEL_NAME = os.environ.get("RESEARCH_ASSISTANT_MODEL", "claude-sonnet-5")


def get_anthropic_api_key() -> str:
    """Return the Anthropic API key from the environment, or exit with a
    clear error message if it isn't set.
    """
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit(
            "ERROR: ANTHROPIC_API_KEY is not set.\n"
            "Set it in your environment or in a .env file, e.g.:\n"
            "  ANTHROPIC_API_KEY=sk-ant-...\n"
        )
    return key

"""Environment-backed configuration."""
import os
from dotenv import load_dotenv

load_dotenv()

MAX_AGENT_ITERATIONS = int(os.getenv("MAX_AGENT_ITERATIONS", "5"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

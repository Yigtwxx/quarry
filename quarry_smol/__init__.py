"""The same agent built with smolagents, to compare with quarry. Never part of the Space."""

import os

# LiteLLM reads these when it is imported. It would load .env into the environment by
# itself, and fetch its price list from the internet.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

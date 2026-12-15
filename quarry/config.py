API_URL = "https://agents-course-unit4-scoring.hf.space"
MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 32_000
MAX_MODEL_CALLS = 30
MAX_TOOL_PAUSES = 100  # requests that only hand a tool result to a paused script
TASK_DEADLINE_S = 900.0
TOOL_DEADLINE_S = 240.0  # one client tool call; a download or an engine can hang
CONCURRENCY = 4
FILE_TTL_S = 3_600
WHISPER_MODEL = "small"
ZEROGPU_DURATION_S = 60  # GPU time to ask for per audio file
PRICE_PER_MTOK = {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00}
WEB_SEARCH_USD = 0.01
# Where the GAIA dataset, the leaderboards and other people's Spaces live.
BLOCKED_DOMAINS = ["huggingface.co", "hf.co", "hf.space"]
GAIA_REPO = "gaia-benchmark/GAIA"
OWNER_ENV = "QUARRY_OWNER"

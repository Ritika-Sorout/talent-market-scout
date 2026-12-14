import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash")

ALLOWED_COUNTRIES = ("gb", "us", "in", "ca", "au", "sg", "de", "fr", "nl")
COUNTRY_CURRENCY = {
    "gb": "GBP",
    "us": "USD",
    "in": "INR",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
}

MIN_RELEVANT = 15
MIN_DISCLOSED = 5
MIN_SOLID_DISCLOSED = 10
MIN_SKILL_DESC_CHARS = 50
MAX_RETRIES = 2
BATCH_SIZE = 50
MAX_PAGE = 3
MAX_PAGES_PER_FETCH = 3
MAX_RESULTS_PER_PAGE = 50
MAX_DAYS_OLD_LIMIT = 90
REQUEST_TIMEOUT_S = 15.0
MAX_TOOL_CALLS_PER_NODE = 3
MAX_AGE_DAYS = 60

# Demand level rubric thresholds (disclosure_share is excluded because
# pay-transparency norms vary by region/employer and confound competition).
# All signals reflect posting demand only, not candidate supply.
OUTLOOK_VOL_THRESHOLD = 30
OUTLOOK_FRESH_7D_THRESHOLD = 0.35
OUTLOOK_TOP1_CONC_MAX = 0.25
OUTLOOK_MIN_SAMPLE_FOR_CONC = 5
DEMAND_HIGH_SCORE = 2
DEMAND_MODERATE_SCORE = 1


REQUIRED_ENV_VARS = ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY")


def require_env() -> None:
    missing = [name for name in REQUIRED_ENV_VARS if not os.getenv(name)]
    if missing:
        raise RuntimeError(
            f"Missing required environment variables: {', '.join(missing)}. "
            "Copy .env.example to .env and fill them in."
        )

ADZUNA_CACHE_DIR = os.getenv("ADZUNA_CACHE_DIR", ".cache/adzuna")
ADZUNA_CACHE_TTL_S = 24 * 60 * 60

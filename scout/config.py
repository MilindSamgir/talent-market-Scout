"""Central configuration. Tunable values live here so they are easy to explain."""
import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


MIN_POSTINGS = _int("MIN_POSTINGS", 15)   # fewer relevant postings than this triggers a broaden+retry
MAX_RETRIES = 2                            # spec: broaden at most twice
BATCH_SIZE = _int("BATCH_SIZE", 100)       # postings per LLM analysis batch
MAX_TOOL_ROUNDS = 4                        # LLM <-> tool loop bound in fetch node
MAX_TOOL_CALLS = 6                         # hard cap on API calls per fetch node run
DESC_CHARS = 600                           # description chars sent to the LLM per posting
DEFAULT_COUNTRY = os.getenv("DEFAULT_COUNTRY", "us")

# Adzuna country codes -> currency (verify against Adzuna docs before relying on it).
COUNTRY_CURRENCY = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}
SUPPORTED_COUNTRIES = set(COUNTRY_CURRENCY)

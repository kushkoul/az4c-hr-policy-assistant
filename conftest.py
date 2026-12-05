import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _live_llm_configured() -> bool:
    return (
        os.environ.get("RUN_LIVE_LLM_TESTS") == "1"
        or bool(os.environ.get("LLM_BASE_URL"))
        or bool(os.environ.get("LLM_API_KEY"))
    )


def pytest_collection_modifyitems(config, items):
    if _live_llm_configured():
        return
    skip_live = pytest.mark.skip(
        reason="Live LLM test: set LLM_BASE_URL / LLM_API_KEY or RUN_LIVE_LLM_TESTS=1 to run."
    )
    for item in items:
        if Path(str(item.fspath)).name in ("test_sample.py", "test_live_smoke.py"):
            item.add_marker(skip_live)

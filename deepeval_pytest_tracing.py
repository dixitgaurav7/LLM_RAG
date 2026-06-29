import os
from pathlib import Path

import pytest
from dotenv import load_dotenv


_ROOT = Path(__file__).resolve().parent
load_dotenv(_ROOT / ".env.local")
load_dotenv(_ROOT / ".env")

os.environ.setdefault("CONFIDENT_TRACE_FLUSH", "1")
os.environ.setdefault("CONFIDENT_TRACE_SAMPLE_RATE", "1.0")
os.environ.setdefault("CONFIDENT_TRACE_ENVIRONMENT", "development")
os.environ.setdefault("CONFIDENT_METRIC_LOGGING_ENABLED", "1")
os.environ.setdefault("CONFIDENT_METRIC_LOGGING_FLUSH", "1")


def _truthy(value: str | None) -> bool:
    return value is not None and value.lower() not in {"0", "false", "no", "off"}


def _confident_api_key() -> str | None:
    return (
        os.getenv("CONFIDENT_API_KEY")
        or os.getenv("CONFIDENT_AI_API_PORTAL")
        or os.getenv("API_KEY")
    )


def pytest_addoption(parser):
    group = parser.getgroup("deepeval")
    group.addoption(
        "--deepeval-no-trace",
        action="store_true",
        help="Disable the per-test DeepEval trace wrapper.",
    )


def pytest_configure(config):
    api_key = _confident_api_key()
    if not api_key:
        return

    from deepeval.tracing import trace_manager
    os.environ.setdefault("CONFIDENT_API_KEY", api_key)
    trace_manager.configure(
        confident_api_key=api_key,
        environment=os.getenv("CONFIDENT_TRACE_ENVIRONMENT", "development"),
        sampling_rate=float(os.getenv("CONFIDENT_TRACE_SAMPLE_RATE", "1.0")),
        tracing_enabled=not _truthy(os.getenv("DEEPEVAL_DISABLE_TRACING")),
    )
    trace_manager._flush_enabled = _truthy(os.getenv("CONFIDENT_TRACE_FLUSH"))
    trace_manager._daemon = not trace_manager._flush_enabled


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    if item.config.getoption("--deepeval-no-trace"):
        yield
        return

    from deepeval.tracing import trace

    markers = sorted(marker.name for marker in item.iter_markers())
    metadata = {
        "pytest_nodeid": item.nodeid,
        "pytest_module": item.module.__name__,
        "pytest_file": str(Path(str(item.fspath)).resolve()),
        "pytest_markers": markers,
    }

    with trace(
        name=f"pytest::{item.nodeid}",
        tags=["pytest", "deepeval", "test"],
        metadata=metadata,
        thread_id=item.nodeid,
    ):
        yield

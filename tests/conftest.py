"""Keep the default suite on the deterministic router.

Auto mode probes Ollama. Tests that want a model pass engine=\"ollama\"
and stub the client. Everyone else stays offline, even if a local daemon
is running.
"""

import pytest


@pytest.fixture(autouse=True)
def _force_offline_agent(monkeypatch):
    monkeypatch.setenv("CARD_SUPPORT_ENGINE", "offline")

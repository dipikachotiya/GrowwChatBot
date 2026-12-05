"""Make the backend package importable from the repository root."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# The P7 lifespan warms MiniLM and Chroma before serving. Unit tests must stay
# fast and must not depend on the model cache, so disable it before app.config
# instantiates Settings. Tests are also offline: never call Groq from pytest.
os.environ["WARMUP_ON_STARTUP"] = "false"
os.environ["GROQ_API_KEY"] = ""

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

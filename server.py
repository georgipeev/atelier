from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Allow webhub (running in a parent/global Python) to resolve local .venv deps if needed.
_venv_sites = [
    ROOT / ".venv" / "Lib" / "site-packages",
    *sorted((ROOT / ".venv" / "lib").glob("python*/site-packages")),
]
for _site in _venv_sites:
    if _site.is_dir() and str(_site) not in sys.path:
        sys.path.append(str(_site))

from atelier_app.main import app  # noqa: E402

__all__ = ["app"]


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)

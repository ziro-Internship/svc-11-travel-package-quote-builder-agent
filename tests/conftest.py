import sys
from pathlib import Path

# Make "import app" work when running pytest from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# On Windows, preload faiss before fastapi/reportlab/cryptography DLLs load
# to avoid transient _swigfaiss DLL initialization errors during test collection.
try:
    import faiss  # noqa: F401
except ImportError:
    pass

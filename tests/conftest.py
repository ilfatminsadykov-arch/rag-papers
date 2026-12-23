"""Общие настройки тестов: модули из src/ импортируются напрямую, логи — во временную папку."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("LOG_DIR", tempfile.mkdtemp(prefix="rag_logs_"))

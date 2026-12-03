"""Cesty projektu. Importuj jako první - přidá kořen projektu do sys.path (balíček racer, migrate_logs)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
FRONTEND_DIST = ROOT / "frontend" / "dist"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
APP_DIR = (BASE_DIR.parent / "sentiment_project" / "house_price_api").resolve()
if str(APP_DIR) not in sys.path:
    sys.path.append(str(APP_DIR))

from app import app as flask_app

# Vercel loads module-level 'app'
app = flask_app
handler = app

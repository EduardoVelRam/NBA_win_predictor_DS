import os
from pathlib import Path
from datetime import datetime, date, timezone
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

load_dotenv()
DB_URL = os.getenv('DATABASE_URL', 'postgresql://nba:nba_local_password@localhost:5432/nba')
APP_TZ = ZoneInfo(os.getenv('APP_TIMEZONE', 'America/Mexico_City'))
ET = ZoneInfo('America/New_York')
POLL_SECONDS = max(20, int(os.getenv('POLL_SECONDS', '30')))
HTTP_INTERVAL = max(.25, float(os.getenv('HTTP_INTERVAL', '.45')))
MODEL_PATH = Path(os.getenv('MODEL_PATH', 'models/forecast.joblib'))
INJURY_MAX_HOURS = float(os.getenv('INJURY_MAX_HOURS', '24'))

def utcnow():
    return datetime.now(timezone.utc)

def dt(value):
    return datetime.fromisoformat(str(value).replace('Z', '+00:00')).astimezone(timezone.utc)

def season_start(today=None):
    today = today or datetime.now(ET).date()
    return date(today.year if today.month >= 9 else today.year-1, 10, 1)

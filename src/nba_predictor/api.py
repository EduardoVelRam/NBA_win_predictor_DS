"""Adaptador de la API pública no oficial de ESPN; no requiere clave."""
import time
import threading
from datetime import timedelta
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from .config import HTTP_INTERVAL, dt, ET

BASE = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba'

class NBAClient:
    def __init__(self):
        self.local = threading.local()
        self.lock = threading.Lock()
        self.last = 0.

    def get(self, endpoint, **params):
        # Limitar la frecuencia global y respetar Retry-After.
        if not hasattr(self.local, 'session'):
            s = requests.Session()
            s.headers['User-Agent'] = 'NBAWinPredictor/0.1 (personal analytics)'
            s.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
                status_forcelist=[429, 500, 502, 503, 504], allowed_methods=['GET'])))
            self.local.session = s
        with self.lock:
            time.sleep(max(0., HTTP_INTERVAL-(time.monotonic()-self.last)))
            self.last = time.monotonic()
        r = self.local.session.get(f'{BASE}/{endpoint}', params=params, timeout=(8, 35))
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, dict):
            raise ValueError(f'Unexpected {endpoint} response')
        return data

    def scoreboard(self, day):
        data = self.get('scoreboard', dates=day.strftime('%Y%m%d'), limit=100)
        if not isinstance(data.get('events'), list):
            raise ValueError('Scoreboard missing events')
        return [g for event in data['events'] if (g := parse_event(event)) is not None]

    def summary(self, game_id):
        data = self.get('summary', event=game_id)
        if not isinstance(data.get('boxscore'), dict):
            raise ValueError(f'Game {game_id}: missing boxscore')
        return data

    def injuries(self):
        return parse_injuries(self.get('injuries'))


def days(start, end):
    while start <= end:
        yield start
        start += timedelta(days=1)


def parse_event(e):
    # Excluir pretemporada, All-Star y playoffs; solo temporada regular.
    if str(e.get('season', {}).get('type')) != '2':
        return None
    c = e['competitions'][0]
    notes=' '.join(str(n.get('headline','')) for n in c.get('notes',[])).lower()
    if c.get('type', {}).get('abbreviation') in {'ASG'} or 'all-star' in e.get('name','').lower() or ('cup' in notes and ('championship' in notes or ' final' in notes) and 'semifinal' not in notes and 'quarterfinal' not in notes):
        return None
    by = {v['homeAway']: v for v in c['competitors']}
    h, a = by['home'], by['away']
    s = c.get('status', e.get('status', {})); typ = s.get('type', {})
    if any(x in typ.get('name', '').lower() for x in ('postponed','canceled','cancelled','suspended')):
        state = 'unavailable'
    else:
        state = typ.get('state', 'pre')
    def score(x):
        try: return int(x.get('score', 0))
        except (ValueError, TypeError): return 0
    return dict(id=str(e['id']), tip=dt(e['date']).isoformat(), season=int(e['season']['year']),
        home=str(h['team']['id']), away=str(a['team']['id']),
        home_name=h['team'].get('displayName', h['team'].get('name','')),
        away_name=a['team'].get('displayName', a['team'].get('name','')),
        home_abbr=h['team'].get('abbreviation',''), away_abbr=a['team'].get('abbreviation',''),
        hs=score(h), as_=score(a), state=state, completed=bool(typ.get('completed')) and state=='post',
        period=int(s.get('period') or 0), clock=s.get('displayClock','0:00'),
        venue=c.get('venue', {}).get('fullName','Unknown'), neutral=bool(c.get('neutralSite',False)),
        status=typ.get('shortDetail',state),
        day=dt(e['date']).astimezone(ET).date().isoformat())


def parse_injuries(data):
    groups = data.get('injuries')
    if not isinstance(groups, list):
        raise ValueError('Injury feed missing injuries list')
    rows = []
    for group in groups:
        team = group.get('team', {})
        team_id = str(group.get('id') or team.get('id') or '')
        for item in group.get('injuries', []):
            athlete = item.get('athlete', {})
            status = item.get('status') or item.get('type', {}).get('description') or 'Unknown'
            if isinstance(status, dict): status = status.get('name','Unknown')
            if athlete.get('id') and team_id:
                rows.append(dict(team=team_id, player=str(athlete['id']),
                    name=athlete.get('displayName', athlete.get('fullName','Unknown')),
                    status=str(status), detail=item.get('longComment') or item.get('shortComment') or '',
                    report_date=item.get('date','')))
    if groups and not rows and any(g.get('injuries') for g in groups):
        raise ValueError('Injury feed schema changed')
    return rows

"""Persistencia PostgreSQL: eventos, resúmenes, lesiones y predicciones."""
from .config import DB_URL, utcnow

SCHEMA = '''
CREATE TABLE IF NOT EXISTS games (
 id text PRIMARY KEY, tip timestamptz NOT NULL, season integer NOT NULL,
 state text NOT NULL, payload jsonb NOT NULL, summary jsonb,
 updated_at timestamptz NOT NULL DEFAULT now(), summary_at timestamptz,
 final_summary boolean NOT NULL DEFAULT false);
CREATE INDEX IF NOT EXISTS games_tip_idx ON games(tip);
CREATE TABLE IF NOT EXISTS injury_snapshots (
 captured_at timestamptz PRIMARY KEY, payload jsonb NOT NULL);
CREATE TABLE IF NOT EXISTS predictions (
 id bigserial PRIMARY KEY, game_id text NOT NULL REFERENCES games(id),
 captured_at timestamptz NOT NULL DEFAULT now(), mode text NOT NULL,
 model_version text NOT NULL, payload jsonb NOT NULL);
CREATE INDEX IF NOT EXISTS pred_game_idx ON predictions(game_id,captured_at);
CREATE TABLE IF NOT EXISTS live_snapshots (
 game_id text NOT NULL REFERENCES games(id), captured_at timestamptz NOT NULL,
 payload jsonb NOT NULL, PRIMARY KEY(game_id,captured_at));
'''

class Store:
    def __init__(self, url=DB_URL): self.url=url
    def connect(self):
        import psycopg
        from psycopg.rows import dict_row
        return psycopg.connect(self.url, row_factory=dict_row, connect_timeout=5)
    @staticmethod
    def json(value):
        from psycopg.types.json import Jsonb
        return Jsonb(value)
    def init(self):
        with self.connect() as conn: conn.execute(SCHEMA)
    def upsert_games(self, games):
        if not games: return
        with self.connect() as conn, conn.cursor() as cur:
            cur.executemany('''INSERT INTO games(id,tip,season,state,payload) VALUES(%s,%s,%s,%s,%s)
              ON CONFLICT(id) DO UPDATE SET tip=excluded.tip,season=excluded.season,state=excluded.state,
              payload=excluded.payload,updated_at=now()''',
              [(g['id'],g['tip'],g['season'],g['state'],self.json(g)) for g in games])
    def save_summary(self, game, summary, final=False):
        now=utcnow()
        with self.connect() as conn:
            conn.execute('UPDATE games SET summary=%s,summary_at=%s,final_summary=%s WHERE id=%s',
                         (self.json(summary),now,final,game['id']))
            if game['state']=='in':
                conn.execute('INSERT INTO live_snapshots VALUES(%s,%s,%s) ON CONFLICT DO NOTHING',
                             (game['id'],now,self.json({'game':game,'boxscore':summary.get('boxscore',{})})))
    def pending(self, start, end):
        with self.connect() as conn:
            return [r['payload'] for r in conn.execute('''SELECT payload FROM games WHERE tip >= %s AND tip < %s
             AND state='post' AND NOT final_summary ORDER BY tip''',(start,end)) if r['payload']['completed']]
    def history(self, until=None, with_plays=True):
        until=until or utcnow()
        with self.connect() as conn:
            column='summary' if with_plays else "jsonb_build_object('boxscore',summary->'boxscore') AS summary"
            return list(conn.execute(f'SELECT payload AS game,{column} FROM games WHERE final_summary AND tip<%s ORDER BY tip,id',(until,)))
    def recent_games(self, start, end):
        with self.connect() as conn:
            return list(conn.execute('SELECT payload AS game,summary,summary_at,updated_at FROM games WHERE tip >= %s AND tip < %s ORDER BY tip,id',(start,end)))
    def save_injuries(self, rows):
        with self.connect() as conn:
            conn.execute('INSERT INTO injury_snapshots VALUES(%s,%s)',(utcnow(),self.json(rows)))
    def injury_history(self):
        with self.connect() as conn:
            return list(conn.execute('SELECT * FROM injury_snapshots ORDER BY captured_at'))
    def save_prediction(self, gid, mode, version, payload):
        with self.connect() as conn:
            conn.execute('INSERT INTO predictions(game_id,mode,model_version,payload) VALUES(%s,%s,%s,%s)',(gid,mode,version,self.json(payload)))
    def predictions(self, gid):
        with self.connect() as conn:
            return list(conn.execute('SELECT captured_at,mode,model_version,payload FROM predictions WHERE game_id=%s ORDER BY captured_at',(gid,)))
    def settled_predictions(self):
        with self.connect() as conn:
            return list(conn.execute('''SELECT DISTINCT ON (p.game_id) p.game_id,p.captured_at,p.payload,g.payload AS game
             FROM predictions p JOIN games g ON g.id=p.game_id WHERE p.mode='pregame' AND g.final_summary
             AND p.captured_at<g.tip ORDER BY p.game_id,p.captured_at DESC'''))

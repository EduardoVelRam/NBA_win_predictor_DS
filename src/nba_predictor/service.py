"""Orquestación ETL y pronósticos; el proceso worker es independiente de Streamlit."""
import logging
from datetime import datetime, timedelta, time as daytime
from concurrent.futures import ThreadPoolExecutor, as_completed
from .config import ET, utcnow, dt, INJURY_MAX_HOURS
from .api import days
from .features import History, InjuryIndex, game_metrics
from .model import forecast

log=logging.getLogger(__name__)

def span(start,end):
    return datetime.combine(start,daytime.min,ET),datetime.combine(end+timedelta(days=1),daytime.min,ET)


def compact(s):
    return {k:s[k] for k in ('boxscore','plays','header','gameInfo') if k in s}


def fetch_final(store,client,g):
    s=compact(client.summary(g['id']))
    # Validar antes de marcar como final. Una respuesta incompleta se reintenta.
    game_metrics(g,s)
    state=s.get('header',{}).get('competitions',[{}])[0].get('status',{}).get('type',{})
    if state and not state.get('completed'): raise ValueError('Summary not final yet')
    store.save_summary(g,s,final=True)


def backfill(store,client,start,end,workers=3):
    failures=[]; n=0
    for day in days(start,end):
        try: store.upsert_games(client.scoreboard(day))
        except Exception as e: failures.append(f'{day}: {e}'); log.warning('Schedule %s: %s',day,e)
    pending=store.pending(*span(start,end)); log.info('Completed games awaiting box scores: %d',len(pending))
    with ThreadPoolExecutor(max_workers=max(1,min(workers,4))) as pool:
        tasks={pool.submit(fetch_final,store,client,g):g for g in pending}
        for future in as_completed(tasks):
            try: future.result(); n+=1
            except Exception as e: failures.append(f"{tasks[future]['id']}: {e}"); log.warning('%s',failures[-1])
            if n and n%100==0: log.info('Saved %d games',n)
    return {'saved':n,'failures':failures}


def refresh(store,client,model=None,refresh_injuries=True,refresh_schedule=True,pregame=True):
    now=utcnow(); today=now.astimezone(ET).date(); warnings=[]
    if refresh_schedule:
        for day in days(today-timedelta(days=1),today+timedelta(days=7)):
            try: store.upsert_games(client.scoreboard(day))
            except Exception as e: warnings.append(f'{day}: {e}')
    else:
        # Cada ciclo actualizar hoy y ayer, incluyendo encuentros que terminan pasada medianoche.
        for day in (today-timedelta(days=1),today):
            try: store.upsert_games(client.scoreboard(day))
            except Exception as e: warnings.append(f'{day}: {e}')
    if refresh_injuries:
        try: store.save_injuries(client.injuries())
        except Exception as e: warnings.append(f'Injuries: {e}')
    for g in store.pending(*span(today-timedelta(days=2),today)):
        try: fetch_final(store,client,g)
        except Exception as e: warnings.append(f"Final {g['id']}: {e}")
    games=store.recent_games(*span(today-timedelta(days=1),today+timedelta(days=7)))
    # Calcular perfiles previos usando solo resúmenes finales; para el directo congelar lesiones al inicio.
    records=store.history(with_plays=False) if model else []; index=InjuryIndex(store.injury_history()) if model else None
    hist=History(); cursor=0
    def cutoff_for(item):
        return min(now,dt(item['game']['tip']))-timedelta(hours=4)
    for item in sorted(games,key=cutoff_for):
        g=item['game']; state=g['state']; tip=dt(g['tip'])
        if state not in ('pre','in') or (state=='pre' and (not pregame or tip<=now)): continue
        if (utcnow()-item['updated_at']).total_seconds()>900:
            warnings.append(f"Stale scoreboard for {g['id']}; no new forecast"); continue
        summary=item['summary']
        if state=='in':
            try: summary=compact(client.summary(g['id'])); store.save_summary(g,summary)
            except Exception as e: warnings.append(f"Live {g['id']}: {e}")
        if not model: continue
        # No incorporar partidos cuyo inicio es posterior al corte. Margen de cuatro horas para evitar solapamiento histórico.
        cutoff=cutoff_for(item)
        while cursor<len(records) and dt(records[cursor]['game']['tip'])<cutoff:
            r=records[cursor]; cursor+=1
            try: hist.add(r['game'],r['summary'])
            except (ValueError,KeyError,TypeError): continue
        injury_cut=min(now,tip); injuries,stamp=index.at(injury_cut)
        f,meta=hist.features(g,injuries); meta['injury_timestamp']=stamp.isoformat() if stamp else None
        prediction=forecast(model,f,meta,g,summary)
        if prediction: store.save_prediction(g['id'],prediction['mode'],model['version'],prediction)
    for warning in warnings: log.warning('%s',warning)
    return warnings

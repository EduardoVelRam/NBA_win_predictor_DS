"""Interfaz CLI para descargar, entrenar y actualizar."""
import argparse
import json
import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from .config import ET, season_start, POLL_SECONDS, MODEL_PATH
from .api import NBAClient
from .db import Store
from .model import train,load_model
from .service import backfill,refresh


def main():
    p=argparse.ArgumentParser(description='NBA Win Predictor'); sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('init-db'); b=sub.add_parser('backfill'); b.add_argument('--start',type=date.fromisoformat); b.add_argument('--end',type=date.fromisoformat); b.add_argument('--seasons',type=int,default=2,help='Completed seasons plus current season'); b.add_argument('--workers',type=int,default=3)
    sub.add_parser('train'); sub.add_parser('refresh'); w=sub.add_parser('watch'); w.add_argument('--interval',type=int,default=POLL_SECONDS); w.add_argument('--retrain-daily',action='store_true')
    a=p.parse_args(); logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s'); store=Store(); store.init(); client=NBAClient()
    if a.command=='init-db': print('Database initialized'); return
    def training():
        model=train(store.history()); out=Path('reports/model_report.json'); out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(model['report'],indent=2),encoding='utf-8'); print(f'Model saved: {MODEL_PATH}\nReport: {out}',flush=True); return model
    if a.command=='backfill':
        today=datetime.now(ET).date(); start=a.start or season_start(today).replace(year=season_start(today).year-max(0,a.seasons)); end=a.end or today
        if end<start: p.error('--end must not precede --start')
        result=backfill(store,client,start,end,a.workers); print(json.dumps(result,indent=2)); return
    if a.command=='train': training(); return
    if a.command=='refresh': refresh(store,client,load_model()); return
    last_inj=last_pre=last_schedule=0.; last_train=None
    while True:
        t=time.monotonic(); today=datetime.now(ET).date()
        try:
            if a.retrain_daily and last_train!=today:
                # El entrenamiento se realiza al iniciar y una vez por día; conservar modelo anterior ante error.
                try: training(); last_train=today
                except Exception: logging.exception('Daily training failed'); last_train=today
            i=not last_inj or t-last_inj>=300; s=not last_schedule or t-last_schedule>=300; pre=not last_pre or t-last_pre>=300
            refresh(store,client,load_model(),i,s,pre)
            if i: last_inj=t
            if s: last_schedule=t
            if pre: last_pre=t
        except Exception: logging.exception('Refresh failed; retrying next cycle')
        time.sleep(max(1,max(20,a.interval)-(time.monotonic()-t)))

if __name__=='__main__': main()

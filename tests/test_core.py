from datetime import datetime,timedelta,timezone
import numpy as np
import pytest
from nba_predictor.api import parse_event,parse_injuries
from nba_predictor.features import History, game_metrics, remaining, historical_live, InjuryIndex
from nba_predictor.model import build_examples,split_days,partitions,train,forecast,load_model


def fixture_game(i):
    # Datos artificiales exclusivos de pruebas, no forman parte de la aplicación.
    rng=np.random.default_rng(i+12); tip=datetime(2024,10,1,23,tzinfo=timezone.utc)+timedelta(days=i)
    h,a=(str(i%6),str((i+1)%6)); hs=int(rng.integers(98,133)); aw=int(rng.integers(98,133)); aw+=int(hs==aw)
    g=dict(id=str(i),tip=tip.isoformat(),day=tip.date().isoformat(),season=2025,home=h,away=a,home_name=h,away_name=a,home_abbr=h,away_abbr=a,hs=hs,as_=aw,state='post',completed=True,period=4,clock='0:00',venue=h,neutral=False,status='Final')
    labels=['MIN','PTS','FG','3PT','FT','REB','AST','STL','BLK','TO','OREB','DREB','PF','+/-']; teams=[]
    for tid,score in [(h,hs),(a,aw)]:
        athletes=[]
        for j in range(8):
            pts=score//8+(score%8 if j==0 else 0)
            athletes.append({'athlete':{'id':tid+'p'+str(j),'displayName':tid+'p'+str(j)},'stats':['30',str(pts),'5-11','1-4','2-3','5','3','1','1','2','1','4','2','1']})
        teams.append({'team':{'id':tid},'statistics':[{'labels':labels,'athletes':athletes}]})
    plays=[]
    for q in range(1,5):
        for elapsed in (120,300,600):
            frac=((q-1)*720+elapsed)/2880; clock=720-elapsed
            plays.append({'period':{'number':q},'clock':{'displayValue':f'{clock//60}:{clock%60:02d}'},'homeScore':int(hs*frac),'awayScore':int(aw*frac),'type':{'text':'Jump Shot'},'team':{'id':h}})
    return {'game':g,'summary':{'boxscore':{'players':teams},'plays':plays}}


def test_parser():
    event={'id':'123','date':'2025-01-01T00:00Z','season':{'year':2025,'type':2},'competitions':[{'competitors':[{'homeAway':'home','team':{'id':'1'},'score':'100'},{'homeAway':'away','team':{'id':'2'},'score':'99'}],'status':{'period':4,'displayClock':'0:00','type':{'state':'post','completed':True}}}]}
    assert parse_event(event)['hs']==100
    event['season']['type']=3; assert parse_event(event) is None
    assert parse_injuries({'injuries':[{'id':'1','injuries':[{'athlete':{'id':'4','displayName':'A'},'status':'Out'}]}]})[0]['player']=='4'
    with pytest.raises(ValueError): parse_injuries({})


def test_history_and_injuries():
    r=fixture_game(0); g=r['game']; hist=History(); f,_=hist.features(g); assert f['h_season_games']==0
    metrics,p=game_metrics(g,r['summary']); assert metrics[g['home']]['net']==pytest.approx(-metrics[g['away']]['net']); assert len(p)==16
    hist.add(g,r['summary']); upcoming=fixture_game(6)['game']; f0,m0=hist.features(upcoming); f1,m1=hist.features(upcoming,[{'team':g['home'],'player':p[0]['player'],'status':'Out'}]); assert f0==f1; assert m1['injury_margin_delta']<m0['injury_margin_delta']
    now=datetime.now(timezone.utc); idx=InjuryIndex([{'captured_at':now,'payload':[]}]); assert idx.at(now-timedelta(seconds=1))[0] is None; assert idx.at(now)[0]==[]; assert idx.at(now+timedelta(days=2))[0] is None


def test_live_context():
    assert remaining(1,'12:00')==2880; assert remaining(5,'3:30')==210; assert remaining(4,'0:00')==0
    r=fixture_game(0); h=History(); f,_=h.features(r['game']); rows=historical_live(r['game'],r['summary'],f); assert rows[0]['live_home_score']<r['game']['hs']; assert rows[0]['pbp_available']==1; assert rows[0]['home_live_foul']==0


def test_temporal_and_end_to_end(tmp_path):
    records=[fixture_game(i) for i in range(100)]; pre,live,skipped=build_examples(records); assert not skipped; assert pre.iloc[0].h_season_games==0
    bounds=split_days(pre); a,b,c=partitions(live,bounds); assert not set(a.game_id)&set(b.game_id); assert not set(b.game_id)&set(c.game_id)
    path=tmp_path/'model.joblib'; m=train(records,path); assert m['live'] is not None; assert load_model(path)['version']==m['version']
    h=History(); [h.add(r['game'],r['summary']) for r in records]; g=fixture_game(100)['game']; g.update(state='pre',period=0,clock='0:00',hs=0,as_=0); f,meta=h.features(g); p=forecast(m,f,meta,g); assert p['home_probability']+p['away_probability']==pytest.approx(1); assert p['expected_home']>0
    g.update(state='in',period=4,clock='3:30',hs=98,as_=92); p=forecast(m,f,meta,g); assert p['expected_home']>=98 and p['expected_away']>=92

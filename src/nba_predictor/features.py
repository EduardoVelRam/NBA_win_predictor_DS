"""Ingeniería de características sin información del partido a pronosticar."""
from collections import defaultdict, deque
from bisect import bisect_right
from datetime import timedelta
import math
import numpy as np
from .config import dt, ET, INJURY_MAX_HOURS


def num(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else 0.
    except (ValueError, TypeError): return 0.


def ratio(a,b): return a/b if b>0 else 0.


def pair(s):
    parts=str(s).split('-')
    return (num(parts[0]),num(parts[1])) if len(parts)==2 else (0.,0.)


def minutes(s):
    parts=str(s).split(':')
    return num(parts[0])+num(parts[1])/60 if len(parts)==2 else num(s)


def player_rows(summary):
    rows=[]
    for team in summary.get('boxscore',{}).get('players',[]):
        tid=str(team.get('team',{}).get('id',''))
        for group in team.get('statistics',[]):
            labels=group.get('labels',[])
            if 'MIN' not in labels or 'PTS' not in labels: continue
            for p in group.get('athletes',[]):
                athlete=p.get('athlete',{})
                if not athlete.get('id') or p.get('didNotPlay') or not p.get('stats'): continue
                d=dict(zip(labels,p['stats'])); fg,fga=pair(d.get('FG')); th,tha=pair(d.get('3PT')); ft,fta=pair(d.get('FT'))
                r=dict(team=tid,player=str(athlete['id']),name=athlete.get('displayName','Unknown'),
                    min=minutes(d.get('MIN')),pts=num(d.get('PTS')),reb=num(d.get('REB')),ast=num(d.get('AST')),
                    stl=num(d.get('STL')),blk=num(d.get('BLK')),tov=num(d.get('TO',d.get('TOV'))),
                    oreb=num(d.get('OREB')),dreb=num(d.get('DREB')),pf=num(d.get('PF')),
                    fg=fg,fga=fga,three=th,threea=tha,ft=ft,fta=fta,pm=num(d.get('+/-')))
                if r['min']>0 or r['pts']>0: rows.append(r)
            break
    return rows


def team_box(summary, tid, players):
    team=next((x for x in summary.get('boxscore',{}).get('teams',[]) if str(x.get('team',{}).get('id'))==tid),{})
    st={x.get('name'):x.get('displayValue',x.get('value')) for x in team.get('statistics',[])}
    ps=[p for p in players if p['team']==tid]
    def total(k): return sum(p[k] for p in ps)
    def stat(name,k): return num(st[name]) if name in st else total(k)
    def made(name,k,a): return pair(st[name]) if name in st else (total(k),total(a))
    fg,fga=made('fieldGoalsMade-fieldGoalsAttempted','fg','fga')
    th,tha=made('threePointFieldGoalsMade-threePointFieldGoalsAttempted','three','threea')
    ft,fta=made('freeThrowsMade-freeThrowsAttempted','ft','fta')
    return dict(fg=fg,fga=fga,three=th,threea=tha,ft=ft,fta=fta,
        reb=stat('totalRebounds','reb'),oreb=stat('offensiveRebounds','oreb'),dreb=stat('defensiveRebounds','dreb'),
        ast=stat('assists','ast'),stl=stat('steals','stl'),blk=stat('blocks','blk'),
        tov=stat('totalTurnovers','tov') if 'totalTurnovers' in st else stat('turnovers','tov'),
        pf=stat('fouls','pf'))


TEAM_DEFAULT={'pts':114.,'opp_pts':114.,'ortg':114.,'drtg':114.,'net':0.,'pace':99.,'efg':.54,'ts':.57,
    'tov_rate':.13,'oreb_rate':.25,'ftr':.24,'three_rate':.39,'ast':25.,'reb':44.,'stl':7.,'blk':5.,
    'tov':14.,'fg_pct':.47,'three_pct':.36,'ft_pct':.78,'win':.5,'margin':0.}
PLAYER_DEFAULT={'rot_pts':114.,'rot_reb':44.,'rot_ast':25.,'rot_ts':.57,'rot_usage':.20,'rot_gmsc':90.,'rot_pm':0.,'rot_minutes':240.,'rot_stl':7.,'rot_blk':5.,'rot_tov':14.,'top3_gmsc':45.,'top3_pts':55.,'top3_usage':.24,'top3_ts':.57}


def game_metrics(game, summary):
    players=player_rows(summary)
    h,a=game['home'],game['away']; boxes={t:team_box(summary,t,players) for t in (h,a)}
    if min(boxes[h]['fga'],boxes[a]['fga'])<=0 or min(sum(p['team']==t for p in players) for t in (h,a))<5: raise ValueError('Incomplete team or player box score')
    poss=max(1.,np.mean([b['fga']+.44*b['fta']-b['oreb']+b['tov'] for b in boxes.values()]))
    # Las posesiones son estimadas, no las oficiales de tracking.
    period=max(4,game.get('period',4)); pace=poss*48/(48+5*(period-4))
    out={}
    for t,o,pts,opp in [(h,a,game['hs'],game['as_']),(a,h,game['as_'],game['hs'])]:
        b=boxes[t]; ob=boxes[o]
        out[t]=dict(pts=pts,opp_pts=opp,ortg=100*pts/poss,drtg=100*opp/poss,net=100*(pts-opp)/poss,pace=pace,
            efg=ratio(b['fg']+.5*b['three'],b['fga']),ts=ratio(pts,2*(b['fga']+.44*b['fta'])),
            tov_rate=ratio(b['tov'],b['fga']+.44*b['fta']+b['tov']),oreb_rate=ratio(b['oreb'],b['oreb']+ob['dreb']),
            ftr=ratio(b['fta'],b['fga']),three_rate=ratio(b['threea'],b['fga']),ast=b['ast'],reb=b['reb'],stl=b['stl'],blk=b['blk'],tov=b['tov'],
            fg_pct=ratio(b['fg'],b['fga']),three_pct=ratio(b['three'],b['threea']),ft_pct=ratio(b['ft'],b['fta']),win=float(pts>opp),margin=pts-opp)
    for p in players:
        b=boxes.get(p['team'],{}); p['gmsc']=p['pts']+.4*p['fg']-.7*p['fga']-.4*(p['fta']-p['ft'])+.7*p['oreb']+.3*p['dreb']+p['stl']+.7*p['ast']+.7*p['blk']-.4*p['pf']-p['tov']
        p['ts']=ratio(p['pts'],2*(p['fga']+.44*p['fta']))
        p['usage']=ratio((p['fga']+.44*p['fta']+p['tov'])*(48+5*(period-4)),p['min']*(b.get('fga',0)+.44*b.get('fta',0)+b.get('tov',0)))
    return out,players


class InjuryIndex:
    def __init__(self, snapshots=()):
        rows=sorted(snapshots,key=lambda x:x['captured_at']); self.times=[dt(x['captured_at']) for x in rows]; self.rows=[x['payload'] for x in rows]
    def at(self, timestamp):
        i=bisect_right(self.times,timestamp)-1
        if i<0: return None,None
        captured=self.times[i]
        if timestamp-captured>timedelta(hours=INJURY_MAX_HOURS): return None,captured
        return self.rows[i],captured


def absence(status):
    s=status.lower().replace('-',' ')
    if any(x in s for x in ('out','suspension','suspended','inactive')): return 1.
    if 'doubtful' in s: return .75
    if 'questionable' in s or 'day to day' in s or 'game time' in s: return .5
    if 'probable' in s: return .25
    return None


class History:
    def __init__(self):
        self.teams=defaultdict(lambda: deque(maxlen=100)); self.elo=defaultdict(lambda:1500.); self.season=None
    def prepare(self, season):
        if self.season!=season:
            if self.season is not None:
                self.elo=defaultdict(lambda:1500.,{k:1500+.75*(v-1500) for k,v in self.elo.items()})
            self.season=season
    def add(self,g,s):
        self.prepare(g['season']); metrics,players=game_metrics(g,s)
        for t,o in [(g['home'],g['away']),(g['away'],g['home'])]:
            self.teams[t].append(dict(tip=dt(g['tip']),season=g['season'],metrics=metrics[t],players=[p for p in players if p['team']==t],opponent=o,venue=g['venue'],home=t==g['home'],neutral=g['neutral']))
        h,a=g['home'],g['away']; expected=1/(1+10**(-(self.elo[h]-self.elo[a]+(0 if g['neutral'] else 65))/400))
        delta=20*(float(g['hs']>g['as_'])-expected); self.elo[h]+=delta; self.elo[a]-=delta
    def profile(self,t,season):
        hist=list(self.teams[t]); current=[x for x in hist if x['season']==season]; sample=(current or hist)[-10:]
        by=defaultdict(list)
        for x in sample:
            for p in x['players']: by[p['player']].append(p)
        rows=[]
        for pid,ps in by.items():
            games=len(ps); n=len(sample); mean=lambda k:float(np.mean([p[k] for p in ps])); mins=mean('min')
            rows.append(dict(player=pid,name=ps[-1]['name'],games=games,appearance=games/n,min=mins,
                expected_min=mins*games/n,pts=mean('pts'),reb=mean('reb'),ast=mean('ast'),stl=mean('stl'),blk=mean('blk'),tov=mean('tov'),
                ts=ratio(sum(p['pts'] for p in ps),2*sum(p['fga']+.44*p['fta'] for p in ps)),usage=mean('usage'),gmsc=mean('gmsc'),pm=mean('pm')))
        return sorted(rows,key=lambda p:p['expected_min'],reverse=True)
    def team_features(self,t,g,injuries):
        hist=list(self.teams[t]); curr=[x for x in hist if x['season']==g['season']]; basis=curr or hist[-20:]; out={}
        for label,seq in [('s',basis),('r5',basis[-5:]),('r10',basis[-10:])]:
            for k,prior in TEAM_DEFAULT.items():
                # Suavizar las muestras pequeñas hacia una referencia fija.
                out[f'{label}_{k}']=(sum(x['metrics'][k] for x in seq)+3*prior)/(len(seq)+3)
        tip=dt(g['tip']); day=tip.astimezone(ET).date(); prev=hist[-1] if hist else None
        gap=(day-prev['tip'].astimezone(ET).date()).days if prev else 4
        out.update(rest=min(7,max(0,gap-1)),b2b=float(gap==1),games4=sum(0<(day-x['tip'].astimezone(ET).date()).days<=3 for x in hist),
            games7=sum(0<(day-x['tip'].astimezone(ET).date()).days<=6 for x in hist),prev_margin=prev['metrics']['margin'] if prev else 0.,
            prev_win=prev['metrics']['win'] if prev else .5,prev_away=float(not prev['home']) if prev else .5,
            venue_change=float(prev['venue']!=g['venue']) if prev else .5,prev_opp_elo=self.elo[prev['opponent']]-1500 if prev else 0.,
            elo=self.elo[t]-1500,season_games=len(curr))
        opponent=g['away'] if t==g['home'] else g['home']; h2h=[x for x in hist if x['opponent']==opponent][-5:]
        out['h2h_margin']=sum(x['metrics']['margin'] for x in h2h)/(len(h2h)+3); out['h2h_games']=len(h2h)
        profiles=self.profile(t,g['season']); total_min=sum(p['expected_min'] for p in profiles)
        if not profiles: out.update(PLAYER_DEFAULT)
        else:
            for k in ('pts','reb','ast','gmsc','pm','stl','blk','tov'):
                out['rot_'+k]=sum(p[k]*p['appearance'] for p in profiles)
            for k in ('ts','usage'):
                out['rot_'+k]=ratio(sum(p[k]*p['expected_min'] for p in profiles),total_min)
            out['rot_minutes']=total_min
            top=profiles[:3]
            for k in ('gmsc','pts'): out['top3_'+k]=sum(p[k]*p['appearance'] for p in top)
            for k in ('usage','ts'): out['top3_'+k]=ratio(sum(p[k]*p['expected_min'] for p in top),sum(p['expected_min'] for p in top))
        # Lesiones: ajuste de escenario respecto a la participación reciente, no efecto causal estimado.
        by={p['player']:p for p in profiles}; details=[]; loss=0.
        for row in injuries or []:
            if row['team']!=t: continue
            p=by.get(row['player']); prob=absence(row['status']); impact=0.
            if p and prob is not None:
                # La ausencia ya reflejada en partidos recientes no se cuenta nuevamente.
                incremental=max(0.,p['appearance']-(1-prob))
                impact=incremental*max(0.,p['gmsc']-0.15*p['min'])*.45
                loss+=impact
            details.append({**row,'matched':p is not None,'expected_loss':round(impact,3),'minutes':round(p['expected_min'],2) if p else None})
        return out,loss,details
    def features(self,g,injuries=None):
        self.prepare(g['season']); h,hl,hd=self.team_features(g['home'],g,injuries); a,al,ad=self.team_features(g['away'],g,injuries)
        f={'home_adv':float(not g['neutral'])}
        for k in h: f['h_'+k]=h[k]; f['a_'+k]=a[k]; f['d_'+k]=h[k]-a[k]
        return f,{'injury_margin_delta':float(np.clip(al-hl,-15,15)), 'injuries':hd+ad,'injury_known':injuries is not None,
            'home_games':h['season_games'],'away_games':a['season_games']}


def clock_seconds(clock):
    parts=str(clock).split(':')
    return max(0.,num(parts[0])*60+num(parts[1]) if len(parts)==2 else num(clock))


def remaining(period,clock):
    if period<=0: return 48*60.
    return max(0,4-period)*720+min(720 if period<=4 else 300,clock_seconds(clock))


def live_features(pre,period,clock,hs,away_score):
    rem=remaining(period,clock); elapsed=(period-1)*720 if period<=4 else 2880+(period-5)*300
    elapsed+=max(0,(720 if period<=4 else 300)-clock_seconds(clock)); elapsed=max(0.,elapsed)
    return {**pre,'live_remaining':rem,'live_period':period,'live_elapsed':elapsed,'live_home_score':hs,
        'live_away_score':away_score,'live_margin':hs-away_score,'live_total':hs+away_score,
        'live_rate':(hs+away_score)*60/max(60,elapsed),'live_margin_rate':(hs-away_score)*60/max(60,elapsed)}


def play_context(f, plays, game):
    # Excluir eventos adelantados por asincronía de los endpoints.
    elapsed=f['live_elapsed']; hs=f['live_home_score']; aw=f['live_away_score']; events=[]
    for p in plays:
        try:
            q=int(p['period']['number']); clock=p['clock']['displayValue']; h=int(p['homeScore']); a=int(p['awayScore'])
            e=(q-1)*720 if q<=4 else 2880+(q-5)*300
            e+=max(0,(720 if q<=4 else 300)-clock_seconds(clock))
        except (KeyError,ValueError,TypeError): continue
        if e<=elapsed and h<=hs and a<=aw: events.append((e,h,a,p))
    events.sort(key=lambda x:x[0]); out={**f,'pbp_available':float(bool(events))}
    for window in (120,300):
        old=[x for x in events if x[0]<=elapsed-window]
        h0,a0=(old[-1][1:3] if old else (0,0))
        out[f'last{window}_margin']=(hs-h0)-(aw-a0) if events else 0.
        out[f'last{window}_total']=hs+aw-h0-a0 if events else 0.
    for side in ('home','away'):
        team=[x for x in events if str(x[3].get('team',{}).get('id'))==game[side]]
        for kind in ('foul','turnover'):
            out[f'{side}_live_{kind}']=sum(kind in str(x[3].get('type',{}).get('text','')).lower() for x in team)
    return out


def historical_live(game,summary,pre):
    # Un estado por intervalo de dos minutos; usar solamente eventos previos.
    buckets={}; plays=summary.get('plays',[])
    for i,p in enumerate(plays):
        try:
            period=int(p['period']['number']); clock=p['clock']['displayValue']; h=int(p['homeScore']); a=int(p['awayScore'])
            f=live_features(pre,period,clock,h,a)
        except (KeyError,ValueError,TypeError): continue
        if period<1 or f['live_remaining']<=0 or min(h,a)<0: continue
        bucket=(period,int(f['live_elapsed']//120)); buckets[bucket]=(f,i)
    return [play_context(f,plays[:i+1],game) for f,i in buckets.values()]

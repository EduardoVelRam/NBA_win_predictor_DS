"""Dashboard en inglés. El worker mantiene actualizadas las tablas."""
from datetime import timedelta
import pandas as pd
import plotly.express as px
import streamlit as st
from nba_predictor.config import APP_TZ, ET, POLL_SECONDS, utcnow, dt
from nba_predictor.db import Store
from nba_predictor.service import span
from nba_predictor.features import History, player_rows, team_box, InjuryIndex
from nba_predictor.model import load_model, probability_metrics

st.set_page_config(page_title='NBA Win Predictor',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>[data-testid="stMetricValue"] {font-size:1.65rem;} [data-testid="stSidebar"] {min-width:245px;} .block-container {padding-top:2rem;}</style>''',unsafe_allow_html=True)
store=Store()
st.sidebar.title('NBA Analytics Lab')
st.sidebar.caption('Forecasting & basketball intelligence')
page=st.sidebar.radio('Navigation',['Game center','Team analytics','Player analytics','Injury report','Model evaluation'])
st.sidebar.caption(f'UI refresh: {POLL_SECONDS}s · {APP_TZ.key}')
st.sidebar.info('Start the data worker in a separate terminal to enable automatic updates.')

@st.cache_resource(ttl=120,show_spinner=False)
def histories():
    history=History(); records=store.history(with_plays=False); teams={}
    for r in records:
        g=r['game']
        try: history.add(g,r['summary'])
        except (ValueError,KeyError,TypeError): continue
        teams[g['home']]=g['home_name']; teams[g['away']]=g['away_name']
    return history,teams


def table(df):
    st.dataframe(df,hide_index=True,use_container_width=True)


def status_label(g):
    return f"Q{g['period']} · {g['clock']}" if g['state']=='in' else g['status']


def fmt(g): return f"{g['away_name']} @ {g['home_name']}"


def live_detail(g,summary):
    if not summary: st.info('Box score pending.'); return
    players=player_rows(summary)
    if players:
        tabs=st.tabs([g['away_name'],g['home_name']])
        for tab,side in zip(tabs,['away','home']):
            with tab:
                rows=[p for p in players if p['team']==g[side]]
                if rows:
                    df=pd.DataFrame(rows)[['name','min','pts','reb','ast','stl','blk','tov','fg','fga','three','threea','ft','fta','pm']]
                    df.columns=['Player','MIN','PTS','REB','AST','STL','BLK','TOV','FGM','FGA','3PM','3PA','FTM','FTA','+/-']; table(df)
        h=team_box(summary,g['home'],players); a=team_box(summary,g['away'],players)
        labels={'fga':'FGA','fg':'FGM','three':'3PM','threea':'3PA','fta':'FTA','ft':'FTM','reb':'REB','oreb':'OREB','ast':'AST','stl':'STL','blk':'BLK','tov':'TOV','pf':'PF'}
        comp=pd.DataFrame([{'Metric':label,g['away_abbr']:a[k],g['home_abbr']:h[k]} for k,label in labels.items()]); table(comp)
    plays=summary.get('plays',[])
    if plays:
        rows=[{'Period':p.get('period',{}).get('number'),'Clock':p.get('clock',{}).get('displayValue'),'Event':p.get('text'),'Away':p.get('awayScore'),'Home':p.get('homeScore')} for p in plays[-25:][::-1]]; st.subheader('Latest play-by-play'); table(pd.DataFrame(rows))


def card(item):
    g=item['game']; preds=store.predictions(g['id']); expected_mode='live' if g['state']=='in' else 'pregame'
    candidates=[p for p in preds if p['mode']==expected_mode]; latest=candidates[-1] if candidates else None
    with st.container(border=True):
        st.subheader(fmt(g)); st.caption(f"{dt(g['tip']).astimezone(APP_TZ):%a %b %d · %H:%M %Z} | {g['venue']} | {status_label(g)}")
        st.caption(f"Scoreboard received: {item['updated_at'].astimezone(APP_TZ):%H:%M:%S %Z}")
        if g['state'] in ('in','post'):
            a,b=st.columns(2); a.metric(g['away_abbr'],g['as_']); b.metric(g['home_abbr'],g['hs'])
        if latest:
            p=latest['payload']; a,b,c=st.columns([1,1,1.2]); a.metric('Away win',f"{p['away_probability']:.1%}"); b.metric('Home win',f"{p['home_probability']:.1%}"); c.metric('Projected final',f"{round(p['expected_away'])} – {round(p['expected_home'])}")
            st.progress(float(p['home_probability']),text=f"{g['home_abbr']} home win probability")
            age=(utcnow()-latest['captured_at']).total_seconds(); st.caption(f"Forecast: {latest['captured_at'].astimezone(APP_TZ):%H:%M:%S %Z} · Training through {p['model_data_through']} · Season samples: {p['away_games']} / {p['home_games']}")
            if g['state']!='post' and age>(max(120,3*POLL_SECONDS) if g['state']=='in' else 900): st.warning('Forecast is stale. Check the worker and API connection.')
            if g['state']=='in' and (p['current_home']!=g['hs'] or p['current_away']!=g['as_'] or p['clock']!=g['clock']): st.warning('Forecast and scoreboard are not synchronized yet.')
            if not p['injury_known']: st.warning('No timely injury snapshot; no injury adjustment applied.')
            else: st.caption(f"Injury scenario adjustment (home margin): {p['injury_margin_delta']:+.2f} points · {p.get('injury_timestamp') or 'Unknown'}")
            with st.expander('Forecast details & injuries'):
                st.write(f"Unadjusted home win probability: {p['base_home_probability']:.1%}")
                if p['injuries']: table(pd.DataFrame(p['injuries']).rename(columns={'team':'Team ID','player':'Player ID','name':'Player','status':'Status','detail':'Details','report_date':'Report date','matched':'Matched to history','expected_loss':'Scenario points lost','minutes':'Recent expected minutes'}))
                else: st.caption('No matched injury entries in this snapshot.')
                if preds:
                    df=pd.DataFrame([{'Time':x['captured_at'].astimezone(APP_TZ),'Home win probability':100*x['payload']['home_probability'],'Mode':x['mode']} for x in preds]); fig=px.line(df,x='Time',y='Home win probability',color='Mode',markers=True,range_y=[0,100]); fig.update_yaxes(ticksuffix='%'); st.plotly_chart(fig,use_container_width=True,key=f"timeline_{g['id']}")
        else: st.info('Forecast unavailable. Train the models and start the worker.')
        if g['state'] in ('in','post'):
            with st.expander('Box score & play-by-play'): live_detail(g,item['summary'])


@st.fragment(run_every=f'{POLL_SECONDS}s')
def game_center():
    st.title('Game center'); st.caption('Regular season · Pregame probabilities and in-game score forecasts')
    now=utcnow(); today=now.astimezone(ET).date(); rows=store.recent_games(*span(today-timedelta(days=1),today+timedelta(days=7)))
    live=[x for x in rows if x['game']['state']=='in']; future=[x for x in rows if x['game']['state']=='pre' and dt(x['game']['tip'])>now]; final=[x for x in rows if x['game']['state']=='post']
    st.subheader('Live now')
    if not live: st.caption('No live games in the latest stored scoreboard.')
    for item in live: card(item)
    st.subheader('Upcoming games')
    if future:
        options=sorted(set(x['game']['day'] for x in future)); selected=st.selectbox('NBA schedule date (ET)',options,key='schedule_day');
        for item in future:
            if item['game']['day']==selected: card(item)
    else: st.info('No upcoming games in the stored schedule window. The worker checks the next seven days.')
    with st.expander('Recent completed games'):
        for item in reversed(final): card(item)
    if not rows: st.warning('Database contains no recent games. Run the data worker.')


def teams_page():
    st.title('Team analytics'); h,teams=histories()
    if not teams: st.info('No historical data. Run backfill.'); return
    season=h.season; rows=[]
    for t,name in teams.items():
        games=[x for x in h.teams[t] if x['season']==season];
        if not games: continue
        d=pd.DataFrame([x['metrics'] for x in games]); rows.append({'Team':name,'GP':len(d),'W':int(d.win.sum()),'L':int(len(d)-d.win.sum()),'Win %':100*d.win.mean(),'ORtg':d.ortg.mean(),'DRtg':d.drtg.mean(),'Net Rating':d.net.mean(),'Pace':d.pace.mean(),'TS %':100*d.ts.mean(),'eFG %':100*d.efg.mean(),'Elo':h.elo[t]})
    df=pd.DataFrame(rows).sort_values('Win %',ascending=False).round(2); st.caption(f'Season ending {season} · Ratings based on estimated possessions · Coverage depends on backfill'); table(df)
    fig=px.scatter(df,x='ORtg',y='DRtg',size='GP',color='Net Rating',hover_name='Team',color_continuous_scale='RdBu'); st.plotly_chart(fig,use_container_width=True)
    t=st.selectbox('Team',list(teams),format_func=teams.get); games=[x for x in h.teams[t] if x['season']==season]
    if games:
        d=pd.DataFrame([{'Date':x['tip'].date(),**x['metrics']} for x in games]); metric=st.selectbox('Trend metric',['net','ortg','drtg','pace','ts','efg','tov_rate','oreb_rate','three_rate','margin']); d['Rolling 5']=d[metric].rolling(5,min_periods=1).mean(); st.plotly_chart(px.line(d,x='Date',y=[metric,'Rolling 5'],markers=True),use_container_width=True); table(d.round(3))


def players_page():
    st.title('Player analytics'); h,teams=histories()
    if not teams: st.info('No historical data. Run backfill.'); return
    st.caption('Recent 10 team games · Per appearance and expected rotation minutes · Approximate usage and true shooting')
    t=st.selectbox('Team',list(teams),format_func=teams.get); rows=h.profile(t,h.season)
    if not rows: st.info('No player data.'); return
    d=pd.DataFrame(rows).drop(columns=['player']); d['TS %']=100*d.pop('ts'); d['USG %']=100*d.pop('usage'); d.columns=[{'name':'Player','games':'GP','appearance':'Appearance rate','min':'MPG','expected_min':'Expected MIN','pts':'PPG','reb':'RPG','ast':'APG','stl':'SPG','blk':'BPG','tov':'TOV','gmsc':'Game Score','pm':'+/-'}.get(x,x) for x in d.columns]; table(d.round(2)); st.plotly_chart(px.scatter(d,x='USG %',y='TS %',size='Expected MIN',hover_name='Player',color='Game Score'),use_container_width=True)
    p=st.selectbox('Player',rows,format_func=lambda x:x['name']); records=[]
    for x in h.teams[t]:
        for line in x['players']:
            if line['player']==p['player'] and x['season']==h.season: records.append({'Date':x['tip'].date(),**line})
    if records:
        d=pd.DataFrame(records); m=st.selectbox('Game log metric',['pts','reb','ast','min','gmsc','ts','usage','pm']); st.plotly_chart(px.line(d,x='Date',y=m,markers=True),use_container_width=True); table(d.drop(columns=['player','team','name']).round(3))


@st.fragment(run_every=f'{POLL_SECONDS}s')
def injuries_page():
    st.title('Injury report'); snapshots=store.injury_history(); rows,stamp=InjuryIndex(snapshots).at(utcnow());
    if stamp: st.caption(f'Latest snapshot: {stamp.astimezone(APP_TZ):%Y-%m-%d %H:%M %Z} · ESPN public feed')
    if rows is None: st.warning('No fresh injury data. Missing reports are not treated as confirmed healthy.'); return
    if not rows: st.info('The latest feed returned no injury entries.'); return
    df=pd.DataFrame(rows); _,teams=histories(); df['team']=df.team.map(lambda x:teams.get(x,x)); team=st.selectbox('Team',['All']+sorted(df.team.unique().tolist())); table(df if team=='All' else df[df.team==team])


def evaluation_page():
    st.title('Model evaluation'); model=load_model()
    if not model: st.info('Train the models to view evaluation.'); return
    r=model['report']; st.caption(f"Historical coverage: {r['first_day']} to {r['last_day']} · Test begins {r['test_start']} · Injury scenario not historically calibrated")
    st.metric('Historical games',r['games']); st.metric('Live training states',r['live_rows'])
    for mode in ('pregame','live'):
        st.subheader(mode.title()); m=r.get(mode)
        if not m: st.warning(r.get('live_error') or 'Model unavailable'); continue
        st.caption(f"{m['classifier']} · Test games: {m['test_games']} · Test rows: {m['test_rows']}")
        table(pd.DataFrame([{'Model':'Selected',**m['classification']},{'Model':'Baseline',**m['baseline']}]).round(4)); table(pd.DataFrame([m['score_mae']]).rename(columns={'home':'Home MAE','away':'Away MAE'}).round(2))
        if m['calibration']:
            fig=px.scatter(pd.DataFrame(m['calibration']),x='forecast',y='observed',size='n',range_x=[0,1],range_y=[0,1],labels={'forecast':'Predicted probability','observed':'Observed win frequency'}); fig.add_shape(type='line',x0=0,y0=0,x1=1,y1=1,line=dict(dash='dash')); st.plotly_chart(fig,use_container_width=True,key=f'cal_{mode}')
    st.subheader('Prospective monitoring'); rows=store.settled_predictions()
    if rows:
        y=[int(x['game']['hs']>x['game']['as_']) for x in rows]; p=[x['payload']['home_probability'] for x in rows]; st.caption(f'{len(rows)} settled pregame forecasts · Last forecast before tipoff per game'); table(pd.DataFrame([probability_metrics(y,p)]).round(4))
    else: st.caption('No settled prospective predictions yet.')
    with st.expander('Full training report'): st.json(r)

try:
    if page=='Game center': game_center()
    elif page=='Team analytics': teams_page()
    elif page=='Player analytics': players_page()
    elif page=='Injury report': injuries_page()
    else: evaluation_page()
except Exception as e:
    st.error(f'Unable to load this view: {e}'); st.caption('Check PostgreSQL, initialize the schema, and review the worker logs.')

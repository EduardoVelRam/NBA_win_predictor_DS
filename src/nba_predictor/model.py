"""Entrenamiento temporal, evaluación y predicción probabilística."""
import math
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score, mean_absolute_error
from .features import History, historical_live, live_features, remaining, play_context
from .config import dt, utcnow, MODEL_PATH


def build_examples(records):
    history=History(); pre=[]; live=[]; skipped=[]; valid=[]; cursor=0
    from .features import game_metrics
    for item in sorted(records,key=lambda r:(r['game']['tip'],r['game']['id'])):
        g,s=item['game'],item['summary']
        try: game_metrics(g,s)
        except (ValueError, KeyError, TypeError) as e:
            skipped.append({'id':g['id'],'reason':str(e)}); continue
        cutoff=dt(g['tip'])-timedelta(hours=4)
        while cursor<len(valid) and dt(valid[cursor]['game']['tip'])<cutoff:
            r=valid[cursor]; cursor+=1; history.add(r['game'],r['summary'])
        f,_=history.features(g); valid.append(item)
        y={'game_id':g['id'],'day':g['day'],'win':int(g['hs']>g['as_']),'margin':g['hs']-g['as_'],'total':g['hs']+g['as_']}
        pre.append({**f,**y})
        for row in historical_live(g,s,f):
            if row['live_home_score']>g['hs'] or row['live_away_score']>g['as_']: continue
            live.append({**row,**y,'margin_remaining':y['margin']-row['live_margin'],'total_remaining':y['total']-row['live_total']})
    return pd.DataFrame(pre),pd.DataFrame(live),skipped


def split_days(pre):
    dates=sorted(pre.day.unique()); n=len(dates)
    if len(pre)<80 or n<15: raise ValueError('Need at least 80 valid games across 15 dates; backfill more history.')
    return dates[int(n*.65)],dates[int(n*.82)]


def partitions(df,bounds):
    a,b=bounds
    return [df[df.day<a],df[(df.day>=a)&(df.day<b)],df[df.day>=b]]


def weight(df):
    w=1/df.groupby('game_id').game_id.transform('size').to_numpy(); return w/w.mean()


def probability_metrics(y,p,w=None):
    p=np.clip(p,1e-6,1-1e-6)
    return {'accuracy':float(accuracy_score(y,p>=.5,sample_weight=w)), 'log_loss':float(log_loss(y,p,labels=[0,1],sample_weight=w)),
        'brier':float(brier_score_loss(y,p,sample_weight=w)), 'roc_auc':float(roc_auc_score(y,p,sample_weight=w)) if len(set(y))>1 else None}


def calibration_rows(y,p,w):
    result=[]; y=np.asarray(y)
    for i in range(10):
        sel=(p>=i/10)&(p<((i+1)/10 if i<9 else 1.01))
        if sel.any(): result.append({'forecast':float(np.average(p[sel],weights=w[sel])),'observed':float(np.average(y[sel],weights=w[sel])),'n':int(sel.sum())})
    return result


def classifiers():
    return {'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=1000,random_state=42)),
            'Histogram gradient boosting':HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=15,l2_regularization=3,random_state=42)}


def regressors():
    return {'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=30)),
            'Histogram gradient boosting':HistGradientBoostingRegressor(max_iter=110,max_leaf_nodes=15,l2_regularization=3,random_state=42)}


def fit_estimator(m,X,y,w):
    if hasattr(m,'steps'): m.fit(X,y,**{m.steps[-1][0]+'__sample_weight':w})
    else: m.fit(X,y,sample_weight=w)
    return m


def train_mode(df,bounds,is_live=False):
    train,val,test=partitions(df,bounds)
    if min(len(train),len(val),len(test))<10 or min(train.win.nunique(),val.win.nunique(),test.win.nunique())<2:
        raise ValueError('Insufficient examples or classes in temporal split')
    targets=['margin_remaining','total_remaining'] if is_live else ['margin','total']
    cols=[c for c in df if c not in {'game_id','day','win','margin','total','margin_remaining','total_remaining'}]
    wtr,wv,wt=[weight(d) for d in (train,val,test)]
    xv=val[cols]; xt=test[cols]; xtr=train[cols]; report={'train_games':int(train.game_id.nunique()),'validation_games':int(val.game_id.nunique()),'test_games':int(test.game_id.nunique()),'test_rows':len(test),'candidates':{}}
    # Selección de arquitectura exclusivamente con validación. Calibración sigmoidal en validación.
    best=None
    for name,m in classifiers().items():
        fit_estimator(m,xtr,train.win,wtr); raw=np.clip(m.predict_proba(xv)[:,1],1e-6,1-1e-6); score=probability_metrics(val.win,raw,wv)['log_loss']; report['candidates'][name]=score
        if best is None or score<best[0]: best=(score,name,m)
    _,name,clf=best
    def logits(p): return np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1)).reshape(-1,1)
    cal=LogisticRegression(C=1.,max_iter=1000).fit(logits(clf.predict_proba(xv)[:,1]),val.win,sample_weight=wv)
    p=cal.predict_proba(logits(clf.predict_proba(xt)[:,1]))[:,1]
    report.update(classifier=name,classification=probability_metrics(test.win,p,wt),calibration=calibration_rows(test.win,p,wt))
    if is_live:
        # Referencia simple de margen actual, regularizada por tiempo restante.
        scale=np.maximum(2.,12*np.sqrt(np.maximum(test.live_remaining.to_numpy(),1)/2880)); baseline=1/(1+np.exp(-np.clip((test.live_margin.to_numpy()+(.045*test.d_elo.to_numpy()+2*test.home_adv.to_numpy())*test.live_remaining.to_numpy()/2880)/scale,-30,30)))
    else: baseline=1/(1+10**(-(test.d_elo.to_numpy()+65*test.home_adv.to_numpy())/400))
    report['baseline']=probability_metrics(test.win,baseline,wt)
    fitted={}; pred={}; residual={}; report['regression']={}
    for target in targets:
        options=[]
        for rn,rm in regressors().items():
            fit_estimator(rm,xtr,train[target],wtr); options.append((mean_absolute_error(val[target],rm.predict(xv),sample_weight=wv),rn,rm))
        _,rn,rm=min(options,key=lambda x:x[0]); fitted[target]=rm; pred[target]=rm.predict(xt)
        residual[target]=float(max(1.,np.sqrt(np.average((val[target]-rm.predict(xv))**2,weights=wv))))
        report['regression'][target]={'model':rn,'test_mae':float(mean_absolute_error(test[target],pred[target],sample_weight=wt))}
    m,t=pred[targets[0]],pred[targets[1]]
    ph=(t+m)/2; pa=(t-m)/2
    if is_live: ph=np.maximum(0,ph)+test.live_home_score.to_numpy(); pa=np.maximum(0,pa)+test.live_away_score.to_numpy()
    report['score_mae']= {'home':float(mean_absolute_error((test.total+test.margin)/2,ph,sample_weight=wt)), 'away':float(mean_absolute_error((test.total-test.margin)/2,pa,sample_weight=wt))}
    return {'columns':cols,'classifier':clf,'calibrator':cal,'regressors':fitted,'residual':residual,'report':report}


def train(records,path=MODEL_PATH):
    pre,live,skipped=build_examples(records); bounds=split_days(pre)
    premodel=train_mode(pre,bounds); livemodel=None; live_error=None
    try: livemodel=train_mode(live,bounds,True)
    except (ValueError,AttributeError,KeyError) as e: live_error=str(e)
    model={'version':utcnow().isoformat(),'data_through':max(pre.day),'bounds':bounds,'pregame':premodel,'live':livemodel,
           'report':{'games':len(pre),'live_rows':len(live),'skipped':skipped,'first_day':min(pre.day),'last_day':max(pre.day),
           'validation_start':bounds[0],'test_start':bounds[1],'pregame':premodel['report'],'live':livemodel['report'] if livemodel else None,'live_error':live_error,
           'injury_model':'Scenario adjustment; not fitted on historical injury reports.'}}
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_suffix('.tmp'); joblib.dump(model,temp); temp.replace(path)
    return model


def load_model(path=MODEL_PATH):
    return joblib.load(path) if Path(path).exists() else None


def sigmoid(z): return 1/(1+math.exp(-max(-30,min(30,z))))


def forecast(model,features,meta,game,summary=None):
    live=game['state']=='in'; mode='live' if live else 'pregame'; sub=model.get(mode) if model else None
    if not sub: return None
    if live and (game['period']<1 or remaining(game['period'],game['clock'])<=0): return None
    f=play_context(live_features(features,game['period'],game['clock'],game['hs'],game['as_']), (summary or {}).get('plays',[]),game) if live else features
    X=pd.DataFrame([f],columns=sub['columns']); raw=float(sub['classifier'].predict_proba(X)[0,1]); raw=float(np.clip(raw,1e-6,1-1e-6)); logit=math.log(raw/(1-raw))
    p0=float(sub['calibrator'].predict_proba([[logit]])[0,1]); p0=float(np.clip(p0,1e-6,1-1e-6))
    mt,tt=('margin_remaining','total_remaining') if live else ('margin','total'); margin=float(sub['regressors'][mt].predict(X)[0]); total=float(sub['regressors'][tt].predict(X)[0])
    scale=max(3.,sub['residual'][mt]); rem=min(1.,f['live_remaining']/2880) if live else 1.
    delta=meta['injury_margin_delta']*rem; p=sigmoid(math.log(p0/(1-p0))+delta/scale*1.6); margin+=delta
    hs=max(0.,(total+margin)/2); aw=max(0.,(total-margin)/2)
    if live: hs+=game['hs']; aw+=game['as_']
    return {'home_probability':p,'away_probability':1-p,'base_home_probability':p0,'expected_home':round(hs,1),'expected_away':round(aw,1),
        'injury_margin_delta':round(delta,3),'injury_known':meta['injury_known'],'injury_timestamp':meta.get('injury_timestamp'),
        'injuries':meta['injuries'],'home_games':meta['home_games'],'away_games':meta['away_games'],'period':game['period'],'clock':game['clock'],
        'current_home':game['hs'],'current_away':game['as_'],'mode':mode,'model_version':model['version'],'model_data_through':model['data_through']}

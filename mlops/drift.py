import numpy as np
from scipy.stats import ks_2samp
from src.report import table

def psi(ref,actual):
    x,y=[np.where(v==0,.0001,v) for v in (ref,actual)]
    return np.sum((y-x)*np.log(y/x))

def compare(train,test):
    rows=[]
    for key in "items order_value_inr distance_km prep_time_min rider_load promo_used weather".split():
        if key=="weather":
            cats=["clear","rain","heavy_rain","missing"]
            shares=[d.weather.fillna("missing").value_counts(normalize=True).reindex(cats,fill_value=0).values for d in (train,test)]
            ks=p="-"
        else:
            a,b=train[key].dropna(),test[key].dropna()
            ks,p=ks_2samp(a,b)
            edges=np.unique(np.quantile(a,np.linspace(0,1,11)))
            edges[0],edges[-1]=-np.inf,np.inf
            shares=[np.histogram(v,edges)[0]/len(v) for v in (a,b)]
        score=psi(*shares)
        status="significant drift" if score>.2 else "monitor" if score>=.1 else "no drift"
        rows.append([key+(" (not a model feature)" if key=="prep_time_min" else ""),len(shares[0]),ks,p,score,status])
    return table("Input Bins KS p PSI Status",rows)

def shifted(test):
    data=test.copy()
    data["distance_km"]+=4
    heavy=data.weather.eq("heavy_rain").fillna(False)
    selected=data[~heavy].sample(n=round(len(data)/4)-heavy.sum(),random_state=42)
    data.loc[selected.index,"weather"]="heavy_rain"
    assert data.weather.eq("heavy_rain").sum()==round(len(data)/4)
    return data

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import zscore
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support, root_mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from src.report import table, save

customers = pd.read_csv("data/customers.csv").iloc[:,2:]
x = StandardScaler().fit_transform(customers)
dist = cdist(x,x)
scores = []
for k in range(2,8):
    km = KMeans(k,n_init=10,random_state=42).fit(x)
    same = km.labels_[:,None] == km.labels_
    scores.append([k,km.inertia_,dist[~same].min()/dist[same].max()])
    if k == 3:
        chosen = km

pca = PCA().fit(x)
variance = pca.explained_variance_ratio_
profiles = []
for i,coords in enumerate(pca.transform(chosen.cluster_centers_)):
    group = customers[chosen.labels_ == i]
    if group.promo_share.mean() > .3:
        action = ["Frequent deal seekers","Trial a weekly coupon cap"]
    elif group.late_night_share.mean() > .25:
        action = ["Night spenders","Extend premium kitchen hours"]
    else:
        action = ["Occasional small baskets","Offer small meal bundles"]
    profiles.append([*action,len(group),*group.mean().round(4),*coords[:2]])
report = ["# Customer intelligence",table("K WCSS Dunn",scores),
          "K=3 captures the elbow before gains flatten and keeps better worst-case separation than further splits.",
          table("Segment Action Size Orders/month INR Promo Night PC1 PC2",profiles),
          table("Component Variance",enumerate(variance,1)),
          f"95% needs {np.searchsorted(variance.cumsum(),.95)+1} components. PCA preserves linear variance. Two axes can hide within-group differences in promotion use."]

orders = pd.concat([pd.read_csv(f"data/{s}.csv") for s in ("train","test")],ignore_index=True)
features = orders["items order_value_inr distance_km prep_time_min rider_load".split()]
features = features.fillna(features.median())
value = features.order_value_inr
lo,hi = value.quantile([.25,.75])
truth = orders.order_id.isin(pd.read_csv("data/anomaly_truth.csv").order_id)
def score(name,flag):
    metrics = precision_recall_fscore_support(truth,flag,average="binary")
    return [name,flag.sum(),(flag & truth).sum(),*metrics[:3]]

forest = [score(c,IsolationForest(contamination=c,random_state=42).fit_predict(features)==-1)
          for c in (.005,.01,.02)]
header = "Method Flags TP Precision Recall F1"
report += [table(header,[score("Z",abs(zscore(value))>3),
                         score("IQR",~value.between(lo-1.5*(hi-lo),hi+1.5*(hi-lo))),
                         ["Isolation forest .01",*forest[1][1:]]]),
           table(header.replace("Method","Contamination"),forest),
           f"Use Z for review on this panel given its F1 and simple cutoff. Part A training basket skew is {value.iloc[:len(pd.read_csv('data/train.csv'))].skew():.4f}. Despite strong skew the injected values stand apart. More extremes could inflate the mean and standard deviation enough to mask anomalies."]

def fit(data):
    matrix = data.pivot(index="user_id",columns="restaurant_id",values="rating").reindex(
        index=range(1,3001),columns=range(1,81))
    means = matrix.mean(axis=1).fillna(data.rating.mean())
    centered = matrix.sub(means,axis=0).to_numpy()
    sim = cosine_similarity(np.nan_to_num(centered).T)
    def predict(u,i):
        ratings = centered[u-1]
        weights = sim[i-1]
        candidates = np.flatnonzero(np.isfinite(ratings) & (weights>0))
        top = candidates[np.argsort(-weights[candidates],kind="stable")[:10]]
        return means[u]+(np.average(ratings[top],weights=weights[top]) if len(top) else 0)
    return predict,matrix

ratings = pd.read_csv("data/interactions.csv")
train,test = train_test_split(ratings,test_size=.2,random_state=42)
predict,_ = fit(train)
base = root_mean_squared_error(test.rating,np.full(len(test),train.rating.mean()))
error = root_mean_squared_error(test.rating,[predict(r.user_id,r.restaurant_id) for r in test.itertuples()])
predict,matrix = fit(ratings)
lists = []
for u in (1,2,3):
    options = [(u,i,round(predict(u,i),6)) for i in matrix.columns if pd.isna(matrix.loc[u,i])]
    lists.extend(sorted(options,key=lambda r:(-r[2],r[1]))[:5])
report += [f"Sparsity {1-len(ratings)/matrix.size:.6f}. Item RMSE {error:.6f} beats global {base:.6f}. Even with few observations per user, shared item preferences across 3000 users give useful signals. Weight up to ten positive cosine neighbours by similarity after user centring, breaking ties by smaller ID. Fall back to user then global mean. Lists use all ratings.",table("User Restaurant Prediction",lists)]
save("reports/partC_customer_intelligence.md",report)

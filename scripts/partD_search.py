from app.search import Search, Path, json, np
from src.report import table,save

engine=Search()
gold=json.loads(Path("data/golden_set.json").read_text())
oos=json.loads(Path("data/oos_questions.json").read_text())
rows=[]
similarity=[]
for g in gold:
    s,ranks=engine.rank(g["question"])
    similarity.append(s)
    key=g["expected_doc_id"]
    rows.append([g["question"],*[r.index(key)+1 if key in r else "miss" for r in ranks]])
names="Dense BM25 RRF Cross"
metrics=[]
for name,col in zip(names.split(),list(zip(*rows))[1:]):
    ranks=np.array([np.inf if r=="miss" else r for r in col])
    metrics.append([name,np.mean(ranks<=3),np.mean(1/ranks)])
best=max(range(4),key=lambda i:metrics[i][1:])
other=np.array([engine.rank(q)[0] for q in oos])
sweep=[]
for t in [.25,.30,.35,.40,.45,.50]:
    a=sum(np.array(similarity)>=t)
    b=sum(other<t)
    sweep.append([t,a/16,b/8,(a+b)/24])
threshold=max(sweep,key=lambda r:r[-1])[0]
Path("app/settings.json").write_text(json.dumps(dict(best=best,threshold=threshold)))
save("reports/retrieval.md",["## Retrieval",engine.check(),table("Question "+names,rows),
     table("Method Hit@3 MRR",metrics),table("Threshold Answered Refused Combined",sweep),
     f"Use {metrics[best][0]} by Hit@3 then MRR and cutoff {threshold}. A stricter cutoff loses valid questions. A loose one risks irrelevant advice."])

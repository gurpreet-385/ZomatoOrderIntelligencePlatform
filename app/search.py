import json, os, re
from pathlib import Path
os.environ.setdefault("HF_HOME",str(Path(".cache").resolve()))
os.environ["ANONYMIZED_TELEMETRY"]="False"
import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import torch
torch.set_num_threads(4)

def tokens(text):
    return re.findall("[a-z0-9]+",text.lower())

def chunks(s):
    if len(s)<=300:
        return [s]
    cut = max(s.rfind(" ",1,301),0) or 300
    return [s[:cut]]+chunks(s[cut:])

class Search:
    def __init__(self,build=False):
        self.docs={d["doc_id"]:d["text"] for d in json.loads(Path("data/help_center.json").read_text())}
        self.ids=list(self.docs)
        self.text=[f"{k}: {v}" for k,v in self.docs.items()]
        try:
            self.encoder=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",local_files_only=True)
        except Exception:
            self.encoder=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",local_files_only=False)
        try:
            self.cross=CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2",revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",local_files_only=True)
        except Exception:
            self.cross=CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2",revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",local_files_only=False)
        self.bm=BM25Okapi(list(map(tokens,self.text)))
        client=chromadb.PersistentClient(path="chroma_store")
        self.db=client.get_or_create_collection("policy",configuration={"hnsw":{"space":"cosine"}},embedding_function=None)
        if build or self.db.count()<18:
            self.db.upsert(ids=self.ids,documents=self.text,embeddings=self.embed(self.text),
                           metadatas=[{"category":k.split("-")[1]} for k in self.ids])
        assert self.db.count()==18

    def embed(self,text):
        v=self.encoder.encode(text,normalize_embeddings=True,show_progress_bar=False)
        assert v.shape==(len(text),384) and np.max(abs(np.linalg.norm(v,axis=1)-1))<1e-6
        return v

    def check(self):
        groups=[list(self.docs.values()),self.text]
        assert all(chunks(s)==[s] for g in groups for s in g)
        result=self.db.query(query_embeddings=self.embed(["refund"]),where={"category":"RF"},n_results=3)
        assert all("-RF-" in k for k in result["ids"][0])
        return f"Cosine count {self.db.count()}, refund RF filter {result['ids'][0]}. Text and indexed maxima {[max(map(len,g)) for g in groups]} characters. All fit one 300-character chunk, preserving conditions with entitlements."

    def rank(self,q):
        r=self.db.query(query_embeddings=self.embed([q]),n_results=10)
        dense=r["ids"][0]
        scores=self.bm.get_scores(tokens(q))
        sparse=[self.ids[i] for i in np.argsort(-scores) if scores[i]>0][:10]
        fusion={}
        for ranking in [dense,sparse]:
            for i,k in enumerate(ranking,1):
                fusion[k]=fusion.get(k,0)+1/(60+i)
        hybrid=sorted(fusion,key=fusion.get,reverse=True)[:10]
        weights=self.cross.predict([(q,self.text[self.ids.index(k)]) for k in hybrid],show_progress_bar=False)
        return 1-r["distances"][0][0],[dense,sparse,hybrid,[hybrid[i] for i in np.argsort(-weights)]]

import glob, re, pandas as pd, numpy as np, time
from gensim.models import Word2Vec
from gensim.models.phrases import Phrases, ENGLISH_CONNECTOR_WORDS
R='data/processed/text/'
d=pd.concat(pd.read_parquet(f,columns=['cik','fy','hc_text']) for f in sorted(glob.glob(R+'*.parquet')))
d=d[d.hc_text.notna() & (d.hc_text.str.len()>0)]
tok=re.compile(r"[a-z][a-z\-']+")
sents=[];docid=[]
for i,t in enumerate(d.hc_text.str.lower()):
    for s in re.split(r'(?<=[.;:!?])\s+|\n+',t):
        w=[x.replace("'","").replace('-','_') for x in tok.findall(s)]
        if len(w)>2: sents.append(w); docid.append(i)
t0=time.time()
b=Phrases(sents,min_count=10,threshold=10,connector_words=ENGLISH_CONNECTOR_WORDS)
s2=[b[s] for s in sents]
tr=Phrases(s2,min_count=10,threshold=10,connector_words=ENGLISH_CONNECTOR_WORDS)
s3=[tr[s] for s in s2]
m=Word2Vec(s3,vector_size=300,window=5,min_count=5,epochs=20,workers=8,seed=1)
m.save('/home/claude/explore/w2v_hc.model')
# doc-level vocab for firm coverage
docs={}
for s,i in zip(s3,docid): docs.setdefault(i,set()).update(s)
import pickle; pickle.dump((d[['cik','fy']].reset_index(drop=True),docs),open('/home/claude/explore/docs.pkl','wb'))
print('sents',len(sents),'tokens',sum(map(len,s3)),'vocab',len(m.wv),'sec',round(time.time()-t0))

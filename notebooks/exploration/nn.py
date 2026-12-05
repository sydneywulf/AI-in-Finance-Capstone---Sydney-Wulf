import pickle,sys
from gensim.models import Word2Vec
m=Word2Vec.load('w2v_hc.model'); meta,docs=pickle.load(open('docs.pkl','rb'))
cik=meta.cik.values; nf=meta.cik.nunique()
def firms(w): return len({cik[i] for i,s in docs.items() if w in s})
for w in sys.argv[1].split(','):
    if w not in m.wv: 
        near=[k for k in m.wv.index_to_key if w.split('_')[0] in k and k.count('_')>=w.count('_')][:6]
        print(f'{w}: NOT IN VOCAB  (variants: {", ".join(near)})'); continue
    nb=', '.join(f'{k}' for k,s in m.wv.most_similar(w,topn=10))
    print(f'{w} [firms {firms(w)/nf:.0%}]: {nb}')

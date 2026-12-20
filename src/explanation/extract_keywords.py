"""Descriptive TF-IDF. Never calls the classifier or changes SC1."""
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

STOP = set((Path(__file__).resolve().parents[2]/'configs/event_stopwords.txt').read_text(encoding='utf8').split())
NEG = {'không','chưa','chẳng','chả','đừng','khỏi','chớ','ko','khum'}
STOP -= NEG

def tokens(text):
    return re.findall(r'[^\W\d_]+',unicodedata.normalize('NFC',text).lower())

def phrases(text):
    # Build adjacent n-grams before filtering. Do not join across punctuation.
    text = re.sub(r'https?://\S+|www\.\S+|@\S+', ' . ', text, flags=re.I)
    for run in re.findall(r'[^\W\d_]+(?:[ \t]+[^\W\d_]+)*',unicodedata.normalize('NFC',text.lower())):
        w=run.split()
        for n in (1,2,3):
            for i in range(len(w)-n+1):
                p=w[i:i+n]
                if min(map(len,p))<2 or p[-1] in NEG:
                    continue
                if p[0] in STOP or (p[-1] in STOP and p[0] not in NEG):
                    continue
                if len(set(p))==1 and n>1:
                    continue
                yield ' '.join(p)

def redundant(term, chosen):
    a=' '+term+' '
    return any(a in ' '+s+' ' or ' '+s+' ' in a for s in chosen)

def extract(data,path,min_df=3,top_k=20):
    raw=pd.read_csv(path,dtype=str,keep_default_na=False)
    col='text_phobert' if 'text_phobert' in raw else 'comment_text_clean'
    s=raw.set_index('sample_uid',verify_integrity=True)[col]
    if set(s.index)!=set(data.sample_uid) or not data.sample_uid.is_unique:
        raise ValueError('Text UID set differs from sentiment')
    s=s.loc[data.sample_uid].str.strip()
    if s.isin(['','#ERROR!']).any():
        raise ValueError('Invalid input text')
    vec=TfidfVectorizer(analyzer=phrases,min_df=int(min_df),sublinear_tf=True)
    matrix=vec.fit_transform(s)
    terms=vec.get_feature_names_out()
    rows=[]
    for ev,idx in data.groupby('event_id').indices.items():
        name=' '.join(tokens(data.KOL_name.iloc[idx[0]].split('(')[0]))
        for subset in ('all','negative'):
            ix=idx if subset=='all' else idx[data.label.iloc[idx].eq('negative').to_numpy()]
            if not len(ix):
                continue
            part=matrix[ix]
            scores=part.mean(axis=0).A1
            support=part.getnnz(axis=0)
            valid=np.flatnonzero(support>=min(2,int(min_df)))
            def weight(i):
                return scores[i]*(1+0.35*terms[i].count(' '))
            chosen=[]
            for k in sorted(valid,key=lambda i:(-weight(i),terms[i])):
                term=terms[k]
                if (' '+term+' ') in (' '+name+' ') or redundant(term,chosen):
                    continue
                chosen.append(term)
                rows.append((ev,subset,len(ix),len(chosen),term,int(support[k]),scores[k],weight(k)))
                if len(chosen)>=top_k:
                    break
    return pd.DataFrame(rows,columns=['event_id','subset','n','rank','term','support','mean_tfidf','ranking_score'])

def topics(e,kw):
    rows=[]
    for r in e.itertuples():
        for subset,n in [('all',r.total_comments),('negative',r.negative_count)]:
            group=kw[(kw.event_id==r.event_id)&(kw.subset==subset)]
            terms=group.term.head(5).tolist()
            status='review' if terms else ('no_comments' if n==0 else 'insufficient_terms')
            rows.append([r.event_id,r.event_type,subset,n,len(group),' · '.join(terms),status])
    return pd.DataFrame(rows,columns=['event_id','event_type','subset','n','term_count','topic_candidates','status'])

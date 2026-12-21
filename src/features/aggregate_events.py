"""Run from the repository root with python -m src.features.aggregate_events."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.explanation.extract_keywords import extract, topics
from src.features.event_review import extra_plots, extend_report, review

LABELS = {'negative':6291, 'neutral':8294, 'positive':5405}
SOURCES = {'human':7405, 'gemini-3.8-flash':2037, 'model_phobert_sc1':10548}
DAY = 'cmt_days_from_T'
EVENT = 'event_id'
MODEL = 'model_phobert_sc1'
FLAGS = {'CMT_08551','CMT_12609','CMT_12982'}

def check(ok, message):
    if not ok:
        raise ValueError(message)

def load(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    fields = ['sample_uid',EVENT,DAY,'KOL_name','event_type','commenter_id','post_id',
              'label','label_source','reply_count','metadata_review','model_score']
    for c in fields:
        check(c in d, f'Missing {c}')
        if c != 'model_score':
            check(d[c].str.strip().ne('').all(), f'Empty {c}')
    check(len(d)==19990 and d.sample_uid.is_unique, 'Unexpected count or duplicate UID')
    check(set(d.sample_uid)=={f'CMT_{i:05d}' for i in range(1,19991)},'Unexpected UIDs')
    d['KOL_name'] = d.KOL_name.str.strip()
    for c in [DAY,'reply_count']:
        x = pd.to_numeric(d[c],errors='raise')
        check((x.ge(0)&x.mod(1).eq(0)).all(), c)
        d[c] = x.astype(int)
    check(d[DAY].between(0,14).all(), 'Outside T0–T14')
    check(d.label.value_counts().to_dict()==LABELS, 'Label totals changed')
    check(d.label_source.value_counts().to_dict()==SOURCES, 'Source totals changed')
    check(d.groupby(EVENT)[['KOL_name','event_type']].nunique().eq(1).all().all(), 'Event metadata')
    check(d.groupby('post_id')[EVENT].nunique().eq(1).all(), 'Post maps to multiple events')
    check(d.groupby('event_type')[EVENT].nunique().to_dict()=={'Drama':16,'Positive':13}, 'Event counts')
    check(d.metadata_review.isin(['True','False']).all(), 'Review flag')
    d['metadata_review'] = d.metadata_review.eq('True')
    check(set(d.loc[d.metadata_review,'sample_uid'])==FLAGS,'Unexpected review flags')
    m = d.label_source.eq(MODEL)
    check(d.model_score[~m].eq('').all(), 'Unexpected score on reference label')
    d['model_score'] = pd.to_numeric(d.model_score, errors='coerce')
    check(d.model_score[m].between(1/3-1e-7,1).all(), 'Invalid model score')
    for label in LABELS:
        d[label] = d.label.eq(label).astype(int)
    for k, source in zip(['human','llm','model'], SOURCES):
        d[k] = d.label_source.eq(source).astype(int)
    return d

def aggregate(d, daily=False):
    keys = [EVENT,DAY] if daily else [EVENT]
    meta = d.drop_duplicates(EVENT).set_index(EVENT)[['event_type','KOL_name']].rename(columns={'KOL_name':'kol_name'})
    counts = {k+'_count':(k,'sum') for k in [*LABELS,'human','llm','model']}
    a = d.groupby(keys).agg(total_comments=('sample_uid','size'),total_posts=('post_id','nunique'),
        unique_commenters=('commenter_id','nunique'),total_replies=('reply_count','sum'),
        metadata_review_count=('metadata_review','sum'),active_days=(DAY,'nunique'),**counts)
    if daily:
        index = pd.MultiIndex.from_product([sorted(meta.index), range(15)],names=keys)
        a = a.reindex(index,fill_value=0).drop(columns='active_days')
    denom = a.total_comments.replace(0,np.nan)
    for k in [*LABELS,'human','llm','model']:
        a[k+'_ratio'] = a[k+'_count']/denom
    a['ari'] = 100*a.negative_ratio
    a['replies_per_comment'] = a.total_replies/denom
    return a.reset_index().merge(meta,on=EVENT,validate='many_to_one')

def tests(d, threshold):
    rows, details = [], []
    sizes=d.groupby(EVENT).sample_uid.transform("size")
    for name, mask in [('all',d.label.notna()),('human_only',d.human.eq(1)),
                       ('human_gemini',d.model.eq(0)),('exclude_review',~d.metadata_review),
                       ('exclude_low_score',d.model.eq(0)|d.model_score.ge(threshold))] + [(f"min_n_{n}",sizes.ge(n)) for n in (50,100,200) if sizes.max()>=n]:
        e = aggregate(d[mask])
        details.append(e.assign(scenario=name))
        for metric in (['ari','total_comments','unique_commenters','total_replies','replies_per_comment']
                       if name=='all' else ['ari']):
            x,y = [e.loc[e.event_type.eq(t),metric] for t in ['Drama','Positive']]
            check(len(x)>0 and len(y)>0, 'Empty comparison')
            u,p = mannwhitneyu(x,y,alternative='two-sided',method='asymptotic',use_continuity=True)
            rows.append([name,metric,len(x),len(y),x.mean(),y.mean(),x.median(),y.median(),
                         u,p,2*u/(len(x)*len(y))-1])
    return pd.DataFrame(rows,columns=['scenario','metric','n_drama','n_positive','mean_drama',
        'mean_positive','median_drama','median_positive','U_drama','p_two_sided','rank_biserial']),pd.concat(details)

def figures(e, day, out):
    colors = {'Drama':'#B43A35','Positive':'#087E78'}
    a = e.sort_values('ari')
    fig,ax = plt.subplots(figsize=(10,10),layout='constrained')
    ax.barh(a[EVENT],a.ari,color=a.event_type.map(colors))
    ax.set(xlabel='ARI (%)',title='Tỷ lệ bình luận tiêu cực theo sự kiện',xlim=(0,100))
    fig.savefig(out/'event_ari.png',dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(3,1,figsize=(10,8),sharex=True,layout='constrained')
    for t,g in day.groupby('event_type'):
        b = g.groupby(DAY)
        for ax,v in zip(axes,[b.ari.mean(),b.total_comments.sum(),b.ari.count()]):
            ax.plot(v.index,v,marker='o',label=t,color=colors[t])
    for ax,label in zip(axes,['ARI trung bình (%)','Bình luận','Sự kiện có dữ liệu']):
        ax.set_ylabel(label)
        ax.grid(axis='y',alpha=.18)
    axes[0].legend()
    axes[2].set_xticks(range(15),[f'T{i}' for i in range(15)])
    fig.savefig(out/'event_daily.png',dpi=160)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(8,5),layout='constrained')
    for t,g in e.groupby('event_type'):
        ax.scatter(g.total_comments,g.total_replies,label=t,color=colors[t])
    ax.set(xlabel='Bình luận',ylabel='Tổng reply_count',title='Tương tác theo sự kiện')
    ax.legend()
    fig.savefig(out/'event_engagement.png',dpi=160)
    plt.close(fig)

def run(cfg, task='all'):
    src = Path(cfg['sentiment'])
    out, features = Path(cfg['reports']), Path(cfg['features'])
    d = load(src)
    e, day = aggregate(d), aggregate(d,True)
    check(len(e)==29 and len(day)==435, 'Expected 29 events and 435 event-days')
    for table in [e,day]:
        check(table.total_comments.sum()==len(d),'Lost comments')
        check(table.ari.isna().equals(table.total_comments.eq(0)), 'Empty-day ARI')
        for k,v in LABELS.items():
            check(table[k+'_count'].sum()==v, 'Lost labels')
    out.mkdir(parents=True,exist_ok=True)
    features.mkdir(parents=True,exist_ok=True)
    def write(frame, name, folder=out):
        frame.to_csv(folder/name,index=False,encoding='utf-8-sig')
    write(e,'event_features.csv',features)
    write(day,'event_daily_features.csv',features)
    write(e[[EVENT,'event_type','total_comments','human_count','llm_count','model_count',
             'human_ratio','llm_ratio','model_ratio']],'event_source_distribution.csv')
    write(review(d,cfg),'metadata_review.csv')
    write(e[[EVENT,'event_type','total_comments','total_posts','unique_commenters','total_replies',
             'replies_per_comment','active_days']],'event_engagement.csv')
    threshold = float(cfg['low_score'])
    check(0<=threshold<=1, 'Invalid score threshold')
    stats,details = tests(d,threshold)
    write(stats,'event_statistical_tests.csv')
    write(details,'event_sensitivity.csv')
    figures(e,day,out)
    extra_plots(e,day,stats,out)
    topic_table=None
    text = next((Path(cfg[k]) for k in ('text','annotation') if Path(cfg[k]).is_file()),None)
    status = 'Chưa chạy TF-IDF vì thiếu file văn bản.'
    if text is not None:
        kw = extract(d,text,cfg['min_df'],cfg['top_k'])
        write(kw,'event_keywords.csv')
        topic_table=topics(e,kw)
        write(topic_table,'event_topics.csv')
        status = f'Đã xuất {len(kw)} dòng từ khóa từ {text}.'
    elif task=='keywords':
        raise FileNotFoundError('Cần file SC1 hoặc annotation trong configs/event_analysis.yaml')
    else:
        for name in ['event_keywords.csv','event_topics.csv']:
            if (out/name).exists():
                raise FileNotFoundError('Previous keyword results found. Restore text or select a fresh reports directory.')
    audit = dict(input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                 n=len(d),events=len(e),event_days=len(day),empty_days=int(day.ari.isna().sum()),
                 labels=d.label.value_counts().to_dict(),sources=d.label_source.value_counts().to_dict(),
                 review_count=int(d.metadata_review.sum()),low_score_threshold=threshold,
                 low_score_count=int(d.model_score.lt(threshold).sum()),keywords=status)
    (out/'event_data_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    lines = ['# Phân tích sự kiện T0–T14','',
        f'{len(d):,} bình luận, {len(e)} sự kiện, {d.post_id.nunique()} bài đăng. '
        f"Trong 435 tổ hợp sự kiện và ngày có {audit['empty_days']} tổ hợp không quan sát được bình luận.",
        '', '## ARI theo sự kiện','',
        'ARI bằng 100 lần tỷ lệ bình luận tiêu cực. Mỗi sự kiện có trọng số bằng nhau trong kiểm định.',
        '', '| Mẫu | Trung vị Drama | Trung vị Positive | U | p hai phía | r |',
        '|---|---:|---:|---:|---:|---:|']
    for r in stats.query("metric=='ari'").itertuples():
        lines.append(f'| {r.scenario} | {r.median_drama:.2f} | {r.median_positive:.2f} | {r.U_drama:g} | {r.p_two_sided:.4g} | {r.rank_biserial:.3f} |')
    lines.extend(['','Mann–Whitney U hai phía dùng xấp xỉ chuẩn, hiệu chỉnh liên tục và đồng hạng. '
        'r dương khi Drama có xu hướng cao hơn. Phân tích chính dùng toàn bộ nhãn. '
        'Các kiểm định phụ mang tính thăm dò, p chưa hiệu chỉnh đa kiểm định.',
        '', '![ARI](event_ari.png)','', '## Diễn biến và tương tác','',
        '![Diễn biến](event_daily.png)','',
        'ARI ngày chỉ lấy trung bình trên sự kiện có bình luận trong ngày. Thành phần sự kiện thay đổi theo ngày. '
        'Ngày trống có số bình luận bằng 0 và ARI để trống.',
        '', '![Tương tác](event_engagement.png)','',
        'Tương tác dựa trên bình luận, số người bình luận và tổng reply_count. Không có dữ liệu lượt thích trong file sentiment.',
        '', '## Từ khóa','',status,'','## Giới hạn','',
        f'Có {audit["low_score_count"]} dự đoán có điểm dưới {threshold:g}. Điểm softmax chưa hiệu chuẩn. '
        'Chỉ loại các mẫu này trong kiểm tra độ nhạy. Ba UID cần đối chiếu metadata được giữ trong phân tích chính. '
        'Tỷ lệ nhãn dự đoán khác nhau giữa các sự kiện. Recall lớp Negative trên Test là 46,75%. '
        'Dữ liệu gồm cả sự kiện dùng khi huấn luyện nên chưa chứng minh khả năng dự báo trên sự kiện mới.'])
    extend_report(lines,e,day,stats,topic_table)
    (out/'event_analysis_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(audit,ensure_ascii=False,indent=2))
    print(out/'event_analysis_report.md')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',nargs='?',default='all',choices=['all','keywords'])
    parser.add_argument('--config',default='configs/event_analysis.yaml')
    parser.add_argument('--input',help='Override sentiment CSV')
    args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf8'))
    if args.input:
        cfg['sentiment']=args.input
    run(cfg,args.task)

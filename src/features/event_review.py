from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def review(d, cfg):
    cols=['sample_uid','event_id','cmt_days_from_T','post_id','KOL_name']
    a=d.loc[d.metadata_review,cols].copy()
    a['reason']=a.sample_uid.map({'CMT_08551':'day / post','CMT_12609':'day / case','CMT_12982':'event / day / text'})
    a['annotation_check']='missing_file'
    path=Path(cfg['annotation'])
    if path.exists():
        raw=pd.read_csv(path,dtype=str,keep_default_na=False).set_index('sample_uid',verify_integrity=True)
        for i,row in a.iterrows():
            uid=row.sample_uid
            if uid not in raw.index:
                a.at[i,'annotation_check']='missing_uid'
                continue
            diff=[c for c in cols[1:] if c not in raw or str(row[c]).strip()!=raw.at[uid,c].strip()]
            a.at[i,'annotation_check']='different_or_missing: '+','.join(diff) if diff else 'same_as_window'
    a['resolution']='pending_original_source'
    return a

def extra_plots(e,day,stats,out):
    fig,ax=plt.subplots(figsize=(7,5),layout='constrained')
    for i,(t,color) in enumerate([('Drama','#af3939'),('Positive','#147d76')],1):
        y=e.loc[e.event_type.eq(t),'ari'].to_numpy()
        ax.boxplot(y,positions=[i],widths=.45,showfliers=False,medianprops={'color':'black'})
        ax.scatter(i+np.linspace(-.12,.12,len(y)),y,color=color,zorder=4)
    ax.set_xticks([1,2],['Drama (16)','Positive (13)'])
    ax.set(ylabel='ARI (%)',title='Mỗi điểm là một sự kiện',ylim=(-3,100))
    fig.savefig(out/'ari_boxplot.png',dpi=170)
    plt.close(fig)
    s=stats[stats.metric=='ari'].iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    for k,t,color in [('median_drama','Drama','#af3939'),('median_positive','Positive','#147d76')]:
        ax.scatter(s[k],s.scenario,color=color,label=t,s=60)
    ax.set(xlabel='Trung vị ARI (%)',title='Độ nhạy theo cách chọn mẫu',xlim=(-2,70))
    ax.legend()
    fig.savefig(out/'ari_sensitivity.png',dpi=170)
    plt.close(fig)
    p=day.pivot(index='event_id',columns='cmt_days_from_T',values='ari')
    fig,ax=plt.subplots(figsize=(10,10),layout='constrained')
    cm=plt.get_cmap('YlOrRd').copy()
    cm.set_bad('#ccd4df')
    img=ax.imshow(p.values,aspect='auto',vmin=0,vmax=100,cmap=cm)
    ax.set_xticks(range(15),[f'T{i}' for i in range(15)])
    ax.set_yticks(range(len(p)),p.index)
    ax.set_title('ARI theo ngày · Ô xám không có bình luận')
    fig.colorbar(img,ax=ax,label='ARI (%)',shrink=.65)
    fig.savefig(out/'ari_heatmap.png',dpi=170)
    plt.close(fig)

def extend_report(lines,e,day,stats,topics):
    s=stats[stats.metric=='ari'].iloc[0]
    lines += ['', '## Kết quả và độ nhạy','',
        f'Trung vị ARI của Drama cao hơn Positive {s.median_drama-s.median_positive:.2f} điểm phần trăm. '
        f'Trong mẫu này, ARI thấp nhất nhóm Drama là {e[e.event_type=="Drama"].ari.min():.2f}%, '
        f'cao nhất nhóm Positive là {e[e.event_type=="Positive"].ari.max():.2f}%. '
        'Không diễn giải sự phân tách thứ hạng thành độ chính xác dự báo.',
        '', '![Phân bố](ari_boxplot.png)','', '![Độ nhạy](ari_sensitivity.png)','',
        'Các ngưỡng 50, 100 và 200 là phân tích thăm dò dựa trên tổng bình luận từng sự kiện. '
        'Số sự kiện mỗi nhóm được ghi trong event_statistical_tests.csv.',
        '', '## Tương tác theo sự kiện','',
        '| Chỉ số | Trung vị Drama | Trung vị Positive | p |','|---|---:|---:|---:|']
    eng=stats[stats.metric!='ari']
    for r in eng.itertuples():
        lines.append(f'| {r.metric} | {r.median_drama:.3f} | {r.median_positive:.3f} | {r.p_two_sided:.4g} |')
    if eng.p_two_sided.ge(.05).all():
        lines += ['', 'Chưa tìm thấy khác biệt có ý nghĩa thống kê ở bốn chỉ số tương tác. Điều này chưa chứng minh hai nhóm tương đương.']
    n=day.total_comments.sum()
    early=day[day.cmt_days_from_T.le(1)].total_comments.sum()
    late=day[day.cmt_days_from_T.between(8,10)].groupby('event_id').total_comments.sum().nlargest(3)
    lines += ['', '## Mức độ bao phủ theo ngày','',f'T0 và T1 chiếm {early/n:.2%} bình luận. '
              'Ba sự kiện đóng góp nhiều bình luận nhất trong T8–T10 gồm '+', '.join(f'{k} ({v})' for k,v in late.items())+
              '. Cần xét quy mô từng ngày trước khi diễn giải biến động.', '', '![ARI theo ngày](ari_heatmap.png)',
              '', 'Ba UID trong metadata_review.csv vẫn cần xác minh từ bài đăng và dữ liệu nhãn gốc. Đối chiếu cùng file cửa sổ chỉ kiểm tra tính nhất quán khi ghép.']
    if topics is not None:
        lines += ['', '## Cụm từ gợi ý theo sự kiện','',
                  'Cần đọc lại ngữ cảnh trước khi đặt tên chủ đề. Cụm từ xuất hiện trong bình luận không xác nhận nguyên nhân khủng hoảng.',
                  '', '| Sự kiện | Toàn bộ | Tiêu cực |','|---|---|---|']
        for ev,g in topics.groupby('event_id'):
            a,b=[r.topic_candidates or ('Không có bình luận' if not r.n else 'Chưa đủ từ khóa') for r in g.itertuples()]
            lines.append(f'| {ev} | {a} | {b} |')

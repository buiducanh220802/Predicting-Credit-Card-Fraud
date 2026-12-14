"""Các phép tính dạy học trên TÁM dòng tự đặt, chỉ dùng thư viện chuẩn.

Không phải bản cài đặt thay thế LightGBM/XGBoost/CatBoost/sklearn. Gradient,
Newton leaf, histogram, cây đối xứng và meta nhỏ giúp nhìn thấy phép tính.
Các optimizer gradient/projected-gradient ở đây KHÁC lbfgs/SLSQP của repo.
Không dùng kết quả tám dòng để chọn mô hình cho cuộc thi.
"""
import math
import random

X = [-3., -2., -1., 0., 1., 2., 3., 4.]
Y = [0., 0., 1., 0., 1., 1., 0., 1.]
P = [[.10,.15,.25],[.20,.05,.30],[.40,.65,.55],[.30,.20,.15],
     [.80,.75,.60],[.70,.85,.70],[.60,.45,.20],[.90,.80,.95]]

def mean(a):
    return sum(a)/len(a)

def sigmoid(z):
    return 1/(1+math.exp(-z)) if z >= 0 else math.exp(z)/(1+math.exp(z))

def logit(p):
    p=max(1e-12,min(1-1e-12,p))
    return math.log(p)-math.log1p(-p)

def softplus(z):
    return max(z,0)+math.log1p(math.exp(-abs(z)))

def loss(z,y=Y):
    return mean([softplus(a)-b*a for a,b in zip(z,y)])

def auc(y,s):
    pos=[i for i,v in enumerate(y) if v==1]
    neg=[i for i,v in enumerate(y) if v==0]
    return sum((s[i]>s[j])+.5*(s[i]==s[j]) for i in pos for j in neg)/(len(pos)*len(neg))

def ranks(v):
    return [(sum(a<x for a in v)+(sum(a==x for a in v)+1)/2)/len(v) for x in v]

def logistic_encoding():
    p0=[.5]*8; g=[p-y for p,y in zip(p0,Y)]
    dw=mean([a*b for a,b in zip(g,X)]); db=mean(g); rate=.4
    w=-rate*dw; b=-rate*db; z=[w*x+b for x in X]
    rows=[dict(i=i,x=X[i],y=Y[i],p0=.5,g=g[i],gx=g[i]*X[i],z1=z[i],p1=sigmoid(z[i])) for i in range(8)]
    groups=list('AABBCCDD'); fold=[0,1]*4; alpha=2.
    def encode(y):
        result=[]
        for i in range(8):
            allowed=[j for j in range(8) if fold[j]!=fold[i]]
            prior=mean([y[j] for j in allowed]); same=[j for j in allowed if groups[j]==groups[i]]
            n=len(same); s=sum(y[j] for j in same); p=(s+alpha*prior)/(n+alpha)
            result.append(dict(i=i,group=groups[i],fold=fold[i],y=y[i],n=n,s=s,prior=prior,p=p,z=logit(p)))
        return result
    te=encode(Y); changed=Y.copy(); changed[0]=1-Y[0]
    assert te[0]['p']==encode(changed)[0]['p']
    apply=[]
    for group in ['A','B','C','D','E']:
        ids=[j for j in range(8) if groups[j]==group]
        p=(sum(Y[j] for j in ids)+alpha*mean(Y))/(len(ids)+alpha)
        apply.append(dict(group=group,n=len(ids),s=sum(Y[j] for j in ids),p=p,z=logit(p)))
    spline=[]
    for x in [0.,.25,.5,.75,1.,1.25,1.5,2.]:
        h0=max(x,0)**3; h1=max(x-1,0)**3
        z=-1+.4*x+.2*h0-.3*h1
        spline.append(dict(x=x,h0=h0,h1=h1,z=z,p=sigmoid(z)))
    assert loss(z=[r['z1'] for r in rows])<math.log(2)
    return dict(kind='Ví dụ minh họa, số tự đặt',rows=rows,gradient_w=dw,gradient_b=db,learning_rate=rate,w1=w,b1=b,
                loss_before=math.log(2),loss_after=loss([r['z1'] for r in rows]),te_rows=te,te_apply=apply,te_alpha=alpha,
                self_label_mutation_invariant=True,spline_hinge_rows=spline,
                spline_note='Cơ sở cubic hinge minh họa, KHÔNG phải các B-spline basis số học của SplineTransformer.')

def leaf(ids,g,h,l2):
    G=sum(g[i] for i in ids); H=sum(h[i] for i in ids)
    return dict(ids=ids,G=G,H=H,value=-G/(H+l2),quality=G*G/(H+l2))

def best_split(ids,g,h,l2):
    parent=leaf(ids,g,h,l2); out=[]
    vals=sorted(set(X[i] for i in ids))
    for a,b in zip(vals[:-1],vals[1:]):
        t=(a+b)/2; left=leaf([i for i in ids if X[i]<=t],g,h,l2); right=leaf([i for i in ids if X[i]>t],g,h,l2)
        out.append(dict(threshold=t,left=left,right=right,gain=.5*(left['quality']+right['quality']-parent['quality'])))
    return max(out,key=lambda r:r['gain']) if out else None,out

def trees():
    g=[.5-y for y in Y]; h=[.25]*8; l2=1.; eta=.3
    split,candidates=best_split(list(range(8)),g,h,l2)
    leaves=[split['left'],split['right']]
    options=[]
    for index,l in enumerate(leaves):
        proposal,_=best_split(l['ids'],g,h,l2)
        if proposal: options.append((proposal['gain'],index,proposal))
    gain,index,proposal=max(options,key=lambda r:r[0])
    # Minh họa best-first: chỉ một lá được tách tiếp; vẫn yêu cầu gain dương.
    if gain>0:
        leaves=leaves[:index]+[proposal['left'],proposal['right']]+leaves[index+1:]
    z=[0.]*8
    for l in leaves:
        for i in l['ids']: z[i]=eta*l['value']
    rows=[dict(i=i,x=X[i],y=Y[i],g=g[i],h=h[i],leaf_value=z[i]/eta,z1=z[i],p1=sigmoid(z[i])) for i in range(8)]
    margin=[-1.8,-1.2,-.9,-.2,.1,.4,1.1,1.6]
    p=[sigmoid(m) for m in margin]; g2=[a-y for a,y in zip(p,Y)]; h2=[a*(1-a) for a in p]
    s2,c2=best_split(list(range(8)),g2,h2,3.)
    correction=[0.]*8
    for l in [s2['left'],s2['right']]:
        for i in l['ids']: correction[i]=.025*l['value']
    offset_rows=[dict(i=i,x=X[i],y=Y[i],margin=margin[i],p0=p[i],g=g2[i],h=h2[i],delta=correction[i],
                      total=margin[i]+correction[i],p1=sigmoid(margin[i]+correction[i])) for i in range(8)]
    bins=[i//2 for i in range(8)]
    hist=[dict(bin=k,ids=[i for i in range(8) if bins[i]==k],G=sum(g[i] for i in range(8) if bins[i]==k),
               H=sum(h[i] for i in range(8) if bins[i]==k)) for k in range(4)]
    hist_splits=[]
    parent=leaf(list(range(8)),g,h,1.)
    for k in range(3):
        left=leaf([i for i in range(8) if bins[i]<=k],g,h,1.)
        right=leaf([i for i in range(8) if bins[i]>k],g,h,1.)
        hist_splits.append(dict(boundary_after_bin=k,left=left,right=right,gain=.5*(left['quality']+right['quality']-parent['quality'])))
    hist_best=max(hist_splits,key=lambda r:r['gain']); hz=[0.]*8
    for l in [hist_best['left'],hist_best['right']]:
        for i in l['ids']: hz[i]=.3*l['value']
    assert loss(z)<math.log(2)
    return dict(kind='Ví dụ minh họa, số tự đặt',l2=l2,eta=eta,split_candidates=candidates,first_split=split,
                second_best_leaf_split=proposal,final_leaves=leaves,rows=rows,loss_before=math.log(2),loss_after=loss(z),
                offset_rows=offset_rows,offset_split=s2,offset_candidates=c2,offset_loss_before=loss(margin),
                offset_loss_after=loss([r['total'] for r in offset_rows]),histogram=hist,histogram_candidates=hist_splits,
                histogram_best=hist_best,histogram_rows=[dict(i=i,bin=bins[i],x=X[i],y=Y[i],z=hz[i],p=sigmoid(hz[i])) for i in range(8)],
                histogram_loss_after=loss(hz))

def symmetric_tree():
    flags=[0,1,0,1,0,1,0,1]; g=[.5-y for y in Y]; h=[.25]*8
    ids=[int(x>.5)+2*flags[i] for i,x in enumerate(X)]; leaves=[]
    for k in range(4):
        l=leaf([i for i,v in enumerate(ids) if v==k],g,h,1.5); l['leaf_id']=k; leaves.append(l)
    rows=[]
    for i in range(8):
        v=leaves[ids[i]]['value']; z=.3*v
        rows.append(dict(i=i,x=X[i],flag=flags[i],y=Y[i],split0=int(X[i]>.5),split1=flags[i],leaf_id=ids[i],leaf_value=v,z=z,p=sigmoid(z)))
    return dict(kind='Ví dụ minh họa, số tự đặt',depth=2,eta=.3,l2=1.5,leaves=leaves,rows=rows,
                loss_before=math.log(2),loss_after=loss([r['z'] for r in rows]))

def simplex_project(v):
    u=sorted(v,reverse=True); cumulative=0.; theta=0.
    for j,a in enumerate(u,1):
        cumulative+=a; t=(cumulative-1)/j
        if a>t: theta=t
    return [max(a-theta,0.) for a in v]

def standardized_matrix():
    Z=[[logit(p) for p in row] for row in P]
    mu=[mean([row[j] for row in Z[:6]]) for j in range(3)]
    sd=[math.sqrt(mean([(row[j]-mu[j])**2 for row in Z[:6]])) for j in range(3)]
    S=[[(row[j]-mu[j])/sd[j] for j in range(3)] for row in Z]
    return Z,mu,sd,S

def meta():
    Z,mu,sd,S=standardized_matrix(); y=Y[:6]; n=6; w=[1/3]*3; a=1.5; b=0.; lam=1e-4
    def objective(w,a,b):
        u=[sum(r[j]*w[j] for j in range(3)) for r in S[:6]]
        return loss([a*v+b for v in u],y)+lam*sum(v*v for v in w)
    history=[]
    for iteration in range(120):
        u=[sum(r[j]*w[j] for j in range(3)) for r in S[:6]]
        d=[(sigmoid(a*v+b)-yy)/n for v,yy in zip(u,y)]
        gw=[a*sum(S[i][j]*d[i] for i in range(n))+2*lam*w[j] for j in range(3)]
        ga=sum(u[i]*d[i] for i in range(n)); gb=sum(d)
        before=objective(w,a,b); step=.3
        for attempt in range(30):
            nw=simplex_project([w[j]-step*gw[j] for j in range(3)])
            na=max(.1,min(10.,a-step*ga)); nb=max(-10.,min(0.,b-step*gb))
            after=objective(nw,na,nb)
            if after<=before+1e-14: break
            step*=.5
        if iteration in [0,1,2,9,29,119]: history.append(dict(iteration=iteration,before=before,after=after,w_before=w.copy(),
                          gradient_w=gw,gradient_a=ga,gradient_b=gb,step=step,w_after=nw.copy(),a_after=na,b_after=nb))
        w,a,b=nw,na,nb
    score=[sum(r[j]*w[j] for j in range(3)) for r in S]
    # Repo returns w; a,b are NOT applied in its blend(). A second calibrator follows.
    ca=1.; cb=0.; cal_history=[]
    for it in range(200):
        z=[ca*v+cb for v in score[:6]]; d=[(sigmoid(v)-yy)/6 for v,yy in zip(z,y)]
        ga=sum(score[i]*d[i] for i in range(6))+.02*ca; gb=sum(d)
        if it in [0,1,199]: cal_history.append(dict(iteration=it,a=ca,b=cb,gradient_a=ga,gradient_b=gb,loss=loss(z,y)))
        ca-=.2*ga; cb-=.2*gb
    calibrated=[sigmoid(ca*v+cb) for v in score]
    assert ca>0 and ranks(score)==ranks(calibrated)
    beta=[0.]*3; intercept=0.; log_history=[]
    for it in range(160):
        logits=[sum(row[j]*beta[j] for j in range(3))+intercept for row in S[:6]]
        d=[(sigmoid(v)-yy)/6 for v,yy in zip(logits,y)]
        grad=[sum(S[i][j]*d[i] for i in range(6))+.1*beta[j] for j in range(3)]
        if it in [0,1,159]: log_history.append(dict(iteration=it,beta=beta.copy(),intercept=intercept,gradient=grad,loss=loss(logits,y)))
        beta=[beta[j]-.2*grad[j] for j in range(3)]; intercept-=.2*sum(d)
    lr=[sum(row[j]*beta[j] for j in range(3))+intercept for row in S]
    rows=[dict(i=i,role='fit' if i<6 else 'apply',y=Y[i],p1=P[i][0],p2=P[i][1],p3=P[i][2],
               z=Z[i],standardized=S[i],score=score[i],simplex_fitted_logit=a*score[i]+b,
               calibrated_p=calibrated[i],lr_logit=lr[i],lr_p=sigmoid(lr[i])) for i in range(8)]
    rcols=[ranks([r[j] for r in P]) for j in range(3)]
    rank_blend=[.45*rcols[0][i]+.35*rcols[1][i]+.2*rcols[2][i] for i in range(8)]
    average_p=[mean(row) for row in P]; average_z=[sigmoid(mean(row)) for row in Z]
    rank_rows=[dict(i=i,y=Y[i],p1=P[i][0],p2=P[i][1],p3=P[i][2],rank1=rcols[0][i],rank2=rcols[1][i],rank3=rcols[2][i],
                    v1_rank=rank_blend[i],mean_p=average_p[i],sigmoid_mean_z=average_z[i]) for i in range(8)]
    return dict(kind='Ví dụ minh họa, số tự đặt',fit_rows=list(range(6)),apply_rows=[6,7],mu=mu,sd=sd,rows=rows,
                simplex=dict(w=w,a=a,b=b,history=history,objective=objective(w,a,b),solver='projected gradient mô phỏng, không phải SLSQP'),
                platt=dict(a=ca,b=cb,history=cal_history,toy_lambda=.02,rank_invariant=True),
                logistic=dict(beta=beta,intercept=intercept,history=log_history,toy_lambda=.1),rank_rows=rank_rows)

def selection():
    columns=[[r[j] for r in P] for j in range(3)]
    single=[auc(Y,c) for c in columns]; counts=[0,0,0]; j=max(range(3),key=lambda i:single[i]); counts[j]=1
    score=columns[j].copy(); history=[]
    for it in range(4):
        total=sum(counts); candidates=[[ (score[i]*total+c[i])/(total+1) for i in range(8)] for c in columns]
        values=[auc(Y,c) for c in candidates]; new=max(range(3),key=lambda k:values[k]); gain=values[new]-auc(Y,score)
        history.append(dict(iteration=it,counts=counts.copy(),candidate_auc=values,best_gain=gain))
        if gain<1e-7: break
        counts[new]+=1; score=candidates[new]
    weights=[v/sum(counts) for v in counts]
    rk=[ranks(c) for c in columns]
    tri=[.45*rk[0][i]+.35*rk[1][i]+.2*rk[2][i] for i in range(8)]
    fallback=[.5*rk[0][i]+.5*rk[2][i] for i in range(8)]
    best=columns[max(range(3),key=lambda i:single[i])]
    rng=random.Random(42); positives=[i for i,v in enumerate(Y) if v==1]; negatives=[i for i,v in enumerate(Y) if v==0]
    delta=[]
    for _ in range(64):
        idx=[rng.choice(positives) for _ in positives]+[rng.choice(negatives) for _ in negatives]
        y=[Y[i] for i in idx]; delta.append(auc(y,[tri[i] for i in idx])-auc(y,[best[i] for i in idx]))
    values=sorted(delta); low=values[1]; high=values[-2]; p=mean([float(v<=0) for v in delta])
    passed=low>0 and p<.05; final=tri if passed else fallback
    return dict(kind='Ví dụ minh họa, số tự đặt',single_auc=single,history=history,weights=weights,
                rows=[dict(i=i,y=Y[i],base=P[i],hill_score=score[i],tri=tri[i],fallback=fallback[i],selected=final[i]) for i in range(8)],
                bootstrap=dict(n=64,seed=42,sorted_deltas=values,low_order_statistic=low,high_order_statistic=high,p_le_zero=p,gate=passed),
                caution='Điểm discovery trên tám dòng; KHÔNG là validation độc lập. Order statistics minh họa, không dùng percentile CI chính thức của repo.')

def all_numbers():
    a=logistic_encoding(); b=trees(); c=symmetric_tree(); d=meta(); e=selection()
    answers={
        'E1':{'logit':a['rows'][4]['z1'],'sigmoid':a['rows'][4]['p1']},
        'E2':{'loss_before':a['loss_before'],'loss_after':a['loss_after']},
        'E3':{'gradient_w':a['gradient_w'],'w1':a['w1'],'gradient_b':a['gradient_b']},
        'E4':{'p':a['te_rows'][0]['p'],'z':a['te_rows'][0]['z'],'unseen':a['te_apply'][-1]['p']},
        'E5':{'G':b['first_split']['left']['G'],'H':b['first_split']['left']['H'],'lambda':1.,'leaf':b['first_split']['left']['value']},
        'E6':b['offset_rows'][0],
        'E7':d['rank_rows'][0],
        'E8':{'raw_logit':d['rows'][0]['z'][0],'mu':d['mu'][0],'sd':d['sd'][0],'standardized':d['rows'][0]['standardized'][0]},
        'E9':{'standardized':d['rows'][0]['standardized'],'weights':[.2,.3,.5],
              'score':sum(v*w for v,w in zip(d['rows'][0]['standardized'],[.2,.3,.5]))},
        'E10':{'pilots':[2750,2173,2312,2159,2515],'median':2312,'factor':1.1,'unrounded':1.1*2312,'rounds':round(1.1*2312)},
    }
    assert math.isclose(sum(d['simplex']['w']),1.,abs_tol=1e-10) and min(d['simplex']['w'])>=0
    return dict(glm_encoding=a,trees=b,catboost_symmetry=c,meta=d,selection=e,exercise_answers=answers)

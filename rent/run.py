# Python 3.10+, numpy, pandas. 모든 입력은 현재 폴더 기준.
import json,re,itertools
import pandas as pd
import numpy as np
def read(f):
    with open(f+'.json',encoding='utf8') as h:return json.load(h)
points=read('points')|read('extra')
lots=read('lots')
d=pd.read_csv('원룸12345.csv')
gate=np.array(points['명지로 109'][:2])
def number(k):return int(re.search(r'\d+',k)[0])
def locate(row):
    addr=row.도로명 if pd.notna(row.도로명) else lots[row.번지][0]
    road=addr.split()[0]
    same=[k for k in points if k.startswith(road+' ')]
    if addr in points: keys,rule=[addr],'주소 일치'
    elif same:
        keys,rule=same,'동일 도로 대표점'
        if ' ' in addr:
            keys=[min(same,key=lambda k:abs(number(k.split()[1])-number(addr.split()[1])))]
            rule='동일 도로 근접 번호'
    else:
        base=re.split(r'\d',road)[0]
        near=[k for k in points if k.startswith(base)]
        keys=[min(near,key=lambda k:abs(number(k)-number(addr)))]
        rule='모도로 번호 근사'
    p=np.median([points[k][:2] for k in keys],axis=0)
    km=np.linalg.norm((p-gate)*[111.2,88.55])
    return addr,road,rule,' | '.join(keys),*p,km
d[['사용주소','도로그룹','매칭','기준주소','위도','경도','직선km']]=pd.DataFrame([locate(r) for _,r in d.iterrows()])
d['추정km']=d.직선km*1.25
d['접근성']=2**(-d.추정km)
d['연식']=d.계약년월//100-d.건축년도
d['쾌적도대리']=2**(-d.연식/20)
d['주소보완']=d.도로명.isna().astype(int)
d['연도누락']=d.건축년도.isna().astype(int)
d['보증금']=d['보증금(만원)'].str.replace(',','').astype(float)
y=d['월세금(만원)'].to_numpy(float)
def save(df,name):df.to_csv(name+'.csv',index=False,encoding='utf-8-sig')
save(d,'features')
# 학습 부분에서만 중앙값, 범위, 범주 학습. 수치 변수 2차 항 및 교호작용.
def design(t,loc,age,w):
    cols=['전용면적(㎡)','보증금','계약년월','계약일',age]+([loc] if loc else [])
    a=d[cols].to_numpy(float)
    a=np.where(np.isnan(a),np.nanmedian(a[t],axis=0),a)
    def scale(x):
        span=np.ptp(x[t],axis=0)
        return (x-x[t].min(0))/np.where(span==0,1,span)
    a=scale(a)
    factors=np.ones(len(cols))
    if w:factors[4:]=[1.2,1.5]
    i,j=np.triu_indices(len(cols))
    x=[a*factors,scale(a[:,i]*a[:,j])*factors[i]*factors[j],d[['주소보완','연도누락']].values]
    for k in ['계약구분']+([] if loc else ['사용주소']):
        v=d[k].to_numpy()
        x.append(v[:,None]==np.unique(v[t]))
    return np.column_stack(x)
# 원본 최종 모델의 수학적 설정 구현. 동률은 입력 순서로 처리.
def predict(x,t,h):
    a,b,z=x[t],x[h],y[t]
    yield 'LR',b@np.linalg.lstsq(a,z,rcond=1e-10)[0]
    best=.01
    out=np.full(len(h),z.mean())
    n=len(t)
    for k in np.random.RandomState(123).permutation(a.shape[1]):
        idx=a[:,k].argsort()
        v=a[idx,k]
        m=np.arange(6,n-5)
        m=m[v[m]>v[m-1]+1e-7]
        if not len(m):continue
        s=z[idx].cumsum()[m-1]
        left,right=s/m,(z.sum()-s)/(n-m)
        gain=m*(n-m)/n**2*(left-right)**2
        q=gain.argmax()
        if gain[q]>=best:
            best=gain[q]
            cut=(v[m[q]-1]+v[m[q]])/2
            out=np.where(b[:,k]<=cut,left[q],right[q])
    yield 'DT',out
    out=[]
    for row in b:
        dist=np.linalg.norm(a-row,axis=1)
        k=np.argsort(dist,kind='stable')[:42]
        zero=k[dist[k]==0]
        out.append(z[zero].mean() if len(zero) else np.average(z[k],weights=1/dist[k]))
    yield 'KNN',np.array(out)
# 원본과 같은 sklearn 클래스로 교차 확인하려면 True로 변경 (별도 설치 필요)
USE_SKLEARN = False
if USE_SKLEARN:
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.neighbors import KNeighborsRegressor
    def predict(x,t,h):
        models = dict(LR=LinearRegression(fit_intercept=False),
            DT=DecisionTreeRegressor(max_depth=1,max_features=1.,min_samples_leaf=6,
                min_samples_split=5,min_impurity_decrease=.01,random_state=123),
            KNN=KNeighborsRegressor(n_neighbors=42,weights='distance'))
        for name,m in models.items():
            yield name,m.fit(x[t],y[t]).predict(x[h])
variants={'A':(None,'건축년도',0),'B':('접근성','건축년도',0),'C':(None,'쾌적도대리',0),'D':('접근성','쾌적도대리',0),'E':('접근성','쾌적도대리',1),'F':('추정km','연식',0)}
order=np.random.RandomState(123).permutation(len(d))
test,train=order[:108],order[108:]
splits=[('test',0,train,test)]
for i,h in enumerate(np.array_split(train,5)):
    splits.append(('cv',i,train[~np.isin(train,h)],h))
bins=[[] for _ in range(5)]
for road in d.도로그룹.value_counts().index:
    min(bins,key=len).extend(d.index[d.도로그룹==road])
for i,h in enumerate(bins):
    splits.append(('road_cv',i,np.setdiff1d(order,h),np.array(h)))
clean=d.도로명.fillna('').str.fullmatch('[^ ]+').to_numpy(bool)
splits.append(('road_only',0,train[clean[train]],test[clean[test]]))
rows=[]
for scope,i,t,h in splits:
    for key,args in variants.items():
        for model,p in predict(design(t,*args),t,h):
            assert np.isfinite(p).all()
            rows.extend(zip([scope]*len(h),[i]*len(h),[key]*len(h),[model]*len(h),d.NO.iloc[h],y[h],p))
pred=pd.DataFrame(rows,columns=['scope','fold','variant','model','NO','actual','prediction'])
save(pred,'predictions')
def score(g):
    e=g.actual-g.prediction
    return pd.Series(dict(n=len(g),MAE=e.abs().mean(),RMSE=np.sqrt((e**2).mean()),R2=1-(e**2).sum()/((g.actual-g.actual.mean())**2).sum()))
for group,name in [(['scope','model','variant','fold'],'folds'),(['scope','model','variant'],'metrics')]:
    result=pred.groupby(group)[['actual','prediction']].apply(score).reset_index()
    save(result,name)
print(result.pivot(index=['scope','model'],columns='variant',values='MAE').round(3))
print(d.매칭.value_counts())


# 선택 실행과 무관하게 동일한 계약을 쌍으로 재표집
g=pred[(pred.scope=='test') & (pred.model=='LR')].copy()
g['err']=abs(g.prediction-g.actual)
v=g.pivot(index='NO',columns='variant',values='err')
diff=(v.A-v.E).to_numpy()
ci=np.quantile(np.random.default_rng(123).choice(diff,(10000,len(diff))).mean(1),[.025,.975])
print('선형회귀 MAE 감소량 95% 구간 (만원)',ci.round(3))
assert len(result)==72 and len(d)==538
assert not pred.duplicated(['scope','model','variant','NO']).any()
assert all(not set(d.도로그룹.iloc[t]) & set(d.도로그룹.iloc[h]) for s,i,t,h in splits if s=='road_cv')

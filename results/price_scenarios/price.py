import json,numpy as np
rng=np.random.default_rng(0)
W=dict(agent=.25,retrieval=.25,tokens=.40,latency=.10)
def price(raw,scen,sc):
    raw=np.asarray(raw,float); a,r,t,l=raw.T
    if scen=='default': return W['agent']*a/sc[0]+W['retrieval']*r/sc[1]+W['tokens']*t/sc[2]+W['latency']*l/sc[3]
    if scen=='calls': return (a+r)/(sc[0]+sc[1])
    if scen=='tokens': return t/sc[2]
    if scen=='latency': return l/sc[3]
def ci(ids,d):
    _,inv=np.unique(ids,return_inverse=True); w=np.bincount(inv,d)/np.bincount(inv)
    b=w[rng.integers(0,len(w),(10000,len(w)))].mean(1); return w.mean(), *np.percentile(b,[2.5,97.5])
T=['fixed_direct','fixed_basic','fixed_moderate','fixed_multi']
for name,path,cfg in [('main','../review/main','main'),('hybrid','../review/hybrid3b','hybrid')]:
    c=json.load(open(path+'/cost_config.json')); c=c.get('scales',c); sc=[c['agent'],c['retrieval'],c['tokens'],c['latency']]
    S=[json.load(open(f'{path}/seed_{i}.json')) for i in range(3)]
    def get(s,sp,m,l):
        v=s[sp][m]; return v.get('any') or v[str(l)]
    methods=['gain_router']+(['gain_router_emb'] if name=='main' else [])
    for m in methods:
      for l in [0.75,1.5]:
        for scen in ['default','calls','tokens','latency']:
            ids=[];d=[];dg=[]
            for s in S:
                e=get(s,'test',m,l); r=np.array(e['q'])-l*price(e['raw'],scen,sc)
                def mat(sp): return np.stack([np.array(get(s,sp,t,l)['q'])-l*price(get(s,sp,t,l)['raw'],scen,sc) for t in T],1)
                V,Te=mat('val'),mat('test'); st=np.array(s['source_test'])
                sv=s.get('source_val')
                rule=np.zeros(len(st))
                for g in np.unique(st):
                    mine=set(s['qid_test']); rows=[]
                    for o in S:
                        oe=np.stack([np.array(get(o,'test',t,l)['q'])-l*price(get(o,'test',t,l)['raw'],scen,sc) for t in T],1)
                        rows+=[oe[j] for j,k in enumerate(o['qid_test']) if o['source_test'][j]==g and k not in mine]
                    rule[st==g]=Te[st==g,int(np.mean(rows,0).argmax())]
                ids+=s['qid_test']; d+=list(r-rule); dg+=list(r-Te[:,int(V.mean(0).argmax())])
            a=ci(ids,np.array(d)); b=ci(ids,np.array(dg))
            print(f'{name:6s} {m:16s} lam={l} {scen:8s} vs rule {a[0]:+.3f} [{a[1]:+.3f},{a[2]:+.3f}]  vs global {b[0]:+.3f} [{b[1]:+.3f},{b[2]:+.3f}]')
# C-3PO
R={r['key']:r for r in map(json.loads,open('../c3po/c3po.jsonl'))}
S=[json.load(open(f'../exp2_7b/dense/seed_{i}.json')) for i in range(3)]
keys=sorted(R); sc=[3.1,2.7,2983.25,5.751505]
acc={}
for s in S:
    for t in T:
        e=s['test'][t]['any']
        for k,q,raw in zip(s['qid_test'],e['q'],e['raw']): acc.setdefault((t,k),[]).append([q]+list(raw))
F={t:np.array([np.mean(acc[t,k],0) for k in keys]) for t in T}
q=np.array([R[k]['f1'] for k in keys]); calls=np.array([R[k]['agent_calls'] for k in keys]); ret=np.array([R[k]['retrievals'] for k in keys])
tok=np.array([R[k]['tokens'] for k in keys]); px=np.array([R[k]['proxy_tokens'] for k in keys]); lat=np.array([R[k]['latency_s'] for k in keys])
cond=np.array([(len(R[k]['question'])+len(R[k]['long_answer'])+170+len(R[k]['answer']))/4 if R[k]['long_answer'] else 0 for k in keys])
print('condensation tokens est mean',cond.mean().round())
def cost(a,r,t,l=None): return .25*a/sc[0]+.25*r/sc[1]+.4*t/sc[2]+(0 if l is None else .1*l/sc[3])
base={t:F[t][:,1:] for t in T}
scen={'full':(cost(calls,ret,tok,lat),True),'full + condensation':(cost(calls,ret,tok+cond,lat),True),
      'proxy tokens x0.07, no latency':(cost(calls,ret,tok-px+0.07*px+cond),False)}
for n,(c,l) in scen.items():
    fx={t:cost(F[t][:,1],F[t][:,2],F[t][:,3],F[t][:,4] if l else None) for t in T}
    print(n,'c3po cost',c.mean().round(3),{t[6:]:round(float(v.mean()),3) for t,v in fx.items()})
    for lam in [0.25,0.75]:
        for t in ['fixed_basic','fixed_multi']:
            d=(q-lam*c)-(F[t][:,0]-lam*fx[t]); a=ci(np.arange(len(keys)),d); print(f'   lam={lam} vs {t[6:]} {a[0]:+.3f} [{a[1]:+.3f},{a[2]:+.3f}]')

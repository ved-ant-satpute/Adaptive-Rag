import json,numpy as np
R={r['key']:r for r in map(json.loads,open('./c3po.jsonl'))}
S=[json.load(open(f'../exp2_7b/dense/seed_{i}.json')) for i in range(3)]
keys=sorted({k for s in S for k in s['qid_test']}); print('keys',len(keys),'c3po',len(R),'missing',len(set(keys)-set(R)))
src=np.array([k.split(':')[0] for k in keys])
T=['fixed_direct','fixed_basic','fixed_moderate','fixed_multi']
def table(m,l,f):
    acc={}
    for s in S:
        v=s['test'][m]; e=v.get('any') or v[str(l)]
        for k,q,c,raw in zip(s['qid_test'],e['q'],e['c'],e['raw']): acc.setdefault(k,[]).append((q,c,raw))
    return np.array([np.mean([x[f] for x in acc[k]],axis=0) if k in acc else np.nan for k in keys])
Q={m:table(m,0.75,0) for m in T}
for m in T: print(m,'F1',round(Q[m].mean(),3),{g:round(Q[m][src==g].mean(),3) for g in set(src)},'cost',round(table(m,0.75,1).mean(),3),'raw',table(m,0.75,2).mean(0).round(2))
cq=np.array([R[k]['f1'] for k in keys]); cc=np.array([R[k]['cost'] for k in keys]); cn=np.array([R[k]['cost_without_proxy_tokens'] for k in keys])
print('c3po F1',cq.mean().round(3),{g:round(cq[src==g].mean(),3) for g in set(src)},'cost',cc.mean().round(3),'noproxytok',cn.mean().round(3),'median cost',np.median(cc).round(2))
for f in ['agent_calls','retrievals','tokens','proxy_tokens','latency_s']:
    a=np.array([R[k][f] for k in keys]); print(f,a.mean().round(1),np.median(a),a.max())
print('empty',sum(not R[k]['long_answer'] for k in keys),'maxdepth/no answer f1', round(np.mean([R[k]['f1'] for k in keys if not R[k]['long_answer']] or [0]),3))
print('long replies>900', sum((t.get('new_tokens') or 0)>900 for r in R.values() for t in r['trace']))
rng=np.random.default_rng(0)
def ci(d):
    b=d[rng.integers(0,len(d),(10000,len(d)))].mean(1); return round(d.mean(),4), np.percentile(b,[2.5,97.5]).round(3).tolist()
for m in T: print('F1 diff vs',m,ci(cq-Q[m]), 'hotpot',ci((cq-Q[m])[src=='hotpotqa'])[0],ci((cq-Q[m])[src=='squad']))
# rewards vs best fixed and per-dataset rule (chosen on validation per split)
for l in [0.0,0.25,0.75,1.5,2.0]:
    glob=np.zeros(len(keys));ds=np.zeros(len(keys));n=np.zeros(len(keys));idx={k:i for i,k in enumerate(keys)}
    for s in S:
        def M(sp): 
            out=[]
            for m in T:
                v=s[sp][m]; e=v.get('any') or v[str(l)]; out.append(np.array(e['q'])-l*np.array(e['c']))
            return np.stack(out,1)
        V,Te=M('val'),M('test'); st=np.array(s['source_test'])
        sv=s.get('source_val')
        g=V.mean(0).argmax()
        for j,k in enumerate(s['qid_test']):
            i=idx[k]; glob[i]+=Te[j,g]; n[i]+=1
        mine=set(s['qid_test'])
        for src_ in set(st):
            rows=[]
            for o in S:
                for jj,k in enumerate(o['qid_test']):
                    if o['source_test'][jj]==src_ and k not in mine:
                        rows.append([(np.array((o['test'][m].get('any') or o['test'][m][str(l)])['q'])[jj]-l*np.array((o['test'][m].get('any') or o['test'][m][str(l)])['c'])[jj]) for m in T])
            b=np.mean(rows,0).argmax()
            for j,k in enumerate(s['qid_test']):
                if st[j]==src_: ds[idx[k]]+=Te[j,b]
    glob/=n; ds/=n
    for name,c in [('charged',cc),('no proxy tokens',cn)]:
        r=cq-l*c
        print(f'lam={l} {name:16s} c3po {r.mean():+.3f} global {glob.mean():.3f} rule {ds.mean():.3f} | vs global {ci(r-glob)} vs rule {ci(r-ds)}')
print('--- sensitivity')
w=dict(agent=.25,retrieval=.25,tokens=.40,latency=.10); sc=dict(agent=3.1,retrieval=2.7,tokens=2983.25,latency=5.751505)
def cost(a,r,t,lat,use_lat): return w['agent']*a/sc['agent']+w['retrieval']*r/sc['retrieval']+w['tokens']*t/sc['tokens']+(w['latency']*lat/sc['latency'] if use_lat else 0)
plan=np.array([sum(t['role']=='LLM_PLANNING' for t in R[k]['trace']) for k in keys])
ar=np.array([R[k]['retrievals'] for k in keys]); tk=np.array([R[k]['tokens']-R[k]['proxy_tokens'] for k in keys]); lenient=cost(plan,ar,tk,0,False)
tnl={m:table(m,0.75,2) for m in T}
ours={m:cost(tnl[m][:,0],tnl[m][:,1],tnl[m][:,2],0,False) for m in T}
print('lenient cost (no proxy calls/tokens, no latency): c3po',lenient.mean().round(3),{m:ours[m].mean().round(3) for m in T},'llm planning calls',plan.mean().round(2))
for l in [0.25,0.75]:
    for m in ['fixed_basic','fixed_moderate','fixed_multi']:
        print('lenient lam',l,m,ci((cq-l*lenient)-(Q[m]-l*ours[m])))
for m in ['fixed_basic','fixed_moderate','fixed_multi']:
    d=cq-Q[m]; from math import erfc; print('p',m,erfc(abs(d.mean())/(d.std(ddof=1)/len(d)**.5)/2**.5))

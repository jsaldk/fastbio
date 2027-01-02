"""Generate paired bootstrap interval summaries from one or more complete runs."""
import json,sys,random,statistics as st
from pathlib import Path
rng=random.Random(8265)
summaries={}
for arg in sys.argv[1:]:
    path=Path(arg)
    tests=json.loads(path.read_text())['cases']
    overview=summaries[path.stem]={}
    for case,data in tests.items():
        times=data['samples_ms']
        result=overview[case]={}
        for base,cand in [('orig',name) for name in times if name!='orig']+([('direct','combo'),('back','combo')] if 'combo' in times else [('direct','back')]):
            ratios=[a/b for a,b in zip(times[base],times[cand])]
            n=len(ratios)
            assert all(v>0 for v in ratios)
            med=st.median(ratios)
            boot=sorted(st.median(rng.choices(ratios,k=n)) for _ in range(10000))
            result[cand+'_vs_'+base]={'speedup':round(med,4),'lower':round(boot[249],4),'upper':round(boot[9749],4),'wins':sum(x>1 for x in ratios),'n':n}
print(json.dumps(summaries,indent=2))

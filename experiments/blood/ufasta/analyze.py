"""Median within-round ratios. Percentile intervals resample complete round pairs."""
import json, random, statistics, sys
rng = random.Random(4340)
runs=[json.load(open(filename))['results'] for filename in sys.argv[1:]]
for case,results in runs[0].items():
    assert all(r[case]['sha256_out']==results['sha256_out'] for r in runs)
    print(case)
    for baseline,test in [('original',k) for k in results['samples_ms'] if k!='original']+[('control','backport')]:
        ratios = [t1/t2 for r in runs for t1,t2 in zip(r[case]['samples_ms'][baseline],r[case]['samples_ms'][test])]
        n=len(ratios)
        bs=sorted(statistics.median(rng.choices(ratios,k=n)) for _ in range(10000))
        print(f'{test} vs {baseline}  {statistics.median(ratios):.3f}x  [{bs[249]:.3f}, {bs[9749]:.3f}]  {sum(s>1 for s in ratios)}/{n}')

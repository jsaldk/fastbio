"""Frozen stock dd3c235 regression/data domains in sorted order, single CPU."""
import subprocess,sys
# NB: fixture is an output from instrumented stock, never an input for scoring.
from pathlib import Path
obs=subprocess.check_output([sys.argv[1],sys.argv[2]],text=True).splitlines()
ref=(Path(__file__).parent/'g5.stock.trace').read_text().splitlines()
assert len(obs)==len(ref)==451
diff=[(x,y) for x,y in zip(ref,obs) if x!=y]
if diff:
    print('first stock / candidate:',diff[0])
    print('first SW stock / candidate:',next((x for x in diff if x[0].startswith('SW')),None))
    sys.exit(1)
print('Exact 441 matrix pairs and 10 SW scores')

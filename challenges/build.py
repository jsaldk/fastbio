"""Generate a static challenge board from the two public FastBio catalogs."""
import argparse
from scoring import score
import datetime
import json
from html import escape
from pathlib import Path
import re
import shutil
import subprocess
from collections import Counter
from catalog import catalog
import starters

HERE = Path(__file__).resolve().parent
REPO = 'https://github.com/jsaldk/fastbio'
PIN = '262b2dca8e17850554d390925573c661264e8fc5'
BLOB = REPO + '/blob/' + PIN + '/'

def practice(key, name, rule, metric, scorer, base, candidate, base_name, example):
    a, b = scorer(base, 2027), scorer(candidate, 2027)
    a2, b2 = scorer(base, 91), scorer(candidate, 91)
    return dict(id=key, title=name, kind='practice', track='CPU practice',
                device='Python 3', summary=rule, metric=metric,
                base=f'{a[0]:.4%}', current=f'{b[0]:.4%}', baseName=base_name, example=example,
                raw=[a[1],b[1]], check=f'{a2[0]:.4%} → {b2[0]:.4%}', fn=candidate.__name__,
                brief=f'{rule} Use Python 3.8+ with no dependencies. Read starters.py. Run python3 starters.py {key} then edit only {candidate.__name__} in a copy. Maximize {metric.lower()} using only function arguments. Beat the example ({b[0]:.4%} on seed 2027), then check --seed 91 (example {b2[0]:.4%}). No hardcoding, global state, generator inspection or grader changes. Report both scores and raw counts.')

def featured():
    return [
      dict(id='alias-check',kind='task',title='One alias, one owner',track='Command line',
           device='Bash',source=BLOB+'install.sh#L110',metric='Conflicting aliases',current='2',target='0',
           summary='Two shortcuts point to different tools in the installer help. Give each a single owner.',
           note='The two disputed aliases are hmmbuild and hmmalign. The installer resolves both to hmmbuild-fast.',
           brief='Check install.sh with bash install.sh --help | grep -E "hmmalign|hmmbuild". Verify both duplicate aliases at the pinned revision and on main. If still present, correct help to match resolve_tool and add an offline duplicate-alias test. Keep resolution unchanged. Check bash install.sh --list and --list-all (61 and 113 names on the pinned version). Do not install anything.'),
      practice('cache-rush','Cache Rush','Keep eight slots full of the right items as demand shifts. Decide what to evict on every miss.', 'Cache hit rate',starters.cache_score,starters.fifo,starters.evict,'FIFO','Least recently used'),
      practice('echo-match','Echo Match','Reunite the letters of a message with their noisy copy. Find the pairs that survived editing.', 'Pooled pair F1',starters.text_score,starters.diagonal,starters.align,'Diagonal match','Matching blocks'),
      dict(id='argv',kind='task',title='Every byte counts',track='Command line',device='Rust · Unix',
           source=BLOB+'cli/tests/catalog.rs',metric='Launcher paths',current='122',target='452',
           note='Source coverage at the pinned revision. 61 tools × 2 routes today. Aim for 113 native tools × 4 routes. These counts describe the tests, not fresh passes.',
           summary='Check all four ways of starting each native tool. Even an empty argument must survive.',
           brief='Extend featured_commands_forward_arguments_and_status in cli/tests/catalog.rs with isolated Unix stubs for all native tools (113 at the pin). Exercise direct and run forms of both alias and canonical names. Preserve spaces, empty arguments, --, invalid UTF-8 bytes and exit 23. Run cargo test --offline --manifest-path cli/Cargo.toml --test catalog -- --nocapture. Report tested routes and failures.'),
      dict(id='hsort',kind='task',title='Faster header sorting',track='File handling',device='Rust · CPU',
           source=BLOB+'tools/ufasta-fast/src/cmds.rs#L1494',metric='Matched speedup',current='Unmeasured',target='≥1.10×',
           note='The published hsort numbers do not establish an hsort -f baseline. Measure both builds locally.',
           summary='Speed up case-insensitive sorting without changing the order of tied headers.',
           brief='Inspect tools/ufasta-fast. Compare hsort -f on a deterministic synthetic file of 100,000 short records with mixed-case ties, seed 2027. Include the generator. From tools/ufasta-fast use cargo build --release --offline and target/release/ufasta-fast hsort -f -. Verify byte-exact stdout plus exit status, including empty inputs. Report medians for at least 7 paired runs and peak RSS. Do not infer this speed from plain hsort.')]
    
def build(repo, rev, date, dest):
    if not re.fullmatch('[a-f0-9]{40}', rev):
        raise ValueError('Use a full commit SHA')
    tools = catalog((repo/'README.md').read_text(),(repo/'ADDITIONAL.md').read_text())
    rules = {
        'exact': dict(name='Identical output', minimum=1.10, maxError=0,
                      goal='At least 1.10× as fast as pinned FastBio. Match every output byte and exit status.'),
        'pareto': dict(name='Pareto front', minimum=1.50, maxError=1e-6,
                       goal='At least 1.50× as fast as pinned FastBio. Only one preapproved continuous field may vary, by at most 1 ppm of its fixed scale. Keep decisions and all other fields exact. If no eligible field exists, submit byte-identical work to Exact.'),
    }
    for item in tools:
        item.update(kind='tool', source=REPO+'/blob/'+rev+'/'+item['path'],
                    device=' / '.join(m['device'] for m in item['modes'] if not m['speed'].startswith('N/A')),
                    targets={lane:item['id']+'-'+lane for lane in rules})
    items=featured()+tools
    ids={c['id'] for c in items}
    challenges=[key for c in tools for key in c['targets'].values()]
    if len(ids)!=len(items) or len(set(challenges)|ids)!=len(items)+len(challenges) or not all(
            re.fullmatch(r'[A-Za-z0-9_.-]+',s) for s in ids):
        raise ValueError('Invalid or duplicate ID')
    entries=json.loads((HERE/'verified.json').read_text())
    tool_ids={t['id'] for t in tools}
    verified=score(tool_ids, [r for r in entries if r['id'] in tool_ids])
    seen={r['pr'] for r in verified}
    for r in entries:
        if r['id'] in tool_ids:
            continue
        if (set(r)!={'id','by','pr','date','result'} or r['id'] not in ids or
            not re.fullmatch(r'[A-Za-z0-9-]{1,39}',r['by']) or type(r['pr']) is not int or
            r['pr']<1 or r['pr'] in seen or not isinstance(r['result'],str) or not r['result'].strip()):
            raise ValueError('Invalid verified record')
        seen.add(r['pr'])
        datetime.date.fromisoformat(r['date'])
        verified.append(r)
    verified.sort(key=lambda r:r['date'],reverse=True)
    data=dict(date=date,revision=rev,repo=REPO,pin=PIN,items=items,verified=verified,rules=rules)
    dest.mkdir(exist_ok=True,parents=True)
    for name in ['starters.py','start.txt','Barlow-OFL.txt','Barlow.woff','falcon.webp']:
        shutil.copyfile(HERE/name,dest/name)
    lines=['FASTBIO OPEN', 'Read start.txt first. Pick one or several IDs.', 'FastBio baseline '+rev, '']
    for lane,r in rules.items():
        lines.append(r['name']+' / '+r['goal'])
    for c in items:
        if c['kind']=='tool':
            lines.extend(['', ' | '.join(c['targets'].values()), c['track']+' · '+c['device'], c['source']])
        else:
            lines.extend(['', c['id']+' | '+c['title'],c['brief'],c.get('source','starters.py')])
    (dest/'challenges.txt').write_text('\n'.join(lines)+'\n')
    (dest/'progress.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
    (dest/'index.html').write_text(render(data))
    (dest/'.nojekyll').touch()
    for slug in ('games','tools'):
        (dest/slug).mkdir(exist_ok=True)
        (dest/slug/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>FastBio</title><meta http-equiv="refresh" content="0;url=../#'+slug+'"><a href="../#'+slug+'">Open '+slug+'</a>')
    return data


def render(data):
    data=dict(data,starter=(HERE/'starters.py').read_text(),guide=(HERE/'start.txt').read_text())
    tools=[c for c in data['items'] if c['kind']=='tool']
    if any(c['kind'] not in {'practice','task','tool'} for c in data['items']):
        raise ValueError('Unsupported public content')
    counts=[(len(tools),'FastBio tools'),(len(tools)*2,'Challenges'),(len({c['track'] for c in tools}),'Categories')]
    stats=''.join(f'<a href="#board"><strong>{n}</strong><span>{name}</span></a>' for n,name in counts)
    fallback='<p><a class="text" href="start.txt">Read the agent instructions</a> · <a class="text" href="challenges.txt">Full challenge list</a></p>'
    for c in tools:
        summary=' · '.join(m['device']+' '+m['speed'] for m in c['modes'])
        fallback+=('<details class="panel"><summary><b>'+escape(c['title'])+'</b> · '+escape(summary)+'</summary>'
                   +'<p>'+escape(' / '.join(c['targets'].values()))+'</p><p><a href="'+escape(c['source'])+'">Source ↗</a></p></details>')
    return ((HERE/'template.html').read_text().replace('@@STATS@@',stats).replace('@@FALLBACK@@',fallback)
            .replace('@@CSS@@',(HERE/'style.css').read_text()).replace('@@JS@@',(HERE/'app.js').read_text())
            .replace('@@DATA@@',json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=HERE.parent)
    p.add_argument('--rev')
    p.add_argument('--date',default=datetime.datetime.now(datetime.timezone.utc).date().isoformat())
    p.add_argument('--out',type=Path,default=HERE.parent/'dist')
    a=p.parse_args()
    rev=a.rev or subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.repo,text=True).strip()
    out=build(a.repo,rev,a.date,a.out)
    print(Counter(c['kind'] for c in out['items']))

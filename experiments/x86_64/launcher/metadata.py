"""Extract only static registry data and format strings from pinned FastBio."""
import hashlib, json, re, sys
from pathlib import Path
if not __debug__: raise RuntimeError('enable assertions')
source=Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(source).hexdigest()=='49ae68141d242477c17d3144b64173c681c26545565602ea2f3d203e0564d149'
src=source.decode()
fields = 'name alias bin dir cuda_so peak_throughput peak_speedup exact_parity'.split()
cols = [[json.loads(s) for s in re.findall('^        '+k+': (.*),$', src,re.M)] for k in fields]
assert all(len(c)==113 for c in cols)
hidden = set(re.findall(r'"([^"]+)"',src.split('const ADDITIONAL:')[1].split('];')[0]))
assert len(hidden)==52
def text(label,s):
    assert '\0' not in s
    print(label+': .byte '+','.join(map(str,s.encode()+b'\0')))
def heading(name,alias,state,rate,speed,parity):
    return f'{name:<15} {alias:<10} {state:<11} {rate:<26} {speed:<28} {parity}\n'
print('.section .rodata')
header = heading('Tool','Alias','Status','Peak Throughput','Peak Speedup','Exact Parity')
header += heading('-'*14,'-'*9,'-'*10,'-'*25,'-'*27,'-'*30)
title = 'fastbio — Native Rust + C + CUDA Bio Tool Catalog'
text('heading_plain',title+'\n\n'+header)
text('heading_color','\033[1m'+title+'\033[0m\n\n'+header)
footer = '\nRun `fastbio bench [tool]` for full multi-hardware tables or `fastbio build all` to compile.\n'
text('footer',footer)
cap=32+len((header+title+footer).encode())
rows=[]
for i,(name,alias,bin,dir,lib,rate,speed,parity) in enumerate(zip(*cols)):
    prefix = f'{name:<15} {alias:<10} '
    suffix = f' {rate:<26} {speed:<28} {parity}\n'
    cap+=len((prefix+suffix).encode())+24
    labels=[]
    for j,value in enumerate([bin,dir+'/target/release',lib,lib.replace('.so','_cu13.so'),
                              lib.replace('.so','_cu12.so'),prefix,suffix]):
        label=f's_{i}_{j}'
        text(label,value)
        labels.append(label)
    rows.append(','.join(labels+[str(int(name in hidden))]))
assert cap<=65536
print('.ifdef EMBEDDED\n.section .data.rel.ro,"aw",@progbits\n.endif')
print('.balign 8\nregistry:')
for row in rows: print('.quad '+row)
print('registry_end:')

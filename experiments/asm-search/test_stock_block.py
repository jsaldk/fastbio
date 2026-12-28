"""Exercise adaptive reverse DP, including ties on a block boundary."""
import ctypes as c
from pathlib import Path
import subprocess as sp
import tempfile


def replay(call, q, t, goal, expected, last_zero=False):
    # Exercise the allocation path, the exact workspace and one byte short.
    extra = 16 * (len(q) + len(t) + 16)
    for reserve in (0, extra, extra-1):
        checked_replay(call, q, t, goal, expected, last_zero, reserve)


def checked_replay(call, q, t, goal, expected, last_zero, reserve):
    n,m=len(q),len(t)
    profile=bytes(8+(0 if last_zero and i==n-1 else 6 if x==s else -8)
                  for s in range(21) for i,x in enumerate(q))
    arrays=[c.create_string_buffer(buf) for buf in (profile,t,q,t)]
    size=8*(n+1)+n*m+n+m+reserve
    space=c.create_string_buffer(b"\xa5"*(size+32))
    cap=2*(n+m)+1
    cigar=c.create_string_buffer(b"\xa5"*(cap+32))
    req=(c.c_uint64*16)(n,m,*map(c.addressof,arrays),0,0,8,11,1,
                        c.addressof(space)+16,size,c.addressof(cigar)+16,cap,
                        (goal<<32)|0x53544b32)
    result=(c.c_uint64*11)()
    rc=call(req,result)
    for buf in (space,cigar):
        assert buf.raw[:16]==buf.raw[-17:-1]==b"\xa5"*16
    if expected is None:
        assert rc==-11,rc
        return
    actual=(rc,*result[:5],c.string_at(c.addressof(cigar)+16).decode())
    assert actual==(0,goal,1,*expected), (actual,expected)


with tempfile.TemporaryDirectory() as d:
    so=Path(d)/"trace.so"
    obj=so.with_suffix(".o")
    sp.run(["as","--64","--fatal-warnings","--defsym","STOCK_MM=1",
            "--defsym","VECTOR_TRACE=1","-I",".","-o",obj,"trace.s"],check=True)
    sp.run(["ld","-shared","-z","noexecstack","-o",so,obj],check=True)
    fn=c.CDLL(str(so)).asm_sw_trace
    fn.argtypes=[c.POINTER(c.c_uint64)]*2
    fn.restype=c.c_int
    for n in (1,7,8,15,16,31,32,33,39,40,41,127,128,129,257,513):
        replay(fn,bytes(n),bytes(n),6*n,(n,1,n,f"{n}M"))
    for n in (31,32,33,39,40,41):
        end=n-1 if n%8==0 else n
        replay(fn,bytes(n),bytes(n),6*(n-1),(end,1,end,f"{end}M"),True)
    for k in (1,7,8,9,23,32,37,64,96):
        q=bytes(34)+bytes([1])*k+bytes([2])*50
        t=bytes(34)+bytes([2])*50
        for a,b,op in ((q,t,"I"),(t,q,"D")):
            replay(fn,a,b,6*84-10-k,(len(a),1,len(b),f"50M{k}{op}34M"))
    replay(fn,bytes(67),bytes(67),403,None)
    print("PASS 123 reverse DP checks including long gaps, tied peaks and score miss")

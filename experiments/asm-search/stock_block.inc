# SPDX-License-Identifier: GPL-3.0-only
# Reverse, origin-anchored affine DP for wide MMseqs2 mode 1 hits.
# Follow the moving frontiers of lib/block-aligner/src/scan_block.rs
# (MMseqs2 20-ae60e). A new rectangle wins only on strict improvement.
# Ties inside it prefer later target, then later query coordinates.
# Private entry from trace.s. rdi=request, rsi=result, r15=direction base.
.equ BQ, 0                 # lower query bound, inclusive
.equ BT, 8                 # lower target bound, inclusive
.equ BS, 16                # block size
.equ BMIN, 24
.equ BQI, 32               # checkpoint coordinates
.equ BTJ, 40
.equ BREQ, 48
.equ BRES, 56
.equ BDIR, 64
.equ BMEM, 72              # allocation length
.equ BKEEP, 80             # start of checkpoint storage
.equ BQ0, 88               # current rectangle
.equ BT0, 96
.equ BQ1, 104
.equ BT1, 112
.equ BROW, 120             # directions for current target row
.equ BMAX, 128             # highest score in current step
.equ BBEST, 132
.equ BXCOUNT, 136               # consecutive X-drop count
.equ BYCOUNT, 140               # steps since last improvement
.equ BMOVE, 144            # 0 grow, 1 right, 2 down
.equ BDIV, 148             # orientation for DP ties
.equ BCORNER, 152
.equ BNEXT, 156
.equ BDIAG, 160
.equ BOPEN, 164
.equ BEXT, 168
.equ BBIAS, 172
.equ BGOAL, 176
.equ BPEAKQ, 184
.equ BPEAKT, 192
.equ BALT, 200               # secondary AA row in a 3Di + AA trace
.equ BNEG, -1073741824

.Lblock_trace:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,216
    mov rbp,rsp
    mov [rbp+BREQ],rdi
    mov [rbp+BRES],rsi
    mov [rbp+BDIR],r15
    mov r12,[rdi]
    mov r13,[rdi+8]
    mov eax,[rdi+64]
    mov [rbp+BBIAS],eax
    mov eax,[rdi+72]
    mov [rbp+BOPEN],eax
    mov eax,[rdi+80]
    mov [rbp+BEXT],eax
    mov eax,[rdi+124]
    mov [rbp+BGOAL],eax
    # Each live edge and checkpoint holds pairs of 32-bit H and gap
    # scores. Extra lanes at the end allow a full prefix scan.
    lea rsi,[r12+r13+16]
    shl rsi,4
    # Use caller-owned space only when the direction matrix AND
    # unrolled path fit below both arrays. Other callers still map.
    cmp qword ptr [rdi+88],0
    je .Lbmap
    mov rax,[rdi+96]
    sub rax,rsi
    jb .Lbmap
    add rax,[rdi+88]
    mov rdx,r12
    imul rdx,r13
    add rdx,r15
    add rdx,r12
    add rdx,r13
    cmp rax,rdx
    jb .Lbmap
    mov qword ptr [rbp+BMEM],0
    jmp .Lbspace
.Lbmap:
    mov [rbp+BMEM],rsi
    xor edi,edi
    mov edx,3
    mov r10d,34
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    test rax,rax
    js .Lbexit
.Lbspace:
    mov r14,rax
    lea r15,[rax+r12*8+64]
    lea rax,[r15+r13*8+64]
    mov [rbp+BKEEP],rax
    mov qword ptr [rbp+BMIN],32
.Lbretry:
    mov rax,[rbp+BMIN]
    mov [rbp+BS],rax
    xor eax,eax
    mov [rbp+BQ],rax
    mov [rbp+BT],rax
    mov [rbp+BQ0],rax
    mov [rbp+BT0],rax
    mov [rbp+BBEST],eax
    mov [rbp+BXCOUNT],rax
    mov [rbp+BMOVE],eax
    mov dword ptr [rbp+BCORNER],BNEG
    mov dword ptr [rbp+BMAX],BNEG
    mov rdi,r14
    lea rcx,[r12+8]
    mov rax,0xc0000000c0000000
    rep stosq
    call .Lbbounds
    mov dword ptr [rbp+BDIV],1
    call .Lbrect
    call .Lbsave
.Lbcheck:
    inc dword ptr [rbp+BYCOUNT]
    mov eax,[rbp+BMAX]
    cmp eax,[rbp+BGOAL]
    je .Lbwin
    jg .Lbmiss
    cmp eax,[rbp+BBEST]
    jle .Lbdrop
    mov [rbp+BBEST],eax
    mov dword ptr [rbp+BYCOUNT],0
    call .Lbsave
.Lbdrop:
    mov eax,[rbp+BMIN]
    imul eax,[rbp+BEXT]
    add eax,[rbp+BOPEN]
    add eax,[rbp+BMAX]
    cmp eax,[rbp+BBEST]
    jge .Lbxok
    inc dword ptr [rbp+BXCOUNT]
    cmp dword ptr [rbp+BXCOUNT],2
    jae .Lbmiss
    jmp .Lbedges
.Lbxok:
    mov dword ptr [rbp+BXCOUNT],0
.Lbedges:
    mov rcx,[rbp+BS]
    mov rax,[rbp+BQ]
    add rax,rcx
    mov rdx,[rbp+BT]
    add rdx,rcx
    cmp rdx,r13
    jbe .Lbtmore
    cmp rax,r12
    ja .Lbmiss
    jmp .Lbdown
.Lbtmore:
    cmp rax,r12
    ja .Lbright
    cmp ecx,4096
    jae .Lbshrink
    mov edi,[rbp+BYCOUNT]
    shl edi,3
    cmp edi,ecx
    jae .Lbgrow
    test edi,edi
    jz .Lbshrink
    cmp dword ptr [rbp+BMOVE],0
    je .Lbgrow
.Lbshrink:
    cmp rcx,[rbp+BMIN]
    jbe .Lbchoose
    cmp dword ptr [rbp+BYCOUNT],0
    jne .Lbchoose
    mov edi,[rbp+BMAX]
    cmp [r14+rax*8-8],edi
    jge .Lbhalve
    cmp [r14+rax*8-16],edi
    jge .Lbhalve
    cmp [r15+rdx*8-8],edi
    jge .Lbhalve
    cmp [r15+rdx*8-16],edi
    jl .Lbchoose
.Lbhalve:
    shr rcx,1
    mov [rbp+BS],rcx
    add [rbp+BQ],rcx
    add [rbp+BT],rcx
    mov dword ptr [rbp+BMOVE],0
    call .Lbsave
.Lbchoose:
    # First eight H cells of the right and bottom edges.
    mov rax,[rbp+BQ]
    mov rdx,[rbp+BT]
    mov edi,BNEG
    mov esi,BNEG
    mov ecx,8
.Lbprefix:
    cmp edi,[r14+rax*8]
    cmovl edi,[r14+rax*8]
    cmp esi,[r15+rdx*8]
    cmovl esi,[r15+rdx*8]
    inc rax
    inc rdx
    dec ecx
    jnz .Lbprefix
    cmp esi,edi
    jg .Lbdown
.Lbright:
    mov rax,[rbp+BQ]
    mov [rbp+BQ0],rax
    mov rdx,[rbp+BT]
    lea rcx,[rdx+8]
    mov [rbp+BT],rcx
    mov ecx,[r15+rdx*8+56]
    add rdx,[rbp+BS]
    mov [rbp+BT0],rdx
    mov eax,1
    jmp .Lbshift
.Lbdown:
    mov rdx,[rbp+BT]
    mov [rbp+BT0],rdx
    mov rax,[rbp+BQ]
    lea rcx,[rax+8]
    mov [rbp+BQ],rcx
    mov ecx,[r14+rax*8+56]
    add rax,[rbp+BS]
    mov [rbp+BQ0],rax
    mov eax,2
.Lbshift:
    mov [rbp+BNEXT],ecx
    mov edx,[rbp+BMOVE]
    test edx,edx
    jz .Lbclearcorner
    cmp eax,edx
    jne .Lbturn
.Lbclearcorner:
    mov dword ptr [rbp+BCORNER],BNEG
.Lbturn:
    mov [rbp+BMOVE],eax
    mov [rbp+BDIV],eax
    mov dword ptr [rbp+BMAX],BNEG
    call .Lbbounds
    call .Lbrect
    mov eax,[rbp+BNEXT]
    mov [rbp+BCORNER],eax
    jmp .Lbcheck

.Lbsave:
    # Forced edge shifts cannot grow, so no checkpoint is needed there.
    mov rax,[rbp+BQ]
    mov rdx,[rbp+BT]
    mov rcx,[rbp+BS]
    lea rdi,[rax+rcx]
    cmp rdi,r12
    ja .Lbsaved
    lea rdi,[rdx+rcx]
    cmp rdi,r13
    ja .Lbsaved
    mov [rbp+BQI],rax
    mov [rbp+BTJ],rdx
    mov rdi,[rbp+BKEEP]
    lea rsi,[r14+rax*8]
    rep movsq
    lea rsi,[r15+rdx*8]
    mov rcx,[rbp+BS]
    rep movsq
.Lbsaved:
    ret

.Lbgrow:
    # Rewind to the last winning block, then append bottom-left and
    # right rectangles. A tie across rectangles goes to the right.
    mov rax,[rbp+BQI]
    mov rdx,[rbp+BTJ]
    mov [rbp+BQ],rax
    mov [rbp+BT],rdx
    mov rsi,[rbp+BKEEP]
    lea rdi,[r14+rax*8]
    mov rcx,[rbp+BS]
    rep movsq
    lea rdi,[r15+rdx*8]
    mov rcx,[rbp+BS]
    rep movsq
    mov dword ptr [rbp+BYCOUNT],0
    mov dword ptr [rbp+BMOVE],0
    mov dword ptr [rbp+BCORNER],BNEG
    mov dword ptr [rbp+BMAX],BNEG
    mov [rbp+BT0],rdx
    add rax,[rbp+BS]
    mov [rbp+BQ0],rax
    shl qword ptr [rbp+BS],1
    call .Lbbounds
    mov rax,[rbp+BS]
    shr rax,1
    add rax,[rbp+BT]
    mov [rbp+BT1],rax
    mov dword ptr [rbp+BDIV],2
    call .Lbrect
    mov rax,[rbp+BT1]
    mov [rbp+BT0],rax
    mov rax,[rbp+BQ]
    mov [rbp+BQ0],rax
    call .Lbbounds
    mov dword ptr [rbp+BDIV],1
    call .Lbrect
    call .Lbsave
    jmp .Lbcheck

.Lbbounds:
    mov rcx,[rbp+BS]
    mov rax,[rbp+BQ]
    add rax,rcx
    lea rdx,[r12+1]
    cmp rax,rdx
    cmova rax,rdx
    mov [rbp+BQ1],rax
    mov rax,[rbp+BT]
    add rax,rcx
    lea rdx,[r13+1]
    cmp rax,rdx
    cmova rax,rdx
    mov [rbp+BT1],rax
    ret

.Lbmiss:
    shl qword ptr [rbp+BMIN],1
    cmp qword ptr [rbp+BMIN],4096
    jbe .Lbretry
    mov ebx,-11                # replay with conventional banded SW
    jmp .Lbfree
.Lbwin:
    mov rsi,[rbp+BRES]
    mov [rsi],eax
    mov rax,[rbp+BPEAKQ]
    dec rax
    mov [rsi+16],rax
    mov rax,[rbp+BPEAKT]
    dec rax
    mov [rsi+32],rax
    xor ebx,ebx
.Lbfree:
    mov rdi,r14
    mov rsi,[rbp+BMEM]
    test rsi,rsi
    jz .Lbnomap
    mov eax,11
    syscall
    test eax,eax
    js .Lbexit
.Lbnomap:
    mov eax,ebx
.Lbexit:
    mov rdi,[rbp+BREQ]
    mov rsi,[rbp+BRES]
    add rsp,216
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# r14[q] holds H,D on the previous target row. r15[t] holds H,I
# at the bottom of the previous block. Only one frontier is incoming.
.Lbrect:
    mov eax,[rbp+BCORNER]
    mov [rbp+BDIAG],eax
    mov r11,[rbp+BT0]
    cmp dword ptr [rbp+BDIV],2
    jne .Lbrow
    mov rcx,[rbp+BQ1]
    mov rax,[rbp+BQ0]
    sub rcx,rax
    lea rdi,[r14+rax*8]
    mov rax,0xc0000000c0000000
    rep stosq
.Lbrow:
    mov r10,[rbp+BQ0]
    mov edx,[rbp+BDIAG]
    mov r8d,BNEG
    mov r9d,BNEG
    mov dword ptr [rbp+BDIAG],BNEG
    cmp dword ptr [rbp+BDIV],2
    jne .Lbstart
    mov r9d,[r15+r11*8]
    mov r8d,[r15+r11*8+4]
    mov [rbp+BDIAG],r9d
.Lbstart:
    test r11,r11
    jz .Lborigin
    mov rax,[rbp+BREQ]
    mov rbx,[rax+24]
    movzx ebx,byte ptr [rbx+r11-1]
    cmp ebx,20
    ja .Lbbad_symbol
    imul rbx,r12
    add rbx,[rax+16]
    mov rcx,[rax+48]
    test rcx,rcx
    jz .Lbalternate
    mov rsi,[rax+56]
    movzx esi,byte ptr [rsi+r11-1]
    cmp esi,20
    ja .Lbbad_symbol
    imul rsi,r12
    add rcx,rsi
.Lbalternate:
    mov [rbp+BALT],rcx
    lea rax,[r11-1]
    imul rax,r12
    add rax,[rbp+BDIR]
    mov [rbp+BROW],rax
    test r10,r10
    jnz .Lbcell
    # q=0 boundary, reachable by deletions.
    mov edx,[r14]
    mov eax,[r14+4]
    sub eax,[rbp+BEXT]
    mov r9d,edx
    sub r9d,[rbp+BOPEN]
    cmp eax,r9d
    cmovg r9d,eax
    mov [r14],r9d
    mov [r14+4],r9d
    inc r10
.p2align 4
.Lbcell:
    # I (query only), D (target only), with opening winning ties.
    xor edi,edi
    sub r8d,[rbp+BEXT]
    sub r9d,[rbp+BOPEN]
    cmp r8d,r9d
    cmovl r8d,r9d
    setg dil
    shl edi,2
    mov esi,[r14+r10*8+4]
    sub esi,[rbp+BEXT]
    mov eax,[r14+r10*8]
    sub eax,[rbp+BOPEN]
    cmp esi,eax
    cmovl esi,eax
    setg cl
    movzx ecx,cl
    shl ecx,3
    or edi,ecx
    mov [r14+r10*8+4],esi
    movzx r9d,byte ptr [rbx+r10-1]
    mov rcx,[rbp+BALT]
    test rcx,rcx
    jz .Lbcombined
    movzx eax,byte ptr [rcx+r10-1]
    add r9d,eax
.Lbcombined:
    sub r9d,[rbp+BBIAS]
    add r9d,edx
    mov edx,[r14+r10*8]
    # Gap choices I=2 and D=3. On equal gap scores use the
    # incoming frontier (BDIV=1 selects D, BDIV=2 selects I).
    mov eax,4
    sub eax,[rbp+BDIV]
    mov ecx,2
    cmp r8d,esi
    cmovg eax,ecx
    cmovg esi,r8d
    mov ecx,3
    cmovl eax,ecx
    mov ecx,1
    cmp esi,r9d
    cmovl eax,ecx
    cmovg r9d,esi
    or edi,eax
.Lbput:
    mov [r14+r10*8],r9d
    mov rax,[rbp+BROW]
    mov [rax+r10-1],dil
    cmp r9d,[rbp+BMAX]
    jl .Lbnext
    mov [rbp+BMAX],r9d
    mov [rbp+BPEAKQ],r10
    mov [rbp+BPEAKT],r11
.Lbnext:
    inc r10
    cmp r10,[rbp+BQ1]
    jb .Lbcell
.Lbendrow:
    mov [r15+r11*8],r9d
    mov [r15+r11*8+4],r8d
    inc r11
    cmp r11,[rbp+BT1]
    jb .Lbrow
    ret

.Lborigin:
    # t=0 boundary. H(0,0)=0. Other cells have no local restart.
    test r10,r10
    jnz .Lbfirst
    xor r9d,r9d
    mov [r14],r9d
    inc r10
.Lbfirst:
    sub r8d,[rbp+BEXT]
    sub r9d,[rbp+BOPEN]
    cmp r8d,r9d
    cmovl r8d,r9d
    mov r9d,r8d
    mov [r14+r10*8],r9d
    inc r10
    cmp r10,[rbp+BQ1]
    jb .Lbfirst
    jmp .Lbendrow

.Lbbad_symbol:
    mov rsp,rbp
    mov ebx,-22
    jmp .Lbfree

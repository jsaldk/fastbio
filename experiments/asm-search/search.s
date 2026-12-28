# Linux x86-64, GNU as. No C runtime. Build with --defsym THREE_DI=1
# for structure tokens. Only the score table and bias policy vary.
.intel_syntax noprefix
.global _start
.extern fs_asm_score
.equ NWORK, 256
.equ STACK, 16384
.ifndef BATCH
.equ BATCH, 32
.endif
.equ DB_ROWS, 0
.equ DB_N, 8
.equ DB_MAX, 16
.ifdef GAPPED
.ifndef DUAL
.equ SHUFFLE_DB,1
.endif
.endif

.section .rodata
usage:
.ifdef DUAL
.ascii "usage: program QUERY.3di.fa TARGET.3di.fa THREADS TOP_K SCORE_FLOOR BIAS_0_OR_1 QUERY.aa.fa TARGET.aa.fa\n"
.else
.ascii "usage: program QUERY.fa TARGET.fa|= THREADS TOP_K SCORE_FLOOR BIAS_0_OR_1\n"
.endif
.equ nusage, .-usage
bad:
.ascii "input, memory or output error (expected nonempty protein/token FASTA)\n"
.equ nbad, .-bad
nocpu:
.ascii "requires AVX2 and FMA with OS vector state enabled\n"
.equ nnocpu, .-nocpu
.include "matrices.inc"
.balign 8
half: .float 0.5
scale3: .float 0.15

.section .bss
.balign 64
qdb: .skip 144
tdb: .skip 144
nthreads: .skip 8
limit: .skip 8
floor_score: .skip 8
correction: .skip 8
self_mode: .skip 8
stride: .skip 8
scratch: .skip 8
scores: .skip 8
ranking: .skip 8
blocks: .skip 8
block_size: .skip 8
first_q: .skip 8
batch_len: .skip 8
ntasks: .skip 8
.balign 64
ticket: .skip 64
tids: .skip 4*NWORK
.balign 64
stacks: .skip STACK*NWORK
prefix: .skip 2048
outbuf: .skip 65536
digits: .skip 32

.section .text
_start:
.ifdef DUAL
    cmp qword ptr [rsp], 9
.else
    cmp qword ptr [rsp], 7
.endif
    jne syntax
    mov eax, 1
    cpuid
    and ecx, 0x1c001000
    cmp ecx, 0x1c001000
    jne cpu_error
    xor ecx, ecx
    xgetbv
    and eax, 6
    cmp eax, 6
    jne cpu_error
    mov eax, 7
    xor ecx, ecx
    cpuid
    test ebx, 32
    jz cpu_error
    mov rdi, [rsp+32]
    call number
    test eax, eax
    jz syntax
    cmp eax, NWORK
    ja syntax
    mov [rip+nthreads], rax
    mov rdi, [rsp+40]
    call number
    mov [rip+limit], rax
    mov rdi, [rsp+48]
    call number
    cmp eax, 255
    ja syntax
    mov [rip+floor_score], rax
    mov rdi, [rsp+56]
    call number
    cmp eax, 1
    ja syntax
    mov [rip+correction], rax
.ifdef STREAM
    jmp stream_start
.else
    mov rdi, [rsp+16]
    lea rsi, [rip+qdb]
    call read_fasta
    mov rdi, [rsp+24]
    cmp byte ptr [rdi], '='
    jne .Lseparate
    cmp byte ptr [rdi+1], 0
    jne .Lseparate
    mov qword ptr [rip+self_mode], 1
    mov rdi, [rsp+16]
.Lseparate:
    lea rsi, [rip+tdb]
    call read_fasta
    mov rax, [rip+tdb+DB_N]
    cmp rax, [rip+limit]
    jae .Lalloc
    mov [rip+limit], rax
.Lalloc:
    mov rsi, [rip+limit]
    test rsi, rsi
    jz success
    shl rsi, 3
    call alloc
    mov [rip+ranking], rax
    # Worker scratch: 21 profile rows, corrections, DP state and sentinel.
    imul rsi, [rip+qdb+DB_MAX], 23
    add rsi, 64
    and rsi, -64
    mov [rip+stride], rsi
    imul rsi, [rip+nthreads]
    call alloc
    mov [rip+scratch], rax
    imul rsi, [rip+tdb+DB_N], BATCH
    call alloc
    mov [rip+scores], rax
.Lbatch:
    mov rax, [rip+qdb+DB_N]
    sub rax, [rip+first_q]
    jz success
    mov ecx, BATCH
    cmp rax, rcx
    cmova rax, rcx
    mov [rip+batch_len], rax
.endif
score_window:
    # Enough target partitions to fill one host even for a single query.
    mov rcx, [rip+batch_len]
    mov rax, [rip+nthreads]
.ifdef SPLITS
    imul rax, rax, SPLITS
.endif
    lea rax, [rax+rcx-1]
    xor edx, edx
    div rcx
    cmp rax, [rip+tdb+DB_N]
    cmova rax, [rip+tdb+DB_N]
    mov [rip+blocks], rax
    imul rcx, rax
    mov [rip+ntasks], rcx
    mov rcx, rax
    mov rax, [rip+tdb+DB_N]
    lea rax, [rax+rcx-1]
    xor edx, edx
    div rcx
    mov [rip+block_size], rax
run_pool:
    mov qword ptr [rip+ticket], 0
    # clone with CLONE_VM|FS|FILES|SIGHAND|THREAD|SYSVSEM and
    # PARENT_SETTID|CHILD_CLEARTID. Thread zero runs on the initial stack.
    mov r12d, 1
.Lspawn:
    # A short last window can have fewer tickets than requested threads.
    cmp r12, [rip+ntasks]
    jae .Lmain_thread
    cmp r12, [rip+nthreads]
    jae .Lmain_thread
    lea rsi, [rip+stacks]
    imul rax, r12, STACK
    add rsi, rax
    lea rdx, [rip+tids]
    lea rdx, [rdx+r12*4]
    mov r10, rdx
    xor r8d, r8d
    mov edi, 0x350f00
    mov eax, 56
    syscall
    test rax, rax
    js failure
    jz .Lchild
    inc r12
    jmp .Lspawn
.Lchild:
    mov rdi, r12
    call worker
    xor edi, edi
    mov eax, 60
    syscall
    ud2
.Lmain_thread:
    xor edi, edi
    call worker
    mov r12d, 1
.Ljoin:
    cmp r12, [rip+ntasks]
    jae .Ljoined
    cmp r12, [rip+nthreads]
    jae .Ljoined
    lea rdi, [rip+tids]
    lea rdi, [rdi+r12*4]
.Lwait:
    mov edx, [rdi]
    test edx, edx
    jz .Lnext_join
    xor esi, esi
    xor r10d, r10d
    mov eax, 202
    syscall
    test rax, rax
    jz .Lwait
    cmp rax, -11
    je .Lwait
    cmp rax, -4
    je .Lwait
    jmp failure
.Lnext_join:
    inc r12
    jmp .Ljoin
.Ljoined:
.ifdef STREAM
    ret
.else
    xor r12d, r12d
.Lemit:
    mov rdi, r12
    call emit
    inc r12
    cmp r12, [rip+batch_len]
    jb .Lemit
    add [rip+first_q], r12
    jmp .Lbatch

.endif

# Decimal argument in [0, 2^31-1]. No signs or suffixes.
number:
    xor eax, eax
    cmp byte ptr [rdi], 0
    je syntax
.Ldigit:
    movzx ecx, byte ptr [rdi]
    sub ecx, '0'
    cmp ecx, 9
    ja syntax
    imul rax, rax, 10
    add rax, rcx
    cmp rax, 0x7fffffff
    ja syntax
    inc rdi
    cmp byte ptr [rdi], 0
    jne .Ldigit
    ret

# Anonymous zero-filled storage, length in rsi.
alloc:
    xor edi, edi
    mov edx, 3
    mov r10d, 34
    mov r8, -1
    xor r9d, r9d
    mov eax, 9
    syscall
    test rax, rax
    js failure
    ret

.ifdef STREAM
.include "window.inc"
.else
# Private mapping: the source is never altered. Compact residues in place.
# DB descriptor = array of (sequence pointer, length), count, longest length.
read_fasta:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbp, rsi
    xor esi, esi
    xor edx, edx
    mov eax, 2
    syscall
    test rax, rax
    js failure
    mov r8, rax
    mov edi, eax
    xor esi, esi
    mov edx, 2
    mov eax, 8
    syscall
    test rax, rax
    jle failure
    mov rsi, rax
    xor edi, edi
    mov edx, 3
    mov r10d, 2
    xor r9d, r9d
    mov eax, 9
    syscall
    test rax, rax
    js failure
    mov r12, rax
    lea r13, [r12+rsi]
    mov rdi, r8
    mov eax, 3
    syscall
    mov rdi, r12
    mov rcx, rsi
    xor esi, esi
    mov al, '>'
.Lcount:
    repne scasb
    jne .Lcounted
    add rsi, 16
    test rcx, rcx
    jnz .Lcount
.Lcounted:
    test rsi, rsi
    jz failure
    call alloc
    mov [rbp+DB_ROWS], rax
    mov r14, rax
    mov r15, r12
    xor ebx, ebx
    mov r8d, 1
    lea r9, [rip+letters]
.ifndef THREE_DI
    lea rax, [rip+tdb]
    cmp rbp, rax
    jne .Lscan
    lea r9, [rip+masked_letters]
.endif
.Lscan:
    cmp r12, r13
    je .Lend
    movzx eax, byte ptr [r12]
    inc r12
    cmp al, 10
    je .Lnewline
    cmp al, 13
    je .Lnewline
    cmp al, '>'
    je .Lheader
    test rbx, rbx
    jz failure
    xor r8d, r8d
    cmp al, ' '
    je .Lscan
    cmp al, 9
    je .Lscan
    movzx eax, byte ptr [r9+rax]
    cmp eax, 21
    jae failure
    mov [r15], al
    inc r15
    jmp .Lscan
.Lnewline:
    mov r8d, 1
    jmp .Lscan
.Lheader:
    test r8d, r8d
    jz failure
    test rbx, rbx
    jz .Lfirst
    call .Lfinish
.Lfirst:
    inc rbx
    cmp rbx, 0x7fffffff
    ja failure
    mov [r14], r15
    add r14, 16
    cmp r12, r13
    je failure
    cmp byte ptr [r12], 32
    jbe failure
.Lskip:
    cmp r12, r13
    je failure
    mov al, [r12]
    inc r12
    test al, al
    jz failure
    cmp al, 10
    je .Lnewline
    cmp al, 13
    jne .Lskip
    jmp .Lnewline
.Lend:
    test rbx, rbx
    jz failure
    call .Lfinish
    mov [rbp+DB_N], rbx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
.Lfinish:
    mov rax, r15
    sub rax, [r14-16]
    jz failure
    cmp rax, 0x7fffffff
    ja failure
    mov [r14-8], rax
    cmp rax, [rbp+DB_MAX]
    jbe .Ldone_record
    mov [rbp+DB_MAX], rax
.Ldone_record:
    ret

.endif
# rdi = workspace, rsi = query symbols, rdx = query length.
# The correction row is reused as DP scratch after profile construction.
profile:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    imul r15, rdx, 21
    add r15, r12
    mov ebp, MATRIX_BIAS
    xor ebx, ebx
    cmp qword ptr [rip+correction], 0
    jne .Lbias_loop
    mov rdi, r15
    mov rcx, r14
    xor eax, eax
    rep stosb
    jmp .Lrows
.Lbias_loop:
    movzx esi, byte ptr [r13+rbx]
    imul edi, esi, 21
    lea r8, [rip+matrix]
    add r8, rdi
    xor edx, edx
    mov rax, rbx
    sub rax, 20
    cmovb rax, rdx
    lea rdi, [rbx+20]
    cmp rdi, r14
    cmova rdi, r14
    mov rcx, rax
    movsx edx, byte ptr [r8+rsi]
    neg edx
.Lsum:
    movzx r9d, byte ptr [r13+rcx]
    movsx r9d, byte ptr [r8+r9]
    add edx, r9d
    inc rcx
    cmp rcx, rdi
    jb .Lsum
    sub rax, rdi
    cvtsi2sd xmm0, edx
    cvtsi2sd xmm1, eax
    divsd xmm0, xmm1
.ifdef THREE_DI
    lea r9, [rip+expectation]
    addsd xmm0, qword ptr [r9+rsi*8]
    cvtsd2ss xmm0, xmm0
    mulss xmm0, dword ptr [rip+scale3]
.else
    lea r9, [rip+background]
    cvtsd2ss xmm0, xmm0
    xor ecx, ecx
.Lback:
    cvtss2sd xmm0, xmm0
    movsx edx, byte ptr [r8+rcx]
    cvtsi2sd xmm1, edx
    vfmadd231sd xmm0, xmm1, qword ptr [r9+rcx*8]
    cvtsd2ss xmm0, xmm0
    inc ecx
    cmp ecx, 21
    jb .Lback
.endif
    xorps xmm1, xmm1
    comiss xmm0, xmm1
    jb .Lneg
    addss xmm0, dword ptr [rip+half]
    jmp .Lround
.Lneg:
    subss xmm0, dword ptr [rip+half]
.Lround:
    cvttss2si eax, xmm0
.ifdef THREE_DI
    mov edx, -16
    cmp eax, edx
    cmovl eax, edx
    mov edx, 16
    cmp eax, edx
    cmovg eax, edx
.endif
    mov [r15+rbx], al
    mov edx, MATRIX_BIAS
    sub edx, eax
    cmp edx, ebp
    cmovg ebp, edx
    inc rbx
    cmp rbx, r14
    jb .Lbias_loop
.Lrows:
    lea rdi, [rip+matrix]
    mov ecx, 21
.Lrow:
    xor ebx, ebx
.Lcol:
    movzx eax, byte ptr [r13+rbx]
    movsx eax, byte ptr [rdi+rax]
    movsx edx, byte ptr [r15+rbx]
    add eax, edx
    add eax, ebp
    cmp eax, 255
    ja failure
    mov [r12+rbx], al
    inc rbx
    cmp rbx, r14
    jb .Lcol
    add r12, r14
    add rdi, 21
    dec ecx
    jnz .Lrow
    mov eax, ebp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# Only this task writes scores[query][begin:end]. One atomic per task.
worker:
.ifdef GAPPED
    cmp qword ptr [rip+gapped_stage], 0
    jne align_worker
.endif
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    imul rdi, [rip+stride]
    add rdi, [rip+scratch]
    mov r12, rdi
.Lwork:
    mov eax, 1
    lock xadd [rip+ticket], rax
    cmp rax, [rip+ntasks]
    jae .Lreturn
    xor edx, edx
    div qword ptr [rip+blocks]
    mov r14, rdx
    imul r14, [rip+block_size]
    mov r15, [rip+tdb+DB_N]
    cmp r14, r15
    jae .Lwork
    mov rcx, r14
    add rcx, [rip+block_size]
    cmp rcx, r15
    cmovb r15, rcx
    mov rbp, rax
    imul rbp, [rip+tdb+DB_N]
    add rbp, [rip+scores]
    add rax, [rip+first_q]
    mov rcx, rax
.ifdef STREAM
    add rcx, [rip+query_start]
    sub rcx, [rip+target_start]
.endif
    mov [rsp], rcx
    shl rax, 4
    add rax, [rip+qdb+DB_ROWS]
    mov r13, [rax+8]
    mov rsi, [rax]
    mov rdi, r12
    mov rdx, r13
    call profile
    mov ebx, eax
.ifdef MANY
.ifndef LONG_MANY
    cmp r13, 384
    ja .Ltarget
.endif
    mov rcx, r14
    shl rcx, 4
    add rcx, [rip+tdb+DB_ROWS]
    mov r8, r15
    sub r8, r14
    lea r9, [rbp+r14]
    mov rdi, r12
    mov rsi, r13
    mov edx, ebx
.ifdef LONG_MANY
.ifdef WIDE
    call fs_asm_wide_many
.else
    call fs_asm_long_many
.endif
.else
    call fs_asm_many
.endif
    test eax, eax
    jnz failure
.ifdef THREE_DI
    cmp qword ptr [rip+self_mode], 0
    je .Lwork
    mov rax, [rsp]
    cmp rax, r14
    jb .Lwork
    cmp rax, r15
    jae .Lwork
    mov byte ptr [rbp+rax], 255
.endif
    jmp .Lwork
.endif
.Ltarget:
    mov rax, r14
    shl rax, 4
    add rax, [rip+tdb+DB_ROWS]
    mov rcx, [rax]
    mov r8, [rax+8]
    mov rdi, r12
    mov rsi, r13
    mov edx, ebx
    imul r9, r13, 21
    add r9, r12
    call fs_asm_score
    cmp eax, 255
    ja failure
.ifdef THREE_DI
    cmp qword ptr [rip+self_mode], 0
    je .Lstore
    cmp r14, [rsp]
    jne .Lstore
    mov eax, 255
.endif
.Lstore:
    mov [rbp+r14], al
    inc r14
    cmp r14, r15
    jb .Ltarget
    jmp .Lwork
.Lreturn:
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.ifdef STREAM
.include "select.inc"
.else
# Two stable counting passes over one row. Score desc, then target key asc.
# Output zero-based query key, target key, score and diagonal as TSV.
emit:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    add r12, [rip+first_q]
    mov r13, rdi
    imul r13, [rip+tdb+DB_N]
    add r13, [rip+scores]
    lea r14, [rip+prefix]
    mov rdi, r14
    xor eax, eax
    mov ecx, 256
    rep stosq
    xor ebx, ebx
    mov r15, -1
    cmp qword ptr [rip+self_mode], 0
    cmovne r15, r12
    mov r8, [rip+floor_score]
    mov r9, [rip+tdb+DB_N]
.Lhist:
    movzx eax, byte ptr [r13+rbx]
    cmp rax, r8
    ja .Lkeep
    cmp rbx, r15
    jne .Lnext_count
.Lkeep:
    inc qword ptr [r14+rax*8]
.Lnext_count:
    inc rbx
    cmp rbx, r9
    jb .Lhist
    xor ebp, ebp
    mov ecx, 255
.Loffset:
    mov rax, [r14+rcx*8]
    mov [r14+rcx*8], rbp
    add rbp, rax
    dec ecx
    jns .Loffset
    cmp rbp, [rip+limit]
    cmova rbp, [rip+limit]
    test rbp, rbp
    jz .Lemit_done
    xor ebx, ebx
    mov r10, [rip+ranking]
.Lrank:
    movzx eax, byte ptr [r13+rbx]
    cmp rax, r8
    ja .Lplace
    cmp rbx, r15
    jne .Lnext_rank
.Lplace:
    mov rcx, [r14+rax*8]
    inc qword ptr [r14+rax*8]
    cmp rcx, rbp
    jae .Lnext_rank
    mov [r10+rcx*8], rbx
.Lnext_rank:
    inc rbx
    cmp rbx, r9
    jb .Lrank
    xor ebx, ebx
    lea rdi, [rip+outbuf]
    lea r15, [rdi+65472]
.Lline:
    mov rax, r12
    call decimal
    mov al, 9
    stosb
    mov r14, [r10+rbx*8]
    mov rax, r14
    call decimal
    mov al, 9
    stosb
    movzx eax, byte ptr [r13+r14]
    call decimal
    mov eax, 0x0a3009
    mov [rdi], eax
    add rdi, 3
    cmp rdi, r15
    jb .Lnext_line
    call flush
.Lnext_line:
    inc rbx
    cmp rbx, rbp
    jb .Lline
    call flush
.Lemit_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.endif

decimal:
    lea rsi, [rip+digits+32]
    xor ecx, ecx
    mov r8d, 10
.Ldecimal:
    xor edx, edx
    div r8
    add dl, '0'
    dec rsi
    mov [rsi], dl
    test rax, rax
    jnz .Ldecimal
    lea rcx, [rip+digits+32]
    sub rcx, rsi
    rep movsb
    ret

flush:
    lea rsi, [rip+outbuf]
    mov rdx, rdi
    sub rdx, rsi
    jz .Lreset
    mov edi, 1
.Lwrite:
    mov eax, 1
    syscall
    cmp rax, -4
    je .Lwrite
    test rax, rax
    jle failure
    add rsi, rax
    sub rdx, rax
    jnz .Lwrite
.Lreset:
    lea rdi, [rip+outbuf]
    ret

syntax:
    lea rsi, [rip+usage]
    mov edx, nusage
    jmp error
cpu_error:
    lea rsi, [rip+nocpu]
    mov edx, nnocpu
    jmp error
failure:
    lea rsi, [rip+bad]
    mov edx, nbad
error:
    mov edi, 2
    mov eax, 1
    syscall
    mov edi, 2
    jmp quit
success:
.ifdef PHASES
    call report_phases
.endif
    xor edi, edi
quit:
    mov eax, 231
    syscall
    ud2
.section .note.GNU-stack,"",@progbits

.ifdef WIDE
.include "widest.s"
.endif

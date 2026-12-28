# Two independent read cursors and one complete-record buffer per file.
# Raw bytes may split anywhere, even between CR and LF or inside the ID.
.ifndef FAST_WRAP
.equ FAST_WRAP, 0
.endif
.if (FAST_WRAP != 0) && (FAST_WRAP != 1)
.error "FAST_WRAP must be 0 or 1"
.endif
.ifndef WINDOW
.equ WINDOW, 4194304
.endif
.ifndef READ_SIZE
.equ READ_SIZE, 131072
.endif
.if WINDOW < 1024
.error "WINDOW must be at least 1 KiB"
.endif
.if READ_SIZE < 1
.error "READ_SIZE must be positive"
.endif
.equ ROWS, WINDOW/32+32
.equ FD,24
.equ BUF,32
.equ CUR,40
.equ END_POS,48
.equ BASE,56
.equ CAP,64
.equ NROWS,72
.equ LETTER_MAP,80
.equ DONE,88
.equ NAME_TABLE,96
.equ NAME_BASE,104
.equ NAME_USED,112
.equ NAME_CAP,120
.equ IN_NAME,128
.equ RESIDUES,136

.section .bss
query_start: .skip 8
target_start: .skip 8
scratch_len: .skip 8
counts: .skip BATCH*8
winners: .skip 8
merge_buf: .skip 8
.section .rodata
.balign 32
subA: .fill 32,1,65
topZ: .fill 32,1,25
low15: .fill 32,1,15
.if FAST_WRAP
.Lcr32: .fill 32,1,13
.Llf32: .fill 32,1,10
.endif
.section .text

# Optional monotonic wall-time counters for the main thread. The timed
# regions do not overlap. These hooks are absent from measured builds.
.ifdef PHASES
.section .bss
phase_ns: .skip 40
.section .text
.macro mark index, sign
    push rax
    push rdi
    push rsi
    push rdx
    push rcx
    push r11
    sub rsp,16
    mov eax,228
    mov edi,1
    mov rsi,rsp
    syscall
    test eax,eax
    jnz failure
    imul rax,[rsp],1000000000
    add rax,[rsp+8]
    \sign [rip+phase_ns+\index*8],rax
    add rsp,16
    pop r11
    pop rcx
    pop rdx
    pop rsi
    pop rdi
    pop rax
.endm
report_phases:
    mark 0,add
    lea rdi,[rip+outbuf]
    .irp slot,0,1,2,3,4
        mov rax,[rip+phase_ns+\slot*8]
        call decimal
        mov al,32
        stosb
    .endr
    mov byte ptr [rdi-1],10
    lea rsi,[rip+outbuf]
    mov rdx,rdi
    sub rdx,rsi
    mov eax,1
    mov edi,2
    syscall
    cmp rax,rdx
    jne failure
    ret
.else
.macro mark index, sign
.endm
.endif

stream_start:
    mark 0,sub
    mov rdi, [rsp+16]
    lea rbp, [rip+qdb]
    mov esi, BATCH
    call open_stream
    mov rdi, [rsp+24]
    cmp word ptr [rdi], 61
    jne .Lwindow_cross
    mov qword ptr [rip+self_mode], 1
    mov rdi, [rsp+16]
.Lwindow_cross:
    lea rbp, [rip+tdb]
    mov esi, ROWS
    call open_stream
.ifndef THREE_DI
    lea rax, [rip+masked_letters]
    mov [rbp+LETTER_MAP], rax
.endif
.ifdef GAPPED
    call align_setup
.endif
    mov esi, BATCH*ROWS
    call alloc
    mov [rip+scores], rax
    # Hold a single window's top K, the running K per query, and a merge.
    mov rsi, [rip+limit]
    imul rsi, rsi, 8*(BATCH+2)
    add rsi, 64
    call alloc
    mov [rip+winners], rax
    imul rdx, [rip+limit], 8*BATCH
    add rax, rdx
    mov [rip+ranking], rax
    mov rdx, [rip+limit]
    lea rax, [rax+rdx*8]
    mov [rip+merge_buf], rax
.Lwindow_queries:
    lea rbp, [rip+qdb]
    call read_window
    test rax, rax
    jnz .Lwindow_ready
    cmp qword ptr [rip+query_start], 0
    jz failure
.ifdef GAPPED
    jmp finish_queries
.else
    jmp success
.endif
.Lwindow_ready:
    mov [rip+batch_len], rax
    lea rdi, [rip+counts]
    mov ecx, BATCH
    xor eax, eax
    rep stosq
    imul rsi, [rip+qdb+DB_MAX], 23
    add rsi, 64
    and rsi, -64
    mov [rip+stride], rsi
    imul rsi, [rip+nthreads]
    cmp rsi, [rip+scratch_len]
    jbe .Lwindow_reuse
    mov rbx, rsi
    mov rsi, [rip+scratch_len]
    test rsi, rsi
    jz .Lwindow_fresh
    mov rdi, [rip+scratch]
    mov eax, 11
    syscall
    test rax, rax
    jnz failure
.Lwindow_fresh:
    mov rsi, rbx
    call alloc
    mov [rip+scratch], rax
    mov [rip+scratch_len], rbx
.Lwindow_reuse:
.ifdef GAPPED
    call align_queries
.endif
    mov qword ptr [rip+target_start], 0
    lea rbp, [rip+tdb]
    call rewind_stream
.Lwindow_targets:
    lea rbp, [rip+tdb]
    call read_window
    test rax, rax
    jz .Lwindow_print
    add rax, [rip+target_start]
    cmp rax, 0x7fffffff
    ja failure
    cmp qword ptr [rip+limit], 0
    jz .Lwindow_next
    sub rsp, 8
    mark 1,sub
    call score_window
    mark 1,add
    add rsp, 8
    xor r12d, r12d
.Lwindow_reduce:
    mov rdi, r12
    mark 2,sub
    call reduce
    mark 2,add
    inc r12
    cmp r12, [rip+batch_len]
    jb .Lwindow_reduce
.Lwindow_next:
.ifdef GAPPED
    mov rax, [rip+tdb+RESIDUES]
    add [rip+db_residues], rax
    jc failure
.endif
    mov rax, [rip+tdb+DB_N]
    add [rip+target_start], rax
    jmp .Lwindow_targets
.Lwindow_print:
    cmp qword ptr [rip+target_start], 0
    jz failure
.ifdef GAPPED
    call align_output
.else
    xor r12d, r12d
.Lwindow_emit:
    mov rdi, r12
    call emit
    inc r12
    cmp r12, [rip+batch_len]
    jb .Lwindow_emit
.endif
    mov rax, [rip+batch_len]
    add [rip+query_start], rax
    jmp .Lwindow_queries

# rbp points to the descriptor. rdi is a path, rsi the record bound.
open_stream:
    mov [rbp+NROWS], rsi
    lea rax, [rip+letters]
    mov [rbp+LETTER_MAP], rax
    xor esi, esi
    xor edx, edx
    mov eax, 2
    syscall
    test rax, rax
    js failure
    mov [rbp+FD], rax
    mov rsi, [rbp+NROWS]
    shl rsi, 4
    call alloc
    mov [rbp+DB_ROWS], rax
.ifdef GAPPED
    mov rsi, [rbp+NROWS]
    shl rsi, 3
    call alloc
    mov [rbp+NAME_TABLE], rax
    mov esi, 65536
    call alloc
    mov [rbp+NAME_BASE], rax
    mov [rbp+NAME_CAP], rsi
.endif
    mov esi, READ_SIZE
    call alloc
    mov [rbp+BUF], rax
    mov esi, WINDOW
    call alloc
    mov [rbp+BASE], rax
    mov qword ptr [rbp+CAP], WINDOW
    ret

rewind_stream:
    mov rdi, [rbp+FD]
    xor esi, esi
    xor edx, edx
    mov eax, 8
    syscall
    test rax, rax
    jne failure
    mov [rbp+CUR], rax
    mov [rbp+END_POS], rax
    mov [rbp+DONE], rax
    ret

# r8 state 0 in sequence, 1 beginning of line, 2 header, 3 first ID byte.
# Pointers are stored as offsets until a record crossing the window has grown.
read_window:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor ebx, ebx
    xor r14d, r14d
    mov [rbp+DB_MAX], rbx
.ifdef GAPPED
    mov [rbp+NAME_USED], rbx
.endif
    mov r8d, 1
    mov r9, [rbp+LETTER_MAP]
    mov r12, [rbp+CUR]
    mov r13, [rbp+END_POS]
    mov r15, [rbp+BASE]
    cmp qword ptr [rbp+DONE], 0
    jne .Lwindow_end
    vbroadcasti128 ymm4, xmmword ptr [rip+letters+65]
    vbroadcasti128 ymm5, xmmword ptr [rip+letters+81]
.ifdef SHUFFLE_DB
    lea rax, [rip+qdb]
    cmp rbp, rax
    je .Lquery_range
.endif
.Lnext_byte:
    cmp r12, r13
    jb .Lbyte_ready
    mov rdi, [rbp+FD]
    mov rsi, [rbp+BUF]
    mov edx, READ_SIZE
.ifdef SHUFFLE_DB
    lea rax, [rip+qdb]
    cmp rbp, rax
    jne .Lread_now
    mov rcx, [rip+q_left]
    test rcx, rcx
    jz .Lix_finish
    cmp rdx, rcx
    cmova rdx, rcx
.Lread_now:
.endif
    xor eax, eax
    syscall
    cmp rax, -4
    je .Lnext_byte
    test rax, rax
    js failure
    jz .Lwindow_eof
.ifdef SHUFFLE_DB
    lea rcx, [rip+qdb]
    cmp rbp, rcx
    jne .Lread_raw
    sub [rip+q_left], rax
.Lread_raw:
.endif
    mov r12, rsi
    lea r13, [rsi+rax]
.Lbyte_ready:
    cmp r8d, 2
    jae .Lwindow_header
    test rbx, rbx
    jz .Lscalar
    lea rax, [r12+32]
    cmp rax, r13
    ja .Lscalar
    lea rax, [r14+32]
    cmp rax, [rbp+CAP]
    ja .Lscalar
    vmovdqu ymm0, [r12]
    vpsubb ymm0, ymm0, [rip+subA]
    vpsubusb ymm1, ymm0, [rip+topZ]
    vptest ymm1, ymm1
.if FAST_WRAP
    jnz .Lwrap_short
.else
    jnz .Lscalar
.endif
    vpcmpgtb ymm1, ymm0, [rip+low15]
    vpshufb ymm2, ymm4, ymm0
    vpshufb ymm3, ymm5, ymm0
    vpblendvb ymm2, ymm2, ymm3, ymm1
    vmovdqu [r15+r14], ymm2
    add r12, 32
    add r14, 32
    xor r8d, r8d
    jmp .Lnext_byte
.if FAST_WRAP
# A vector may stop at a newline, whitespace, masked letter or bad byte.
# r12+32 and r14+32 have already passed both bounds checks. Copy only
# the *logical* uppercase prefix. Bytes at and past r14 stay uncommitted.
# The original state machine always consumes the first non-uppercase byte.
.Lwrap_short:
    vpxor ymm2, ymm2, ymm2
    vpcmpeqb ymm1, ymm1, ymm2
    vpmovmskb ecx, ymm1
    not ecx
    bsf ecx, ecx                     # nonzero by vptest above
    test ecx, ecx
    jz .Lscalar
    vpcmpgtb ymm1, ymm0, [rip+low15]
    vpshufb ymm2, ymm4, ymm0
    vpshufb ymm3, ymm5, ymm0
    vpblendvb ymm2, ymm2, ymm3, ymm1
    vmovdqu [r15+r14], ymm2
    add r12, rcx
    add r14, rcx
    xor r8d, r8d
    jmp .Lscalar
.endif
.Lwindow_header:
.if FAST_WRAP
    cmp r8d, 3
    je .Lheader_byte
.ifdef GAPPED
    cmp qword ptr [rbp+IN_NAME], 0
    jne .Lheader_byte
.endif
# Only discard description text. Keep NUL rejection and both line endings.
    vpxor ymm3, ymm3, ymm3
.Ldescription:
    lea rax, [r12+32]
    cmp rax, r13
    ja .Lheader_byte
    vmovdqu ymm0, [r12]
    vpcmpeqb ymm1, ymm0, [rip+.Lcr32]
    vpcmpeqb ymm2, ymm0, [rip+.Llf32]
    vpcmpeqb ymm0, ymm0, ymm3
    vpor ymm1, ymm1, ymm2
    vpor ymm0, ymm0, ymm1
    vpmovmskb eax, ymm0
    test eax, eax
    jnz .Lstop_description
    add r12, 32
    cmp r12, r13
    jb .Ldescription
    jmp .Lnext_byte
.Lstop_description:
    bsf eax, eax
    add r12, rax
.Lheader_byte:
.endif
    movzx eax, byte ptr [r12]
    inc r12
    cmp r8d, 3
    jne .Lid_ok
    cmp al, 32
    jbe failure
    mov r8d, 2
.Lid_ok:
.ifdef GAPPED
    cmp qword ptr [rbp+IN_NAME], 0
    je .Lid_finished
    call save_id_byte
.Lid_finished:
.endif
    test al, al
    jz failure
    cmp al, 13
    je .Lstart_of_line
    cmp al, 10
    jne .Lnext_byte
.Lstart_of_line:
    mov r8d, 1
    jmp .Lnext_byte
.Lscalar:
    movzx eax, byte ptr [r12]
    inc r12
    cmp al, 13
    je .Lstart_of_line
    cmp al, 10
    je .Lstart_of_line
    cmp al, '>'
    je .Lwindow_new
    test rbx, rbx
    jz failure
    xor r8d, r8d
    cmp al, ' '
    je .Lnext_byte
    cmp al, 9
    je .Lnext_byte
    cmp r14, [rbp+CAP]
    jb .Lappend
    # mremap only when the last record straddles the decoded limit.
    mov rdi, r15
    mov rsi, [rbp+CAP]
    lea rdx, [rsi+rsi]
    mov r10d, 1
    mov eax, 25
    syscall
    test rax, rax
    js failure
    mov r15, rax
    mov [rbp+BASE], rax
    mov [rbp+CAP], rdx
    movzx eax, byte ptr [r12-1]
.Lappend:
    movzx eax, byte ptr [r9+rax]
    cmp eax, 21
    jae failure
    mov [r15+r14], al
    inc r14
    jmp .Lnext_byte
.Lwindow_new:
    cmp r8d, 1
    jne failure
.ifdef SHUFFLE_DB
    # A query range was indexed with exactly one FASTA header.
    # Reject a changed file before adding any unexpected row.
    lea rax, [rip+qdb]
    cmp rbp, rax
    jne .Lwindow_nonindexed
    inc qword ptr [rip+q_header]
    cmp qword ptr [rip+q_header], 1
    jne failure
    jmp .Lwindow_mark
.Lwindow_nonindexed:
.endif
    test rbx, rbx
    jz .Lwindow_mark
    call .Lmeasure
    cmp rbx, [rbp+NROWS]
    jae .Lwindow_pause
    cmp r14, WINDOW
    jae .Lwindow_pause
.Lwindow_mark:
    cmp rbx, [rbp+NROWS]
    jae failure
    mov rax, rbx
    shl rax, 4
    add rax, [rbp+DB_ROWS]
    mov [rax], r14
.ifdef GAPPED
    mov rax, [rbp+NAME_TABLE]
    mov rcx, [rbp+NAME_USED]
    mov [rax+rbx*8], rcx
    mov qword ptr [rbp+IN_NAME], 1
.endif
    inc rbx
    mov r8d, 3
    jmp .Lnext_byte
.Lwindow_pause:
    dec r12
    jmp .Lwindow_end
.Lwindow_eof:
.ifdef SHUFFLE_DB
    lea rax, [rip+qdb]
    cmp rbp, rax
    je failure
.endif
    mov qword ptr [rbp+DONE], 1
    cmp r8d, 2
    jae failure
    test rbx, rbx
    jz .Lwindow_end
    call .Lmeasure
.Lwindow_end:
    vzeroupper
    mov [rbp+CUR], r12
    mov [rbp+END_POS], r13
    mov [rbp+DB_N], rbx
.ifdef GAPPED
    mov [rbp+RESIDUES], r14
.endif
    mov rdi, [rbp+DB_ROWS]
    mov rcx, rbx
    jrcxz .Lfixed
.Lfix:
    add [rdi], r15
    add rdi, 16
    dec rcx
    jnz .Lfix
.Lfixed:
    mov rax, rbx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.Lmeasure:
    mov rdx, rbx
    shl rdx, 4
    add rdx, [rbp+DB_ROWS]
    mov rax, r14
    sub rax, [rdx-16]
    jz failure
    cmp rax, 0x7fffffff
    ja failure
    mov [rdx-8], rax
    cmp rax, [rbp+DB_MAX]
    jbe .Lmeasured
    mov [rbp+DB_MAX], rax
.Lmeasured:
    ret

# End-to-end mode 1 experiment. One extra target pass, with a work
# list restricted to retained pairs in the current decoded window.
.extern asm_sw_trace
.extern asm_hit_stats
.ifndef ENDPOINT
.equ ENDPOINT,0
.endif
.ifdef DUAL
.include "end.inc"
.elseif ENDPOINT
.include "end.inc"
.endif
.ifdef STOCK_FOLD
.include "stock_profile.inc"
.section .text
.else
.include "align_profile.inc"
.endif
.ifndef DUAL
.include "screen.inc"
.endif

# Result layout. First 88 bytes per entry are owned by asm_sw_trace.
.ifdef ARENA
.equ HIT, 320
.else
.equ HIT, 192
.endif
.equ BITS, 88
.equ EVAL, 96
.equ EVTXT,104
.equ STORAGE,168
.equ SIZE,176
.equ TLEN,184
.section .bss
.balign 64
qaa: .skip 144
taa: .skip 144
gapped_stage: .skip 8
profiles: .skip BATCH*32
db_residues: .skip 8
targets: .skip 8
hit_table: .skip 8
tasks: .skip 8
sorted_pairs: .skip 8
.section .rodata
.ifdef DUAL
eval_limit: .double 10.0
.else
eval_limit: .double 0.001
.endif
thousand: .float 1000.0
dhalf: .double 0.5
.section .text

# Preserve AL and the cursor registers. Only the first FASTA header
# token is used. Retain offsets across arena relocations.
save_id_byte:
    push rax
    cmp al, 32
    ja .Lid_store
    mov qword ptr [rbp+IN_NAME], 0
    xor eax, eax
.Lid_store:
    mov rcx, [rbp+NAME_USED]
    cmp rcx, [rbp+NAME_CAP]
    jb .Lid_space
    push rax
    mov rdi, [rbp+NAME_BASE]
    mov rsi, [rbp+NAME_CAP]
    lea rdx, [rsi+rsi]
    mov r10d, 1
    mov eax, 25
    syscall
    test rax, rax
    js failure
    mov [rbp+NAME_BASE], rax
    mov [rbp+NAME_CAP], rdx
    mov rcx, [rbp+NAME_USED]
    pop rax
.Lid_space:
    mov rdx, [rbp+NAME_BASE]
    mov [rdx+rcx], al
    inc qword ptr [rbp+NAME_USED]
    pop rax
    ret

.ifdef SHUFFLE_DB
.include "query_order.inc"
.endif
align_setup:
.ifdef SHUFFLE_DB
    call index_queries
.endif
    cmp qword ptr [rip+self_mode], 0
    jne syntax
.ifdef DUAL
    mov rdi, [rsp+72]
    lea rbp, [rip+qaa]
    mov esi, BATCH
    call open_stream
    mov rdi, [rsp+80]
    lea rbp, [rip+taa]
    mov esi, ROWS
    call open_stream
.endif
    mov rbx, [rip+limit]
    test rbx, rbx
    jz .Lsetup_done
    imul rsi, rbx, BATCH*HIT
    call alloc
    mov [rip+hit_table], rax
    imul rsi, rbx, BATCH*16
    call alloc
    mov [rip+tasks], rax
    lea rsi, [rbx*8]
    call alloc
    mov [rip+sorted_pairs], rax
.Lsetup_done:
    ret

.ifdef DUAL
# rdi = descriptor of 3Di window, rbp = corresponding AA window.
# Require pairs to match in count, sequence length and ID in every window.
match_windows:
    mov rcx, [rdi+DB_N]
    cmp rcx, [rbp+DB_N]
    jne failure
    mov r8, [rdi+DB_ROWS]
    mov r9, [rbp+DB_ROWS]
    test rcx, rcx
    jz .Lmatch_done
.Lmatch_loop:
    mov rax, [r8+8]
    cmp rax, [r9+8]
    jne failure
    add r8, 16
    add r9, 16
    dec rcx
    jnz .Lmatch_loop
    mov rcx, [rdi+NAME_USED]
    cmp rcx, [rbp+NAME_USED]
    jne failure
    mov rsi, [rdi+NAME_BASE]
    mov rdi, [rbp+NAME_BASE]
    repe cmpsb
    jne failure
.Lmatch_done:
    ret
.endif

align_queries:
    mov qword ptr [rip+db_residues], 0
.ifdef DUAL
    lea rbp, [rip+qaa]
    call read_window
    lea rdi, [rip+qdb]
    call match_windows
.else
    lea rax, [rip+masked_letters]
    mov [rip+tdb+LETTER_MAP], rax
.endif
    ret

finish_queries:
.ifdef DUAL
    lea rbp, [rip+qaa]
    call read_window
    test rax, rax
    jnz failure
.endif
    jmp success

align_output:
    sub rsp, 8
    mov rax, [rip+target_start]
    mov [rip+targets], rax
    mov qword ptr [rip+target_start], 0
    mov qword ptr [rip+gapped_stage], 1
    lea rbp, [rip+tdb]
    call rewind_stream
.ifdef DUAL
    lea rbp, [rip+taa]
    call rewind_stream
.else
    lea rax, [rip+letters]
    mov [rip+tdb+LETTER_MAP], rax
.endif
    # Build profiles once per batch. Slots hold primary, secondary,
    # combined bias and allocation size. Disabled rows need no profile.
    xor ebx, ebx
    lea r12, [rip+profiles]
    mov r13, [rip+qdb+DB_ROWS]
.Lbuild_profile:
    mov qword ptr [r12], 0
    lea rax, [rip+counts]
    cmp qword ptr [rax+rbx*8], 0
    je .Lbuilt
    mov r14, [r13+8]
.ifdef DUAL
.ifdef STOCK_FOLD
    imul rsi,r14,89
    add rsi,24                     # bias, two binary64 E-value coefficients
.else
    imul rsi, r14, 44
.endif
.else
    imul rsi, r14, 22
    cmp r14, 32
    jb .Lprofile_size
    lea rax, [r14+31]
    and rax, -32
    imul rax, rax, 21
    add rsi, rax
.Lprofile_size:
.endif
    mov [r12+24], rsi
    call alloc
    mov [r12], rax
    mov rdi, rax
    mov rsi, [r13]
    mov rdx, r14
.ifdef DUAL
    call gapped_ss_profile
    mov [r12+16], eax
    imul rdi, r14, 22
    add rdi, [r12]
    mov [r12+8], rdi
    mov rsi, rbx
    shl rsi, 4
    add rsi, [rip+qaa+DB_ROWS]
    mov rsi, [rsi]
    mov rdx, r14
    call gapped_aa_profile
    add eax, [r12+16]
.else
    call gapped_aa_profile
.endif
    mov [r12+16], rax
.ifdef STOCK_FOLD
    call stock_prepare
.endif
.ifndef DUAL
    cmp r14, 32
    jb .Lbuilt
    imul rdi, r14, 22
    mov rsi, [r12]
    add rdi, rsi
    mov rdx, r14
    call screen_profile
.endif
.Lbuilt:
    add r12, 32
    add r13, 16
    inc rbx
    cmp rbx, [rip+batch_len]
    jb .Lbuild_profile
.Lget_window:
    lea rbp, [rip+tdb]
    call read_window
.ifdef DUAL
    lea rbp, [rip+taa]
    call read_window
    lea rdi, [rip+tdb]
    call match_windows
.endif
    cmp qword ptr [rip+tdb+DB_N], 0
    je .Lfinish_batch
    mov r10, [rip+tasks]
    xor r11d, r11d
    xor edx, edx
    xor ebx, ebx
    lea r8, [rip+counts]
    mov r9, [rip+winners]
.Lmake_list:
    xor ecx, ecx
.Ltask_loop:
    cmp rcx, [r8+rbx*8]
    jae .Lnext_task_q
    lea rax, [rdx+rcx]
    mov esi, [r9+rax*8]
.ifdef SHUFFLE_DB
    rol esi, 5
.endif
    sub rsi, [rip+target_start]
    cmp rsi, [rip+tdb+DB_N]
    jae .Lskip_task
    mov [r10], rax
    mov [r10+8], rbx
    add r10, 16
    inc r11
.Lskip_task:
    inc rcx
    jmp .Ltask_loop
.Lnext_task_q:
    add rdx, [rip+limit]
    inc rbx
    cmp rbx, [rip+batch_len]
    jb .Lmake_list
    test r11, r11
    jz .Lskip_pool
    mov [rip+ntasks], r11
    sub rsp, 8
    mark 3,sub
    call run_pool
    mark 3,add
    add rsp, 8
.Lskip_pool:
    mov rax, [rip+tdb+DB_N]
    add [rip+target_start], rax
    jmp .Lget_window
.Lfinish_batch:
    mov rax, [rip+targets]
    cmp [rip+target_start], rax
    jne failure
    mov qword ptr [rip+gapped_stage], 0
    xor ebx, ebx
    lea r12, [rip+profiles]
.Lreport_batch:
    mov rdi, [r12]
    test rdi, rdi
    jz .Lno_profile
    mov rsi, [r12+24]
    call release
    mov rdi, rbx
    mark 4,sub
    call report_query
    mark 4,add
.Lno_profile:
    add r12, 32
    inc rbx
    cmp rbx, [rip+batch_len]
    jb .Lreport_batch
    add rsp, 8
    ret

release:
    mov eax, 11
    syscall
    test rax, rax
    jne failure
    ret

# One thread exclusively owns each retained pair. Reuse its direction
# matrix, row scratch and CIGAR until this window ends. Larger pairs
# still work but release their mapping before taking the next ticket.
.ifndef REUSE_LIMIT
.equ REUSE_LIMIT, 4194304
.endif
align_worker:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 152
    mov qword ptr [rsp+88], 0
    mov qword ptr [rsp+128], 0
.Ltake_pair:
    cmp qword ptr [rsp+128], REUSE_LIMIT
    jbe .Lready_pair
    mov rdi, [rsp+88]
    mov rsi, [rsp+128]
    call release
    mov qword ptr [rsp+88], 0
    mov qword ptr [rsp+128], 0
.Lready_pair:
    mov eax, 1
    lock xadd [rip+ticket], rax
    cmp rax, [rip+ntasks]
    jae .Lpairs_done
    shl rax, 4
    add rax, [rip+tasks]
    mov rbx, [rax]
    mov r12, [rax+8]
    imul rbp, rbx, HIT
    add rbp, [rip+hit_table]
    mov rax, [rip+winners]
    mov r13d, [rax+rbx*8]
.ifdef SHUFFLE_DB
    rol r13d, 5
.endif
    sub r13, [rip+target_start]
    mov r14, r12
    shl r14, 4
    mov r15, r13
    shl r15, 4
    mov rax, [rip+qdb+DB_ROWS]
    mov rdx, [rax+r14+8]
    mov [rsp], rdx
    mov rax, [rip+tdb+DB_ROWS]
    mov rsi, [rax+r15+8]
    mov [rsp+8], rsi
    mov [rbp+TLEN], rsi
    mov rdi, [rax+r15]
    mov [rsp+24], rdi
    lea rax, [rip+profiles]
    shl r12, 5
    add rax, r12
    mov rcx, [rax]
    mov [rsp+16], rcx
    mov rcx, [rax+16]
    mov [rsp+64], rcx
.ifdef DUAL
    mov rcx, [rax+8]
    mov [rsp+48], rcx
    mov rax, [rip+taa+DB_ROWS]
    mov rdi, [rax+r15]
    mov [rsp+56], rdi
    mov rax, [rip+qaa+DB_ROWS]
.ifdef STOCK_FOLD
    mov qword ptr [rsp+72],10
    mov qword ptr [rsp+80],1
.else
    mov qword ptr [rsp+72], 20
    mov qword ptr [rsp+80], 2
.endif
    mov qword ptr [rsp+120], 1
.else
    mov qword ptr [rsp+48], 0
    mov qword ptr [rsp+56], 0
    mov rax, [rip+qdb+DB_ROWS]
    mov qword ptr [rsp+72], 11
    mov qword ptr [rsp+80], 1
    mov qword ptr [rsp+120], 0
.endif
    mov rcx, [rax+r14]
    mov [rsp+32], rcx
    mov [rsp+40], rdi
    # Lengths are validated positive int32 values by read_window.
    # trace.s needs q*t + 8*(q+1) + q+t bytes. The last q+t bytes
    # are used to unroll the path. Keep the output CIGAR beyond them.
    mov rax, rsi
    imul rax, rdx
    lea rax, [rax+rdx*8+8]
    add rsi, rdx
    add rax, rsi
.ifdef STOCK_FOLD
    # Keep both block-frontier arrays after the path and before CIGAR
    # storage. The reverse dimensions never exceed the forward ones.
    lea rcx,[rsi+16]
    shl rcx,4
    add rax,rcx
.endif
    mov [rsp+96], rax
    lea rsi, [rsi*2+1]
    mov [rsp+112], rsi
    lea r14, [rax+rsi]
.ifdef ARENA
    # Reserve private reverse storage after the worst-case forward
    # CIGAR. Never alias it with directions or the current path.
    mov [rsp+144], r14
.ifdef DUAL
    imul rax, [rsp], 43
    add r14, rax
    mov rax, [rsp+8]
    lea r14, [r14+rax*2]
.else
    imul rax, [rsp], 22
    add r14, rax
    add r14, [rsp+8]
.endif
.endif
    cmp r14, [rsp+128]
    jbe .Ltrace_space
    mov rsi, [rsp+128]
    test rsi, rsi
    jz .Ltrace_new
    mov rdi, [rsp+88]
    call release
.Ltrace_new:
    # Round up to a power of two for reuse, exact size above the cap.
    mov rsi, r14
    cmp r14, REUSE_LIMIT
    ja .Ltrace_map
    lea rax, [r14-1]
    bsr rcx, rax
    mov esi, 2
    shl rsi, cl
.Ltrace_map:
    mov [rsp+128], rsi
    call alloc
    mov [rsp+88], rax
.Ltrace_space:
    mov rax, [rsp+88]
.ifdef ARENA
    add [rsp+144], rax
.endif
    add rax, [rsp+96]
    mov [rsp+104], rax
.ifndef DUAL
    # The trace mapping always includes 8*(q+1) row bytes, enough for
    # two padded q-byte vectors for q >= 32. Reuse it for score-only DP.
    mov rsi, [rsp]
    cmp rsi, 32
    jb .Lneed_trace
    imul rsi, rsi, 22
    add rsi, [rsp+16]
    mov rdi, rsp
    call screen_peak
    add eax, [rsp+64]
    cmp eax, 255
    jae .Lneed_trace
    sub eax, [rsp+64]
    jz .Ldrop
    mov esi, eax
    xor edi, edi
    mov rdx, [rsp]
    mov rcx, [rsp+8]
    mov r8, [rip+db_residues]
.ifdef EARLY
    call asm_screen_stats
.else
    lea r9, [rbp+EVTXT]
    call asm_hit_stats
.endif
    mov rdx, 0x8000000000000000
    cmp rax, rdx
    je failure
    comisd xmm0, qword ptr [rip+eval_limit]
    jp failure
    ja .Ldrop
.Lneed_trace:
.endif
    mov rax, [rip+tdb+NAME_TABLE]
    mov r12, [rax+r13*8]
    mov r15, [rip+tdb+NAME_USED]
    inc r13
    cmp r13, [rip+tdb+DB_N]
    jae .Llast_name
    mov r15, [rax+r13*8]
.Llast_name:
    sub r15, r12
    add r12, [rip+tdb+NAME_BASE]
    mov rdi, rsp
    mov rsi, rbp
.ifdef STOCK_FOLD
    .if ENDPOINT
    xor edx, edx
    call asm_sw_end
    .else
    call asm_sw_trace
    .endif
.else
    .ifdef DUAL
    call asm_sw_trace
    .else
    .if ENDPOINT == 2
    xor edx, edx
    call asm_sw_end
    .else
    call asm_sw_trace
    .endif
    .endif
.endif
    test eax, eax
    jnz failure
    mov rsi, [rbp]
    test rsi, rsi
    jz .Ldrop
.ifdef STOCK_FOLD
    mov rdi,rsp
    mov rsi,rbp
    call stock_compare
.else
    mov rdx, [rsp]
    mov rcx, [rsp+8]
    lea r9, [rbp+EVTXT]
.ifdef DUAL
    mov edi, 1
    mov r8, [rip+targets]
.else
    xor edi, edi
    mov r8, [rip+db_residues]
.endif
    call asm_hit_stats
.endif
    mov rdx, 0x8000000000000000
    cmp rax, rdx
    je failure
    comisd xmm0, qword ptr [rip+eval_limit]
    jp failure
    ja .Ldrop
    mov [rbp+BITS], rax
    movsd qword ptr [rbp+EVAL], xmm0
.ifdef SHUFFLE_DB
    mov rdi,rsp
    mov rsi,rbp
    call replay_start
    .equ ROUND_ID,1
.endif
.ifdef DUAL
    mov rdi,rsp
    mov rsi,rbp
    call fold_replay
.ifdef STOCK_FOLD
    .equ ROUND_ID,1
.endif
.endif
.ifdef ROUND_ID
    # Match the MMseqs alignment database round trip. It truncates
    # seq_id to three decimal places, then convertalis recovers nident.
    mov rax, [rbp+48]
    mov rcx, [rbp+40]
    cmp rax, rcx
    je .Lsave_hit
    cvtsi2ss xmm1, rax
    cvtsi2ss xmm2, rcx
    divss xmm1, xmm2
    mulss xmm1, dword ptr [rip+thousand]
    cvttss2si edx, xmm1
    cvtsi2ss xmm1, edx
    divss xmm1, dword ptr [rip+thousand]
    mulss xmm1, xmm2
    cvtss2sd xmm1, xmm1
    addsd xmm1, qword ptr [rip+dhalf]
    cvttsd2si rdx, xmm1
    mov [rbp+48], rdx
    sub rax, rdx
    add [rbp+56], rax
.endif
.Lsave_hit:
    # Only accepted rows survive the worker. Store [CIGAR NUL][ID NUL].
    mov r14, [rbp+72]
    inc r14
    cmp r14, [rsp+112]
    ja failure
    mov rsi, r14
    add rsi, r15
    jc failure
.ifdef ARENA
    # Most short CIGARs and IDs fit directly in the retained hit.
    cmp rsi, HIT-192
    ja .Llarge_hit
    mov qword ptr [rbp+SIZE], 0
    lea rax, [rbp+192]
    jmp .Lhit_ready
.Llarge_hit:
.endif
    mov [rbp+SIZE], rsi
    call alloc
.Lhit_ready:
    mov [rbp+STORAGE], rax
    mov rdi, rax
    mov rsi, [rsp+104]
    mov rcx, r14
    rep movsb
    mov rsi, r12
    mov rcx, r15
    rep movsb
    jmp .Ltake_pair
.Ldrop:
    mov qword ptr [rbp+STORAGE], 0
    jmp .Ltake_pair
.Lpairs_done:
    mov rsi, [rsp+128]
    test rsi, rsi
    jz .Lexit_worker
    mov rdi, [rsp+88]
    call release
.Lexit_worker:
    add rsp, 152
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# Sort at most K slot indices for one query. Compare unrounded E-values
# first, descending bit scores next. FastBio MMseqs also uses target length.
report_query:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    mov r12, rdi
    mov r13, rdi
    imul r13, [rip+limit]
    lea rax, [rip+counts]
    mov r14, [rax+r12*8]
    add r14, r13
    mov r15, [rip+sorted_pairs]
    xor ebx, ebx
    mov r8, [rip+hit_table]
    mov r9, [rip+winners]
.Lsort_pair:
    cmp r13, r14
    jae .Lsorted
    imul rdx, r13, HIT
    add rdx, r8
    cmp qword ptr [rdx+STORAGE], 0
    je .Lunsaved
    mov rcx, rbx
    movsd xmm1, qword ptr [rdx+EVAL]
.Linsert:
    test rcx, rcx
    jz .Lplace_pair
    mov rsi, [r15+rcx*8-8]
    imul rdi, rsi, HIT
    add rdi, r8
    comisd xmm1, qword ptr [rdi+EVAL]
    jb .Lshift_pair
    ja .Lplace_pair
    mov rax, [rdx+BITS]
    cmp rax, [rdi+BITS]
    jg .Lshift_pair
    jl .Lplace_pair
.ifdef ROUND_ID
    mov rax, [rdx+TLEN]
    cmp rax, [rdi+TLEN]
    jb .Lshift_pair
    ja .Lplace_pair
.endif
    mov eax, [r9+r13*8]
    cmp eax, [r9+rsi*8]
    jae .Lplace_pair
.Lshift_pair:
    mov [r15+rcx*8], rsi
    dec rcx
    jmp .Linsert
.Lplace_pair:
    mov [r15+rcx*8], r13
    inc rbx
.Lunsaved:
    inc r13
    jmp .Lsort_pair
.Lsorted:
    mov rax, [rip+qdb+NAME_TABLE]
    mov r12, [rax+r12*8]
    add r12, [rip+qdb+NAME_BASE]
.ifdef SHUFFLE_DB
    mov rsi, r12
    call parse_tag
    mov r12, rsi
.endif
    xor r13d, r13d
    lea rdi, [rip+outbuf]
.Lreport_row:
    cmp r13, rbx
    jae .Lreported
    imul rbp, [r15+r13*8], HIT
    add rbp, [rip+hit_table]
    mov rsi, r12
    call print_text
    mov al, 9
    stosb
    mov rsi, [rbp+72]
    inc rsi
    add rsi, [rbp+STORAGE]
.ifdef SHUFFLE_DB
    call parse_tag
.endif
    call print_text
    lea rax, [rip+outbuf+65280]
    cmp rdi, rax
    jb .Lroom
    call flush
.Lroom:
    # nident, alnlen, mismatch, gapopen, qstart, qend, tstart, tend
.irp off,48,40,56,64,8,16,24,32
    mov al, 9
    stosb
    mov rax, [rbp+\off]
    call decimal
.endr
    mov al, 9
    stosb
    lea rsi, [rbp+EVTXT]
    call print_text
    mov al, 9
    stosb
    mov rax, [rbp+BITS]
    test rax, rax
    jns .Lpositive
    mov byte ptr [rdi], '-'
    inc rdi
    neg rax
.Lpositive:
    call decimal
    mov al, 9
    stosb
    mov rsi, [rbp+STORAGE]
    call print_text
    mov al, 10
    stosb
    mov r14, rdi
    mov rdi, [rbp+STORAGE]
    mov rsi, [rbp+SIZE]
.ifdef ARENA
    test rsi, rsi
    jz .Lhit_released
.endif
    call release
.Lhit_released:
    mov rdi, r14
    inc r13
    jmp .Lreport_row
.Lreported:
    call flush
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

# Always leave one byte free for the delimiter, even for long CIGARs.
print_text:
    lea rdx, [rip+outbuf+65535]
.Ltext_loop:
    cmp rdi, rdx
    jb .Ltext_ready
    push rsi
    call flush
    pop rsi
    jmp print_text
.Ltext_ready:
    lodsb
    test al, al
    jz .Lend_text
    stosb
    jmp .Ltext_loop
.Lend_text:
    ret

.ifndef DUAL
.include "replay.inc"
.endif

.ifdef DUAL
.include "stock_reverse.inc"
.endif

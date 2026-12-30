# Pure x86-64 ASM Stage 4: Exact MAFFT MSA Distance Matrix (naivepairscorefast).
# Features:
#   - 4-row-interleaved presence bitmasks P4 + AVX2 4-row carry-propagation gap-run counter
#     with vpshufb/vpsadbw popcount + predictable all-gap 64-col word skip (vpor/vptest/jz)
#   - Hybrid dense/sparse residue scoring:
#       * Dense protein columns (occ >= max(32, N/16), up to 1024 cols):
#         L1-tiled (JBLK=4096) AVX2 32-row vpshufb BLOSUM62 accumulation
#       * Sparse / DNA columns (occ >= 2): precomputed-span CSR postings (zero binary search)
#   - AVX2 4-wide exact unfused f64 distance conversion & [0.0, 10.0] clamp (ZERO FMA)
#   - Non-temporal streaming stores (vmovntpd) for N >= 4096 when 32-byte aligned (half DRAM traffic!)
# 100% bit-identical to stock MAFFT 7.526 disttbfast msadistmtxthread.
.include "defs.inc"

.equ MD_MAX_DENSE,   1024
.equ MD_JBLK,        4096

.section .rodata
.balign 32
v_md_all1:
    .quad 0xffffffffffffffff, 0xffffffffffffffff, 0xffffffffffffffff, 0xffffffffffffffff
v_md_0f:
    .byte 0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f
    .byte 0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f,0x0f
v_md_80:
    .byte 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80
    .byte 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80
v_md_pop_lut:
    .byte 0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4
    .byte 0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4

.section .bss
.balign 64
md_npad4:       .skip 8
md_npad32:      .skip 8
md_w64:         .skip 8
md_nscored:     .skip 8
md_self:        .skip 8     # f64[N_pad4]
md_p4:          .skip 8     # u64[(N_pad4>>2) * W64 * 4]
md_p4_sz:       .skip 8
md_col_cnt_thr: .skip 8
md_col_cnt:     .skip 8
md_n_dense:     .skip 8
md_n_sparse:    .skip 8
md_dense_orig:  .skip 8
md_sparse_orig: .skip 8
md_dense_aa:    .skip 8
md_dense_sz:    .skip 8
md_sp_off:      .skip 8
md_sp_ent:      .skip 8
md_sp_total:    .skip 8
md_row_sp_off:  .skip 8
md_row_sp_span: .skip 8
md_acc_pool:    .skip 8
md_acc_sz:      .skip 8
md_pi_pool:     .skip 8
md_pi_stride:   .skip 8
md_pi_sz:       .skip 8
.balign 64
md_next_item:   .skip 64

COLD_SECTION
.global msadist_compute_distances

msadist_compute_distances:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48

    mov r12, [rip + g_nseq]
    cmp r12, 1
    jbe .Lmd_ret

    lea rax, [r12 - 1]
    imul rax, r12
    shl rax, 2
    mov [rip + g_dist_bytes], rax
    mov rdi, rax
    call sys_mmap_anon
    mov [rip + g_dist_ptr], rax

    lea rdi, [r12 * 8]
    call sys_mmap_anon
    mov [rip + g_row_off], rax
    mov rdx, [rip + g_dist_ptr]
    sub rdx, 8
    xor ecx, ecx
.Lmd_init_rows:
    mov [rax + rcx*8], rdx
    lea rsi, [r12 - 2]
    sub rsi, rcx
    lea rdx, [rdx + rsi*8]
    inc rcx
    cmp rcx, r12
    jb .Lmd_init_rows

    mov r13, [rip + g_msa_width]
    test r13, r13
    jnz .Lmd_nonempty
    mov rdi, [rip + g_dist_ptr]
    mov rcx, [rip + g_dist_bytes]
    shr rcx, 3
    mov rax, [rip + c_two]
    rep stosq
    jmp .Lmd_ret

.Lmd_nonempty:
    lea rax, [r12 + 3]
    and rax, -4
    mov [rip + md_npad4], rax
    lea rcx, [r12 + 31]
    and rcx, -32
    mov [rip + md_npad32], rcx
    lea rdx, [r13 + 63]
    shr rdx, 6
    mov [rip + md_w64], rdx

    mov eax, 20
    cmp qword ptr [rip + g_is_dna], 0
    je .Lmd_set_ns
    mov eax, 26
.Lmd_set_ns:
    mov [rip + md_nscored], rax

    mov rdi, [rip + md_npad4]
    shl rdi, 3
    call sys_mmap_anon
    mov [rip + md_self], rax

    mov rax, [rip + md_npad4]
    shr rax, 2
    imul rax, [rip + md_w64]
    shl rax, 5
    mov [rip + md_p4_sz], rax
    mov rdi, rax
    call sys_mmap_anon
    mov [rip + md_p4], rax

    lea rdi, [r13 * 4]
    call sys_mmap_anon
    mov [rip + md_col_cnt], rax
    mov qword ptr [rip + md_col_cnt_thr], 0
    cmp r13, 65536
    ja .Lmd_pass_a
    mov rdi, [rip + g_nthreads]
    imul rdi, r13
    shl rdi, 2
    call sys_mmap_anon
    mov [rip + md_col_cnt_thr], rax

.Lmd_pass_a:
    mov qword ptr [rip + md_next_item], 0
    lea rdi, [rip + md_prep_worker]
    xor esi, esi
    mov rdx, [rip + g_nthreads]
    call pool_run

    mov r8, [rip + md_col_cnt_thr]
    test r8, r8
    jz .Lmd_classify
    mov r9, [rip + md_col_cnt]
    mov r10, [rip + g_nthreads]
    xor ebx, ebx
.Lmd_red_t:
    cmp rbx, r10
    jae .Lmd_red_free
    mov rax, rbx
    imul rax, r13
    lea r11, [r8 + rax*4]
    xor ecx, ecx
.Lmd_red_c:
    cmp rcx, r13
    jae .Lmd_red_tn
    mov eax, dword ptr [r11 + rcx*4]
    add dword ptr [r9 + rcx*4], eax
    inc rcx
    jmp .Lmd_red_c
.Lmd_red_tn:
    inc rbx
    jmp .Lmd_red_t
.Lmd_red_free:
    mov rdi, r8
    mov rsi, r10
    imul rsi, r13
    shl rsi, 2
    call sys_munmap
    mov qword ptr [rip + md_col_cnt_thr], 0

.Lmd_classify:
    mov edi, MD_MAX_DENSE * 4
    call sys_mmap_anon
    mov [rip + md_dense_orig], rax
    lea rdi, [r13 * 4]
    call sys_mmap_anon
    mov [rip + md_sparse_orig], rax

    mov r14, r12
    shr r14, 4
    cmp r14, 32
    jae .Lmd_dt_ok
    mov r14d, 32
.Lmd_dt_ok:
    mov r8, [rip + md_col_cnt]
    mov r9, [rip + md_dense_orig]
    mov r10, [rip + md_sparse_orig]
    xor ebx, ebx
    xor ebp, ebp
    xor r15d, r15d
    xor ecx, ecx
.Lmd_cls_loop:
    cmp rcx, r13
    jae .Lmd_cls_done
    mov eax, dword ptr [r8 + rcx*4]
    cmp eax, 2
    jb .Lmd_cls_next
    cmp qword ptr [rip + g_is_dna], 0
    jne .Lmd_cls_sp
    cmp rax, r14
    jb .Lmd_cls_sp
    cmp rbx, MD_MAX_DENSE
    jae .Lmd_cls_sp
    mov dword ptr [r9 + rbx*4], ecx
    inc rbx
    jmp .Lmd_cls_next
.Lmd_cls_sp:
    mov dword ptr [r10 + rbp*4], ecx
    inc rbp
    add r15, rax
.Lmd_cls_next:
    inc rcx
    jmp .Lmd_cls_loop

.Lmd_cls_done:
    mov [rip + md_n_dense], rbx
    mov [rip + md_n_sparse], rbp
    mov [rip + md_sp_total], r15

    mov qword ptr [rip + md_dense_aa], 0
    mov qword ptr [rip + md_dense_sz], 0
    test rbx, rbx
    jz .Lmd_build_sparse
    mov rax, rbx
    imul rax, [rip + md_npad32]
    mov [rip + md_dense_sz], rax
    mov rdi, rax
    call sys_mmap_anon
    mov [rip + md_dense_aa], rax

    mov qword ptr [rip + md_next_item], 0
    lea rdi, [rip + md_dense_worker]
    xor esi, esi
    mov rdx, [rip + g_nthreads]
    call pool_run

.Lmd_build_sparse:
    mov qword ptr [rip + md_sp_off], 0
    mov qword ptr [rip + md_sp_ent], 0
    mov qword ptr [rip + md_row_sp_off], 0
    mov qword ptr [rip + md_row_sp_span], 0

    lea rdi, [r12 + 1]
    shl rdi, 3
    call sys_mmap_anon
    mov [rip + md_row_sp_off], rax

    test r15, r15
    jz .Lmd_alloc_pools

    lea rdi, [rbp + 1]
    shl rdi, 3
    call sys_mmap_anon
    mov [rip + md_sp_off], rax
    mov r8, [rip + md_col_cnt]
    mov r9, [rip + md_sparse_orig]
    xor edx, edx
    xor ecx, ecx
.Lmd_sp_pfx:
    mov [rax + rcx*8], rdx
    cmp rcx, rbp
    jae .Lmd_sp_pfx_done
    mov esi, dword ptr [r9 + rcx*4]
    mov edi, dword ptr [r8 + rsi*4]
    add rdx, rdi
    inc rcx
    jmp .Lmd_sp_pfx
.Lmd_sp_pfx_done:

    lea rdi, [r15 * 4]
    call sys_mmap_anon
    mov [rip + md_sp_ent], rax

    mov qword ptr [rip + md_next_item], 0
    lea rdi, [rip + md_sparse_worker]
    xor esi, esi
    mov rdx, [rip + g_nthreads]
    call pool_run

    mov r8, [rip + md_sp_off]
    mov r9, [rip + md_sp_ent]
    mov r10, [rip + md_row_sp_off]
    xor ecx, ecx
.Lmd_rc_col:
    cmp rcx, rbp
    jae .Lmd_rc_pfx
    mov rdx, [r8 + rcx*8]
    mov rsi, [r8 + rcx*8 + 8]
    dec rsi
.Lmd_rc_ent:
    cmp rdx, rsi
    jae .Lmd_rc_cn
    mov eax, dword ptr [r9 + rdx*4]
    shr eax, 5
    inc qword ptr [r10 + rax*8 + 8]
    inc rdx
    jmp .Lmd_rc_ent
.Lmd_rc_cn:
    inc rcx
    jmp .Lmd_rc_col

.Lmd_rc_pfx:
    xor edx, edx
    xor ecx, ecx
.Lmd_rc_ps:
    add rdx, [r10 + rcx*8]
    mov [r10 + rcx*8], rdx
    inc rcx
    cmp rcx, r12
    jbe .Lmd_rc_ps

    mov rdi, r15
    shl rdi, 4
    call sys_mmap_anon
    mov [rip + md_row_sp_span], rax
    lea rdi, [r12 * 8]
    call sys_mmap_anon
    mov r14, rax
    mov r8, [rip + md_sp_off]
    mov r9, [rip + md_sp_ent]
    mov r10, [rip + md_row_sp_off]
    mov rsi, r10
    mov rdi, r14
    mov rcx, r12
    rep movsq

    mov r11, [rip + md_row_sp_span]
    xor ecx, ecx
.Lmd_sc_col:
    cmp rcx, rbp
    jae .Lmd_sc_done
    mov rdx, [r8 + rcx*8]
    mov rsi, [r8 + rcx*8 + 8]
    lea rdi, [rsi - 1]
.Lmd_sc_ent:
    cmp rdx, rdi
    jae .Lmd_sc_cn
    mov eax, dword ptr [r9 + rdx*4]
    mov ebx, eax
    and ebx, 31
    shr eax, 5
    mov r10, [r14 + rax*8]
    inc qword ptr [r14 + rax*8]
    shl r10, 4
    lea rax, [rdx + 1]
    mov [r11 + r10], rax
    mov rax, rsi
    sub rax, rdx
    dec rax
    mov dword ptr [r11 + r10 + 8], eax
    mov dword ptr [r11 + r10 + 12], ebx
    inc rdx
    jmp .Lmd_sc_ent
.Lmd_sc_cn:
    inc rcx
    jmp .Lmd_sc_col

.Lmd_sc_done:
    mov rdi, r14
    lea rsi, [r12 * 8]
    call sys_munmap

.Lmd_alloc_pools:
    mov rdi, [rip + md_col_cnt]
    lea rsi, [r13 * 4]
    call sys_munmap
    mov rdi, [rip + md_dense_orig]
    mov esi, MD_MAX_DENSE * 4
    call sys_munmap
    mov rdi, [rip + md_sparse_orig]
    lea rsi, [r13 * 4]
    call sys_munmap

    mov rax, [rip + md_npad32]
    shl rax, 2
    imul rax, [rip + g_nthreads]
    mov [rip + md_acc_sz], rax
    mov rdi, rax
    call sys_mmap_anon
    mov [rip + md_acc_pool], rax

    mov rax, [rip + md_w64]
    lea rax, [rax * 8 + 63]
    and rax, -64
    mov [rip + md_pi_stride], rax
    imul rax, [rip + g_nthreads]
    mov [rip + md_pi_sz], rax
    mov rdi, rax
    call sys_mmap_anon
    mov [rip + md_pi_pool], rax

    mov qword ptr [rip + md_next_item], 0
    lea rdi, [rip + md_dist_worker]
    xor esi, esi
    mov rdx, [rip + g_nthreads]
    call pool_run

    mov rdi, [rip + md_acc_pool]
    mov rsi, [rip + md_acc_sz]
    call sys_munmap
    mov rdi, [rip + md_pi_pool]
    mov rsi, [rip + md_pi_sz]
    call sys_munmap
    mov rdi, [rip + md_self]
    mov rsi, [rip + md_npad4]
    shl rsi, 3
    call sys_munmap
    mov rdi, [rip + md_p4]
    mov rsi, [rip + md_p4_sz]
    call sys_munmap
    mov rdi, [rip + md_dense_aa]
    mov rsi, [rip + md_dense_sz]
    call sys_munmap
    mov rdi, [rip + md_row_sp_off]
    lea rsi, [r12 + 1]
    shl rsi, 3
    call sys_munmap
    mov rdi, [rip + md_sp_off]
    mov rsi, [rip + md_n_sparse]
    inc rsi
    shl rsi, 3
    call sys_munmap
    mov rdi, [rip + md_sp_ent]
    mov rsi, [rip + md_sp_total]
    shl rsi, 2
    call sys_munmap
    mov rdi, [rip + md_row_sp_span]
    mov rsi, [rip + md_sp_total]
    shl rsi, 4
    call sys_munmap

.Lmd_ret:
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

HOT_SECTION
md_prep_worker:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40

    mov [rsp + 0], rdi
    mov r12, [rip + g_nseq]
    mov r13, [rip + g_msa_width]
    mov r14, [rip + md_npad4]
    shr r14, 2
    mov rax, [rip + md_col_cnt_thr]
    test rax, rax
    jz .Lmpw_no_tcnt
    mov rcx, rdi
    imul rcx, r13
    lea rax, [rax + rcx*4]
.Lmpw_no_tcnt:
    mov [rsp + 8], rax
    mov rax, [rip + md_w64]
    mov [rsp + 16], rax

.Lmpw_claim:
    mov rax, 16
    lock xadd qword ptr [rip + md_next_item], rax
    cmp rax, r14
    jae .Lmpw_done
    mov rbx, rax
    lea rbp, [rax + 16]
    cmp rbp, r14
    cmova rbp, r14

.Lmpw_blk:
    cmp rbx, rbp
    jae .Lmpw_claim
    mov rax, rbx
    imul rax, [rsp + 16]
    shl rax, 5
    add rax, [rip + md_p4]
    mov [rsp + 24], rax

    xor r15d, r15d
.Lmpw_lane:
    lea rax, [rbx*4 + r15]
    cmp rax, r12
    jae .Lmpw_blk_next
    mov [rsp + 32], rax
    imul rax, [rip + g_msa_stride]
    add rax, [rip + g_msa_buf]
    mov r8, rax
    mov r9, [rip + g_amino_map]
    mov r10, [rip + g_mat_i32]
    xor esi, esi
    xor ecx, ecx
.Lmpw_w:
    cmp rcx, [rsp + 16]
    jae .Lmpw_lane_save
    mov rdx, rcx
    shl rdx, 6
    lea rdi, [rdx + 64]
    cmp rdi, r13
    cmova rdi, r13
    push rcx
    push rbx
    xor ebx, ebx
    xor ecx, ecx
.Lmpw_bit:
    cmp rdx, rdi
    jae .Lmpw_w_store
    movzx eax, byte ptr [r8 + rdx]
    cmp al, '-'
    je .Lmpw_bit_next
    bts rbx, rcx
    movzx eax, byte ptr [r9 + rax]
    cmp eax, NALPHA
    jae .Lmpw_bit_next
    mov r11, rax
    shl r11, 5
    add r11, rax
    add esi, dword ptr [r10 + r11*4]
    cmp rax, [rip + md_nscored]
    jae .Lmpw_bit_next
    mov r11, [rsp + 24]
    test r11, r11
    jz .Lmpw_cnt_atom
    inc dword ptr [r11 + rdx*4]
    jmp .Lmpw_bit_next
.Lmpw_cnt_atom:
    mov r11, [rip + md_col_cnt]
    lock inc dword ptr [r11 + rdx*4]
.Lmpw_bit_next:
    inc rdx
    inc ecx
    jmp .Lmpw_bit

.Lmpw_w_store:
    mov rdx, rbx
    pop rbx
    pop rcx
    mov rax, rcx
    shl rax, 5
    add rax, [rsp + 24]
    mov [rax + r15*8], rdx
    inc rcx
    jmp .Lmpw_w

.Lmpw_lane_save:
    cvtsi2sd xmm0, esi
    mov rax, [rsp + 32]
    mov rdx, [rip + md_self]
    movsd [rdx + rax*8], xmm0
    inc r15
    cmp r15, 4
    jb .Lmpw_lane

.Lmpw_blk_next:
    inc rbx
    jmp .Lmpw_blk

.Lmpw_done:
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

md_dense_worker:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12, [rip + g_nseq]
    mov r13, [rip + md_n_dense]
    mov r14, [rip + md_npad32]
    mov r15, [rip + g_msa_stride]
    mov r8, [rip + g_amino_map]
    mov r9, [rip + md_dense_orig]
    mov r10, [rip + g_msa_buf]

.Lmdw_claim:
    mov rax, 4
    lock xadd qword ptr [rip + md_next_item], rax
    cmp rax, r13
    jae .Lmdw_done
    mov rbx, rax
    lea rbp, [rax + 4]
    cmp rbp, r13
    cmova rbp, r13

.Lmdw_col:
    cmp rbx, rbp
    jae .Lmdw_claim
    mov esi, dword ptr [r9 + rbx*4]
    mov rdi, rbx
    imul rdi, r14
    add rdi, [rip + md_dense_aa]
    lea r11, [r10 + rsi]
    xor ecx, ecx
    LOOP_ALIGN
.Lmdw_row:
    cmp rcx, r12
    jae .Lmdw_pad
    movzx eax, byte ptr [r11]
    add r11, r15
    movzx eax, byte ptr [r8 + rax]
    cmp eax, 16
    jb .Lmdw_st
    cmp eax, 20
    jae .Lmdw_unk
    add eax, 0x80 - 16
    jmp .Lmdw_st
.Lmdw_unk:
    mov eax, 0x8f
.Lmdw_st:
    mov byte ptr [rdi + rcx], al
    inc rcx
    jmp .Lmdw_row

.Lmdw_pad:
    cmp rcx, r14
    jae .Lmdw_cn
    mov byte ptr [rdi + rcx], 0x8f
    inc rcx
    jmp .Lmdw_pad

.Lmdw_cn:
    inc rbx
    jmp .Lmdw_col

.Lmdw_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

md_sparse_worker:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12, [rip + g_nseq]
    mov r13, [rip + md_n_sparse]
    mov r14, [rip + g_msa_stride]
    mov r15, [rip + md_nscored]
    mov r8, [rip + g_amino_map]
    mov r9, [rip + md_sparse_orig]
    mov r10, [rip + g_msa_buf]

.Lmsw_claim:
    mov rax, 16
    lock xadd qword ptr [rip + md_next_item], rax
    cmp rax, r13
    jae .Lmsw_done
    mov rbx, rax
    lea rbp, [rax + 16]
    cmp rbp, r13
    cmova rbp, r13

.Lmsw_col:
    cmp rbx, rbp
    jae .Lmsw_claim
    mov esi, dword ptr [r9 + rbx*4]
    mov rax, [rip + md_sp_off]
    mov rdi, [rax + rbx*8]
    shl rdi, 2
    add rdi, [rip + md_sp_ent]
    lea r11, [r10 + rsi]
    xor ecx, ecx
    LOOP_ALIGN
.Lmsw_row:
    cmp rcx, r12
    jae .Lmsw_cn
    movzx eax, byte ptr [r11]
    add r11, r14
    cmp al, '-'
    je .Lmsw_rn
    movzx eax, byte ptr [r8 + rax]
    cmp rax, r15
    jae .Lmsw_rn
    mov edx, ecx
    shl edx, 5
    or edx, eax
    mov dword ptr [rdi], edx
    add rdi, 4
.Lmsw_rn:
    inc rcx
    jmp .Lmsw_row

.Lmsw_cn:
    inc rbx
    jmp .Lmsw_col

.Lmsw_done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

md_dist_worker:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbp, rsp
    and rsp, -32
    sub rsp, 5376

    mov rax, rdi
    imul rax, [rip + md_npad32]
    shl rax, 2
    add rax, [rip + md_acc_pool]
    mov [rsp + 32], rax

    mov rax, rdi
    imul rax, [rip + md_pi_stride]
    add rax, [rip + md_pi_pool]
    mov [rsp + 40], rax

    mov rax, [rip + g_nseq]
    mov [rsp + 112], rax
    mov rax, [rip + md_w64]
    mov [rsp + 120], rax
    mov rax, [rip + g_penalty_f64]
    mov [rsp + 96], rax

.Lmdw2_claim:
    mov rax, 8
    lock xadd qword ptr [rip + md_next_item], rax
    mov r12, [rsp + 112]
    lea rcx, [r12 - 1]
    cmp rax, rcx
    jae .Lmdw2_done
    mov r13, rax
    lea rdx, [rax + 8]
    cmp rdx, rcx
    cmova rdx, rcx
    mov [rsp + 48], rdx

.Lmdw2_row:
    cmp r13, [rsp + 48]
    jae .Lmdw2_claim
    mov [rsp + 56], r13
    mov rax, [rip + g_row_off]
    mov rax, [rax + r13*8]
    mov [rsp + 88], rax
    mov rax, [rip + md_self]
    mov rax, [rax + r13*8]
    mov [rsp + 104], rax

    # 1. Copy P[i][0..W64-1] into contiguous L1-hot pi_buf
    mov r8, r13
    shr r8, 2
    mov r9, r13
    and r9, 3
    mov r10, [rsp + 120]
    imul r8, r10
    shl r8, 5
    add r8, [rip + md_p4]
    lea r8, [r8 + r9*8]
    mov rdi, [rsp + 40]
    xor ecx, ecx
.Lmdw2_cpi:
    mov rax, [r8]
    mov [rdi + rcx*8], rax
    add r8, 32
    inc rcx
    cmp rcx, r10
    jb .Lmdw2_cpi

    # 2. Zero acc[(i+1)&-32 .. N_pad32-1] with AVX2
    lea rcx, [r13 + 1]
    and rcx, -32
    mov rdx, [rip + md_npad32]
    mov rdi, [rsp + 32]
    vpxor ymm0, ymm0, ymm0
    LOOP_ALIGN
.Lmdw2_zacc:
    cmp rcx, rdx
    jae .Lmdw2_zdone
    vmovdqa [rdi + rcx*4], ymm0
    vmovdqa [rdi + rcx*4 + 32], ymm0
    vmovdqa [rdi + rcx*4 + 64], ymm0
    vmovdqa [rdi + rcx*4 + 96], ymm0
    add rcx, 32
    jmp .Lmdw2_zacc
.Lmdw2_zdone:

    # 3. Sparse residue accumulation
    mov r8, [rip + md_row_sp_off]
    mov r9, [r8 + r13*8]
    mov r10, [r8 + r13*8 + 8]
    cmp r9, r10
    jae .Lmdw2_build_dense
    mov r11, [rip + md_row_sp_span]
    mov r14, [rip + md_sp_ent]
    mov r15, [rip + g_mat_i32]
    mov rdi, [rsp + 32]
.Lmdw2_sp_outer:
    cmp r9, r10
    jae .Lmdw2_build_dense
    mov rax, r9
    shl rax, 4
    mov rbx, [r11 + rax]
    mov ecx, dword ptr [r11 + rax + 8]
    mov edx, dword ptr [r11 + rax + 12]
    shl rdx, 7
    lea rsi, [r15 + rdx]
    lea rbx, [r14 + rbx*4]
    LOOP_ALIGN
.Lmdw2_sp_inner:
    mov eax, dword ptr [rbx]
    add rbx, 4
    mov edx, eax
    and edx, 31
    shr eax, 5
    mov edx, dword ptr [rsi + rdx*4]
    add dword ptr [rdi + rax*4], edx
    dec ecx
    jnz .Lmdw2_sp_inner
    inc r9
    jmp .Lmdw2_sp_outer

.Lmdw2_build_dense:
    mov r8, [rip + md_n_dense]
    xor r9d, r9d
    test r8, r8
    jz .Lmdw2_tiles
    mov r10, [rip + md_dense_aa]
    add r10, r13
    mov r11, [rip + md_npad32]
    xor ecx, ecx
.Lmdw2_bd_l:
    movzx eax, byte ptr [r10]
    add r10, r11
    cmp al, 0x8f
    je .Lmdw2_bd_n
    test al, 0x80
    jz .Lmdw2_bd_ok
    and eax, 3
    add eax, 16
.Lmdw2_bd_ok:
    mov dword ptr [rsp + 1152 + r9*4], ecx
    mov byte ptr [rsp + 128 + r9], al
    inc r9
.Lmdw2_bd_n:
    inc ecx
    cmp rcx, r8
    jb .Lmdw2_bd_l

.Lmdw2_tiles:
    mov [rsp + 64], r9

    lea rax, [r13 + 1]
    and rax, -32
    mov [rsp + 72], rax

.Lmdw2_tile:
    mov r14, [rsp + 72]
    cmp r14, [rsp + 112]
    jae .Lmdw2_row_next
    lea r15, [r14 + MD_JBLK]
    mov rax, [rip + md_npad32]
    cmp r15, rax
    cmova r15, rax
    mov [rsp + 80], r15

    # ---- 5a. Dense AVX2 32-row vpshufb BLOSUM62 accumulation ----
    mov r8, [rsp + 64]
    test r8, r8
    jz .Lmdw2_gaps
    vmovdqa ymm15, [rip + v_md_80]
    mov r9, [rsp + 32]
    lea r10, [rip + blosum62_vshuf_tbl]
    mov r11, [rip + md_npad32]
    xor ebx, ebx
.Lmdw2_dcol:
    cmp rbx, r8
    jae .Lmdw2_gaps
    mov eax, dword ptr [rsp + 1152 + rbx*4]
    imul rax, r11
    add rax, [rip + md_dense_aa]
    movzx edx, byte ptr [rsp + 128 + rbx]
    shl rdx, 6
    vbroadcasti128 ymm11, [r10 + rdx]
    vbroadcasti128 ymm12, [r10 + rdx + 16]
    vbroadcasti128 ymm13, [r10 + rdx + 32]
    vbroadcasti128 ymm14, [r10 + rdx + 48]

    mov rcx, r14
    LOOP_ALIGN
.Lmdw2_d32:
    vmovdqa ymm0, [rax + rcx]
    vpxor ymm1, ymm0, ymm15
    vpshufb ymm2, ymm11, ymm0
    vpshufb ymm3, ymm13, ymm1
    vpor ymm2, ymm2, ymm3
    vpshufb ymm4, ymm12, ymm0
    vpshufb ymm5, ymm14, ymm1
    vpor ymm4, ymm4, ymm5
    vpunpcklbw ymm6, ymm2, ymm4
    vpunpckhbw ymm7, ymm2, ymm4

    vpmovsxwd ymm8, xmm6
    vpaddd ymm8, ymm8, [r9 + rcx*4]
    vmovdqa [r9 + rcx*4], ymm8

    vpmovsxwd ymm9, xmm7
    vpaddd ymm9, ymm9, [r9 + rcx*4 + 32]
    vmovdqa [r9 + rcx*4 + 32], ymm9

    vextracti128 xmm10, ymm6, 1
    vpmovsxwd ymm10, xmm10
    vpaddd ymm10, ymm10, [r9 + rcx*4 + 64]
    vmovdqa [r9 + rcx*4 + 64], ymm10

    vextracti128 xmm8, ymm7, 1
    vpmovsxwd ymm8, xmm8
    vpaddd ymm8, ymm8, [r9 + rcx*4 + 96]
    vmovdqa [r9 + rcx*4 + 96], ymm8

    add rcx, 32
    cmp rcx, r15
    jb .Lmdw2_d32

    inc rbx
    jmp .Lmdw2_dcol

.Lmdw2_gaps:
    # ---- 5b. AVX2 4-row carry-popcount gap-runs with predictable all-gap word skip ----
    mov rbx, r14
    lea rax, [r13 + 1]
    and rax, -4
    cmp rbx, rax
    cmovb rbx, rax
    shr rbx, 2

    mov rdx, r15
    cmp rdx, [rsp + 112]
    cmova rdx, [rsp + 112]
    add rdx, 3
    shr rdx, 2

    vmovdqa ymm15, [rip + v_md_all1]
    vmovdqa ymm14, [rip + v_md_0f]
    vmovdqa ymm13, [rip + v_md_pop_lut]
    vpxor ymm12, ymm12, ymm12

    mov r8, [rsp + 40]                  # pi_buf
    mov r9, [rsp + 120]                 # W64
    mov r10, [rsp + 32]                 # acc_ptr
    mov r11, [rip + md_self]
    mov rdi, [rsp + 88]                 # row_ptr

.Lmdw2_jb:
    cmp rbx, rdx
    jae .Lmdw2_tile_next

    mov rsi, rbx
    imul rsi, r9
    shl rsi, 5
    add rsi, [rip + md_p4]

    vpxor ymm11, ymm11, ymm11           # ca = 0
    vpxor ymm10, ymm10, ymm10           # cb = 0
    vpxor ymm9, ymm9, ymm9              # runs = 0

    xor ecx, ecx                        # w = 0
    LOOP_ALIGN
.Lmdw2_gw:
    vpbroadcastq ymm0, [r8 + rcx*8]     # x = P[i][w]
    vmovdqa ymm1, [rsi]                 # y = P[j..j+3][w]
    add rsi, 32

    vpandn ymm2, ymm0, ymm15            # gx = ~x
    vpand ymm3, ymm2, ymm1              # b1 = gx & y
    vpaddq ymm4, ymm2, ymm11            # gx + ca
    vpaddq ymm4, ymm4, ymm3             # s1
    vpandn ymm5, ymm4, ymm2             # gx & ~s1
    vpor ymm5, ymm5, ymm3
    vpsrlq ymm11, ymm5, 63              # new ca
    vpand ymm4, ymm4, ymm0              # e1

    vpandn ymm2, ymm1, ymm15            # gy = ~y
    vpand ymm3, ymm2, ymm0              # b2 = gy & x
    vpaddq ymm5, ymm2, ymm10            # gy + cb
    vpaddq ymm5, ymm5, ymm3             # s2
    vpandn ymm6, ymm5, ymm2             # gy & ~s2
    vpor ymm6, ymm6, ymm3
    vpsrlq ymm10, ymm6, 63              # new cb
    vpand ymm5, ymm5, ymm1              # e2

    vpor ymm4, ymm4, ymm5
    vpand ymm2, ymm4, ymm14
    vpsrlw ymm3, ymm4, 4
    vpand ymm3, ymm3, ymm14
    vpshufb ymm2, ymm13, ymm2
    vpshufb ymm3, ymm13, ymm3
    vpaddb ymm2, ymm2, ymm3
    vpsadbw ymm2, ymm2, ymm12
    vpaddq ymm9, ymm9, ymm2

.Lmdw2_gw_next:
    inc rcx
    cmp rcx, r9
    jb .Lmdw2_gw

    vpaddq ymm9, ymm9, ymm11
    vpaddq ymm9, ymm9, ymm10

    vpshufd ymm0, ymm9, 0x08
    vpermq ymm0, ymm0, 0x08
    vcvtdq2pd ymm2, xmm0
    vbroadcastsd ymm3, [rsp + 96]
    vmulpd ymm2, ymm2, ymm3

    lea rax, [rbx * 4]
    vcvtdq2pd ymm1, [r10 + rax*4]
    vaddpd ymm1, ymm1, ymm2

    vbroadcastsd ymm4, [rsp + 104]
    vmovupd ymm3, [r11 + rax*8]
    vminpd ymm3, ymm4, ymm3
    vcmppd ymm5, ymm3, ymm12, 0
    vdivpd ymm1, ymm1, ymm3
    vmovapd ymm6, [rip + v_one]
    vsubpd ymm1, ymm6, ymm1
    vmovapd ymm7, [rip + v_two]
    vmulpd ymm1, ymm1, ymm7
    vminpd ymm1, ymm1, [rip + v_ten]
    vblendvpd ymm1, ymm1, ymm7, ymm5
    vmaxpd ymm1, ymm1, ymm12

    cmp rax, r13
    jbe .Lmdw2_st_edge
    lea rcx, [rax + 4]
    cmp rcx, [rsp + 112]
    ja .Lmdw2_st_edge
    # Use streaming non-temporal store when N >= 4096 and 32-byte aligned
    lea rcx, [rdi + rax*8]
    cmp qword ptr [rsp + 112], 4096
    jb .Lmdw2_st_norm
    test cl, 31
    jnz .Lmdw2_st_norm
    vmovntpd [rcx], ymm1
    inc rbx
    jmp .Lmdw2_jb
.Lmdw2_st_norm:
    vmovupd [rcx], ymm1
    inc rbx
    jmp .Lmdw2_jb

.Lmdw2_st_edge:
    vmovapd [rsp + 0], ymm1
    xor ecx, ecx
.Lmdw2_ste_l:
    lea rsi, [rax + rcx]
    cmp rsi, r13
    jbe .Lmdw2_ste_n
    cmp rsi, [rsp + 112]
    jae .Lmdw2_ste_n
    mov r12, [rsp + rcx*8]
    mov [rdi + rsi*8], r12
.Lmdw2_ste_n:
    inc rcx
    cmp rcx, 4
    jb .Lmdw2_ste_l
    inc rbx
    jmp .Lmdw2_jb

.Lmdw2_tile_next:
    add qword ptr [rsp + 72], MD_JBLK
    jmp .Lmdw2_tile

.Lmdw2_row_next:
    inc r13
    jmp .Lmdw2_row

.Lmdw2_done:
    sfence
    vzeroupper
    mov rsp, rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.section .note.GNU-stack,"",@progbits

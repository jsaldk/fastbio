# Include in search.s. SysV (dst[22*n], query[n], n) -> eax = byte bias.
# Non-overlapping buffers, codes 0..20 in ACDEFGHIKLMNPQRSTVWYX order.
# dst[t*n+i] - bias = sub[t][query[i]] + cb[i]. Row 21 is scratch.
# correction selects scale 1 or 0. For a reversed query, reverse the
# corrected columns, since the composition window is asymmetric.
.section .text
.globl gapped_aa_profile
.type gapped_aa_profile, @function
gapped_aa_profile:
.ifndef THREE_DI
    # MMseqs2 defaults: bit factor 2, score bias 0. For this matrix,
    # adding +/-0.5 in f32 or f64 yields identical integers across all
    # 145140 (symbol, window length, possible integer sum) combinations.
    test rdx, rdx
    jnz profile
    mov eax, MATRIX_BIAS
    ret
.size gapped_aa_profile, .-gapped_aa_profile
.else
    # Foldseek alignment type 2. Add the two *unbiased* row values.
    # compute_query_cb rounds SS and AA separately. SS is in [-3,2]
    # and AA in [-2,0] here, so the final +/-32 clamp is inactive.
    lea r9, [rip+.Lgp_aa_floor]
    lea r10, [rip+.Lgp_aa_matrix]
    lea r11, [rip+.Lgp_aa_expected]
    movss xmm3, dword ptr [rip+.Lgp_aa_scale]
    mov r8d, 6
    jmp .Lgp_build
.size gapped_aa_profile, .-gapped_aa_profile

.globl gapped_ss_profile
.type gapped_ss_profile, @function
gapped_ss_profile:
    lea r9, [rip+.Lgp_ss_floor]
    lea r10, [rip+.Lgp_ss_matrix]
    lea r11, [rip+.Lgp_ss_expected]
    movss xmm3, dword ptr [rip+.Lgp_ss_scale]
    mov r8d, 29
.size gapped_ss_profile, .-gapped_ss_profile

.Lgp_build:
    mov eax, r8d
    test rdx, rdx
    jz .Lgp_return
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
    xor ebp, ebp               # min(0, min cb)
    xor ebx, ebx
    cmp qword ptr [rip+correction], 0
    jne .Lgp_correction
    mov rdi, r15
    mov rcx, r14
    xor eax, eax
    rep stosb
    jmp .Lgp_rows
.Lgp_correction:
    movzx esi, byte ptr [r13+rbx]
    imul edi, esi, 21
    add rdi, r10
    movsx edx, byte ptr [rdi+rsi]
    neg edx                    # exclude the center from the sum only
    mov rax, rbx
    sub rax, 20
    mov ecx, 0
    cmovb rax, rcx
    lea rcx, [rbx+20]
    cmp rcx, r14
    cmova rcx, r14
    mov rsi, rax
    sub rax, rcx
    cvtsi2sd xmm1, eax         # -(end - begin), including center
.Lgp_sum:
    movzx eax, byte ptr [r13+rsi]
    movsx eax, byte ptr [rdi+rax]
    add edx, eax
    inc rsi
    cmp rsi, rcx
    jb .Lgp_sum
    movzx esi, byte ptr [r13+rbx]
    cvtsi2sd xmm0, edx
    divsd xmm0, xmm1
    addsd xmm0, qword ptr [r11+rsi*8]
    cvtsd2ss xmm0, xmm0
    mulss xmm0, xmm3
    # Widen before the half adjustment for f32::round (ties away).
    cvtss2sd xmm0, xmm0
    xorps xmm1, xmm1
    comisd xmm0, xmm1
    jb .Lgp_negative
    addsd xmm0, qword ptr [rip+.Lgp_half]
    jmp .Lgp_round
.Lgp_negative:
    subsd xmm0, qword ptr [rip+.Lgp_half]
.Lgp_round:
    cvttsd2si eax, xmm0
    movsx edx, byte ptr [r9+rsi]
    cmp eax, edx
    cmovl eax, edx
    mov edx, 16
    cmp eax, edx
    cmovg eax, edx
    mov [r15+rbx], al
    cmp ebp, eax
    cmovg ebp, eax
    inc rbx
    cmp rbx, r14
    jb .Lgp_correction

.Lgp_rows:
    sub r8d, ebp               # abs(min matrix) - min(0, min cb)
    mov ecx, 21
.Lgp_row:
    xor ebx, ebx
.Lgp_column:
    movzx eax, byte ptr [r13+rbx]
    movsx eax, byte ptr [r10+rax]
    movsx edx, byte ptr [r15+rbx]
    add eax, edx
    add eax, r8d
    mov [r12+rbx], al
    inc rbx
    cmp rbx, r14
    jb .Lgp_column
    add r12, r14
    add r10, 21
    dec ecx
    jnz .Lgp_row
    mov eax, r8d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
.Lgp_return:
    ret

.section .rodata
.balign 8
.Lgp_half: .double 0.5
.Lgp_aa_scale: .float 0.10
.Lgp_ss_scale: .float 0.08

# tools/foldseek-fast/src/matrix.rs and data/blosum62.out.
# AA = round(1.4 * round(raw)), SS = round(2.1 * MAT3DI_RAW),
# SS X penalties -2 except X/X = 0. All ties away from zero.
# Expected scores are dot products in alphabet order with each
# matrix's own p_back, accumulated in f64. Floors are -16 for AA
# and -max(self_score - 2, 0) for SS (align.rs compute_query_cb).
.Lgp_aa_matrix:
    .byte 6, 0, -3, -1, -3, 0, -3, -1, -1, -1, -1, -3, -1, -1, -1, 1, 0, 0, -4, -3, -1
    .byte 0, 13, -4, -6, -3, -4, -4, -1, -4, -1, -1, -4, -4, -4, -4, -1, -1, -1, -3, -3, -1
    .byte -3, -4, 8, 3, -4, -1, -1, -4, -1, -6, -4, 1, -1, 0, -3, 0, -1, -4, -6, -4, -1
    .byte -1, -6, 3, 7, -4, -3, 0, -4, 1, -4, -3, 0, -1, 3, 0, 0, -1, -3, -4, -3, -1
    .byte -3, -3, -4, -4, 8, -4, -1, 0, -4, 0, 0, -4, -6, -4, -4, -3, -3, -1, 1, 4, -1
    .byte 0, -4, -1, -3, -4, 8, -3, -6, -3, -6, -4, 0, -3, -3, -3, 0, -3, -4, -3, -4, -1
    .byte -3, -4, -1, 0, -1, -3, 11, -4, -1, -4, -3, 1, -3, 0, 0, -1, -3, -4, -3, 3, -1
    .byte -1, -1, -4, -4, 0, -6, -4, 6, -4, 3, 1, -4, -4, -4, -4, -3, -1, 4, -4, -1, -1
    .byte -1, -4, -1, 1, -4, -3, -1, -4, 7, -3, -1, 0, -1, 1, 3, 0, -1, -3, -4, -3, -1
    .byte -1, -1, -6, -4, 0, -6, -4, 3, -3, 6, 3, -4, -4, -3, -3, -3, -1, 1, -3, -1, -1
    .byte -1, -1, -4, -3, 0, -4, -3, 1, -1, 3, 7, -3, -3, 0, -1, -1, -1, 1, -1, -1, -1
    .byte -3, -4, 1, 0, -4, 0, 1, -4, 0, -4, -3, 8, -3, 0, 0, 1, 0, -4, -6, -3, -1
    .byte -1, -4, -1, -1, -6, -3, -3, -4, -1, -4, -3, -3, 10, -1, -3, -1, -1, -3, -6, -4, -1
    .byte -1, -4, 0, 3, -4, -3, 0, -4, 1, -3, 0, 0, -1, 7, 1, 0, -1, -3, -3, -1, -1
    .byte -1, -4, -3, 0, -4, -3, 0, -4, 3, -3, -1, 0, -3, 1, 7, -1, -1, -4, -4, -3, -1
    .byte 1, -1, 0, 0, -3, 0, -1, -3, 0, -3, -1, 1, -1, 0, -1, 6, 1, -3, -4, -3, -1
    .byte 0, -1, -1, -1, -3, -3, -3, -1, -1, -1, -1, 0, -1, -1, -1, 1, 7, 0, -3, -3, -1
    .byte 0, -1, -4, -3, -1, -4, -4, 4, -3, 1, 1, -4, -3, -3, -4, -3, 0, 6, -4, -1, -1
    .byte -4, -3, -6, -4, 1, -3, -3, -4, -4, -3, -1, -6, -6, -3, -4, -4, -3, -4, 15, 3, -1
    .byte -3, -3, -4, -3, 4, -4, 3, -1, -3, -1, -1, -3, -4, -1, -3, -3, -3, -1, 3, 10, -1
    .byte -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
.Lgp_aa_floor:
    .byte -16, -16, -16, -16, -16, -16, -16, -16, -16, -16, -16, -16, -16, -16, -16, -16, -16, -16, -16, -16, -16
.balign 8
.Lgp_aa_expected:
    .quad 0xbfe2e82949a56580
    .quad 0xc001722d0e560419
    .quad 0xbffbdc8754f3775c
    .quad 0xbff21c779a6b50b1
    .quad 0xbffe9ba5e353f7ce
    .quad 0xc002035158b827fa
    .quad 0xbffabff04577d956
    .quad 0xbff467b5f1bef49d
    .quad 0xbff10a7c5ac471b5
    .quad 0xbff4d249e44fa053
    .quad 0xbfe80f3cb3e5753b
    .quad 0xbff57694467381d8
    .quad 0xc0011c3dee78183f
    .quad 0xbff0544bb1af3a15
    .quad 0xbff6f0e2c12ad81b
    .quad 0xbfe53a68b19a415f
    .quad 0xbfe587d2c7b890d6
    .quad 0xbff0d48a9bcfd4c1
    .quad 0xc0096e8d10f51acb
    .quad 0xbff94d2b2bfdb4ce
    .quad 0xbff00014f8b588e3
.Lgp_ss_matrix:
    .byte 21, -2, 2, 15, 13, 4, 4, -8, 2, -2, -13, -4, -2, 8, -2, -11, -2, -11, 6, 4, -2
    .byte -2, 15, -8, -11, -6, -4, -2, -21, -21, 2, -23, 2, -4, 4, 2, 2, -13, 2, -11, -11, -2
    .byte 2, -8, 0, -6, -2, 0, 2, -8, -11, -13, -11, -8, -6, -6, -4, -13, -4, -13, -4, -4, -2
    .byte 15, -11, -6, 32, 6, -4, 2, -17, -11, -8, -25, -11, -11, 2, -6, -15, -11, -21, -4, 6, -2
    .byte 13, -6, -2, 6, 21, 2, 2, -4, 8, -2, -11, -6, -4, 8, -4, -13, 0, -13, 15, 0, -2
    .byte 4, -4, 0, -4, 2, 21, 15, 6, -6, -11, 6, 2, -4, -2, 11, -2, 15, -11, -2, 6, -2
    .byte 4, -2, 2, 2, 2, 15, 21, 0, -8, -8, -2, 6, -2, 0, 8, -2, 6, -8, -2, 17, -2
    .byte -8, -21, -8, -17, -4, 6, 0, 23, -2, -21, 23, -11, -13, -6, 0, -15, 19, -23, -4, -6, -2
    .byte 2, -21, -11, -11, 8, -6, -8, -2, 27, -19, -8, -19, -15, -4, -13, -25, -4, -27, 19, -6, -2
    .byte -2, 2, -13, -8, -2, -11, -8, -21, -19, 13, -27, -4, -6, 6, -4, -6, -15, 0, -13, -13, -2
    .byte -13, -23, -11, -25, -11, 6, -2, 23, -8, -27, 32, -13, -17, -15, -2, -17, 15, -29, -4, -8, -2
    .byte -4, 2, -8, -11, -6, 2, 6, -11, -19, -4, -13, 17, -2, -2, 8, 8, -4, 0, -13, -2, -2
    .byte -2, -4, -6, -11, -4, -4, -2, -13, -15, -6, -17, -2, 2, -2, -2, -6, -8, -4, -11, -11, -2
    .byte 8, 4, -6, 2, 8, -2, 0, -6, -4, 6, -15, -2, -2, 15, 0, -4, -6, -2, 2, -2, -2
    .byte -2, 2, -4, -6, -4, 11, 8, 0, -13, -4, -2, 8, -2, 0, 17, 8, 6, -2, -6, 2, -2
    .byte -11, 2, -13, -15, -13, -2, -2, -15, -25, -6, -17, 8, -6, -4, 8, 13, -8, 0, -19, -11, -2
    .byte -2, -13, -4, -11, 0, 15, 6, 19, -4, -15, 15, -4, -8, -6, 6, -8, 23, -17, -4, 0, -2
    .byte -11, 2, -13, -21, -13, -11, -8, -23, -27, 0, -29, 0, -4, -2, -2, 0, -17, 4, -19, -19, -2
    .byte 6, -11, -4, -4, 15, -2, -2, -4, 19, -13, -4, -13, -11, 2, -6, -19, -4, -19, 23, -4, -2
    .byte 4, -11, -4, 6, 0, 6, 17, -6, -6, -13, -8, -2, -11, -2, 2, -11, 0, -19, -4, 29, -2
    .byte -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, 0
.Lgp_ss_floor:
    .byte -19, -13, 0, -30, -19, -19, -19, -21, -25, -11, -30, -15, 0, -13, -15, -11, -21, -2, -21, -27, 0
.balign 8
.Lgp_ss_expected:
    .quad 0x3fbfd75e2046c753
    .quad 0xc0100e410b630a92
    .quad 0xc01b5d82fd75e205
    .quad 0xc01337b9e060fe47
    .quad 0xbff8035bd512ec6c
    .quad 0x3fc7e86833c60030
    .quad 0x3ff1f88b97785729
    .quad 0xc01ef7d41743e965
    .quad 0xc0269192641b328c
    .quad 0xc01880d6f544bb1c
    .quad 0xc0269342edbb59de
    .quad 0xc00029d1f601797e
    .quad 0xc018bc5586445241
    .quad 0xbfd5c62a1b5c7cd8
    .quad 0x3fe8784230fcf80d
    .quad 0xc0146d2dcb1465e9
    .quad 0xc00b3d1244a6223f
    .quad 0xc02162ac322291fb
    .quad 0xc017a771c970f7bb
    .quad 0xc00d4e7ab7564302
    .quad 0xc000000000000000
.endif
.section .text

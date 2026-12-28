# SPDX-License-Identifier: GPL-3.0-only
# Foldseek 11-b853a93 CPU type 2 profiles. Include instead of
# align_profile.inc for the stock dual-alphabet scoring experiment.
# SysV (dst[22*n], query[n], n) -> eax = unsigned profile bias.
# score(t,i) = dst[t*n+i] - bias. Last row holds signed correction.
# Rebuild both profiles on reversed sequences to score reverse hits.
# The backward pass for traceback uses reversed corrected columns.
#
# structurealign.cpp:252-280,344-347 and StructureSmithWaterman.cpp:
# 1564-1575 use BLOSUM62 for *both* composition-bias windows. Only
# direct substitution scores use the alphabet-specific table.
.section .text
.globl gapped_aa_profile
.type gapped_aa_profile, @function
gapped_aa_profile:
    lea r10, [rip+.Lgp_aa_matrix]
    lea r11, [rip+.Lgp_aa_bg]
    movss xmm3, dword ptr [rip+.Lgp_aa_scale]
    mov r8d, 3
    jmp .Lgp_build
.size gapped_aa_profile, .-gapped_aa_profile

.globl gapped_ss_profile
.type gapped_ss_profile, @function
gapped_ss_profile:
    lea r10, [rip+.Lgp_ss_matrix]
    lea r11, [rip+.Lgp_aa_bg]
    movss xmm3, dword ptr [rip+.Lgp_ss_scale]
    mov r8d, 18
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
    lea rax, [rip+.Lgp_aa_matrix]
    add rdi, rax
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
    cvtsi2sd xmm0, edx
    divsd xmm0, xmm1
    # m->pBack is double, but each compound assignment stores an f32.
    # Both alphabets use the AA scoring matrix to compute correction.
    cvtsd2ss xmm0, xmm0
    xor ecx, ecx
.Lgp_background:
    cvtss2sd xmm0, xmm0
    movsx edx, byte ptr [rdi+rcx]
    cvtsi2sd xmm1, edx
    mulsd xmm1, qword ptr [r11+rcx*8]
    addsd xmm0, xmm1
    cvtsd2ss xmm0, xmm0
    inc ecx
    cmp ecx, 21
    jb .Lgp_background
    mulss xmm0, xmm3
    # Widen before adding the double constant 0.5.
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
.Lgp_aa_scale: .float 1.0
.Lgp_ss_scale: .float 0.5

# Alphabet ACDEFGHIKLMNPQRSTVWYX. From the pinned Foldseek release
# data/mat3di.out and lib/mmseqs/data/blosum62.out via SubstitutionMatrix::
# readProbMatrix and BaseMatrix::generateSubMatrix. For both alphabets,
# multiply non-X background entries by 1 - p[X], then use
# P[i,j] = exp(lambda * raw[i,j]) * p[i] * p[j].
# Let b[i] be the sum of row i, overriding b[X] = 1e-5.
# Round factor * log2(P[i,j] / (b[i]*b[j])) to nearest, ties away
# from zero, at factors 1.4f (AA) and 2.1f (3Di). Use p for correction.
.balign 8
.Lgp_aa_bg:
    .double 0.074219257799999994
    .double 0.024689753100000000
    .double 0.053629463699999998
    .double 0.054309456899999997
    .double 0.047419525800000001
    .double 0.074149258499999995
    .double 0.026209737900000002
    .double 0.067919320800000002
    .double 0.058149418500000001
    .double 0.098909010899999997
    .double 0.024989750099999999
    .double 0.044649553500000001
    .double 0.038539614600000001
    .double 0.034259657399999997
    .double 0.051609483900000003
    .double 0.057229427700000009
    .double 0.050889491100000003
    .double 0.072919270800000005
    .double 0.013029869700000000
    .double 0.032279677200000002
    .double 0.000010000000000000001
.Lgp_aa_matrix:
    .byte 3, 0, -1, -1, -2, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 0, 0, -2, -1, -1
    .byte 0, 6, -2, -3, -2, -2, -2, -1, -2, -1, -1, -2, -2, -2, -2, -1, -1, -1, -2, -2, -1
    .byte -1, -2, 4, 1, -2, -1, -1, -2, 0, -3, -2, 1, -1, 0, -1, 0, -1, -2, -3, -2, -1
    .byte -1, -3, 1, 3, -2, -1, 0, -2, 1, -2, -1, 0, -1, 1, 0, 0, -1, -2, -2, -1, -1
    .byte -2, -2, -2, -2, 4, -2, -1, 0, -2, 0, 0, -2, -3, -2, -2, -2, -1, -1, 1, 2, -1
    .byte 0, -2, -1, -1, -2, 4, -1, -3, -1, -3, -2, 0, -1, -1, -2, 0, -1, -2, -2, -2, -1
    .byte -1, -2, -1, 0, -1, -1, 5, -2, -1, -2, -1, 0, -2, 0, 0, -1, -1, -2, -2, 1, -1
    .byte -1, -1, -2, -2, 0, -3, -2, 3, -2, 1, 1, -2, -2, -2, -2, -2, -1, 2, -2, -1, -1
    .byte -1, -2, 0, 1, -2, -1, -1, -2, 3, -2, -1, 0, -1, 1, 1, 0, 0, -2, -2, -1, -1
    .byte -1, -1, -3, -2, 0, -3, -2, 1, -2, 3, 1, -2, -2, -1, -2, -2, -1, 1, -1, -1, -1
    .byte -1, -1, -2, -1, 0, -2, -1, 1, -1, 1, 4, -2, -2, 0, -1, -1, 0, 0, -1, -1, -1
    .byte -1, -2, 1, 0, -2, 0, 0, -2, 0, -2, -2, 4, -1, 0, 0, 0, 0, -2, -3, -1, -1
    .byte -1, -2, -1, -1, -3, -1, -2, -2, -1, -2, -2, -1, 5, -1, -1, -1, -1, -2, -3, -2, -1
    .byte -1, -2, 0, 1, -2, -1, 0, -2, 1, -1, 0, 0, -1, 4, 1, 0, 0, -2, -1, -1, -1
    .byte -1, -2, -1, 0, -2, -2, 0, -2, 1, -2, -1, 0, -1, 1, 4, -1, -1, -2, -2, -1, -1
    .byte 1, -1, 0, 0, -2, 0, -1, -2, 0, -2, -1, 0, -1, 0, -1, 3, 1, -1, -2, -1, -1
    .byte 0, -1, -1, -1, -1, -1, -1, -1, 0, -1, 0, 0, -1, 0, -1, 1, 3, 0, -2, -1, -1
    .byte 0, -1, -2, -2, -1, -2, -2, 2, -2, 1, 0, -2, -2, -2, -2, -1, 0, 3, -2, -1, -1
    .byte -2, -2, -3, -2, 1, -2, -2, -2, -2, -1, -1, -3, -3, -1, -2, -2, -2, -2, 7, 2, -1
    .byte -1, -2, -2, -1, 2, -2, 1, -1, -1, -1, -1, -1, -2, -1, -1, -1, -1, -1, 2, 5, -1
    .byte -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
.Lgp_ss_matrix:
    .byte 6, -3, 1, 2, 3, -2, -2, -7, -3, -3, -11, -5, -1, 1, -4, -7, -5, -6, 0, -2, 0
    .byte -3, 6, -2, -9, -5, -4, -4, -13, -14, 1, -15, 0, 0, 1, -1, 0, -9, 1, -7, -10, 0
    .byte 1, -2, 4, -3, 0, 1, 1, -3, -5, -4, -5, -2, 1, -1, -1, -4, -2, -3, -2, -2, 0
    .byte 2, -9, -3, 10, -2, -7, -4, -13, -11, -7, -18, -9, -6, -3, -9, -11, -11, -14, -6, -3, 0
    .byte 3, -5, 0, -2, 7, -3, -3, -5, 1, -3, -10, -5, -2, 2, -5, -9, -3, -7, 4, -4, 0
    .byte -2, -4, 1, -7, -3, 6, 3, 0, -7, -7, -1, -2, -2, -4, 3, -3, 4, -6, -4, -2, 0
    .byte -2, -4, 1, -4, -3, 3, 6, -4, -7, -6, -6, 0, -1, -3, 1, -3, -1, -5, -5, 3, 0
    .byte -7, -13, -3, -13, -5, 0, -4, 9, -5, -12, 7, -7, -6, -6, -3, -10, 6, -13, -5, -9, 0
    .byte -3, -14, -5, -11, 1, -7, -7, -5, 10, -12, -9, -13, -6, -5, -10, -15, -5, -16, 5, -9, 0
    .byte -3, 1, -4, -7, -3, -7, -6, -12, -12, 6, -17, -3, -2, 2, -4, -4, -10, 0, -9, -10, 0
    .byte -11, -15, -5, -18, -10, -1, -6, 7, -9, -17, 11, -10, -10, -11, -5, -11, 3, -17, -6, -10, 0
    .byte -5, 0, -2, -9, -5, -2, 0, -7, -13, -3, -10, 7, 0, -2, 2, 3, -4, 0, -9, -5, 0
    .byte -1, 0, 1, -6, -2, -2, -1, -6, -6, -2, -10, 0, 4, 0, 0, -2, -4, 0, -4, -5, 0
    .byte 1, 1, -1, -3, 2, -4, -3, -6, -5, 2, -11, -2, 0, 5, -2, -4, -5, -1, -2, -5, 0
    .byte -4, -1, -1, -9, -5, 3, 1, -3, -10, -4, -5, 2, 0, -2, 6, 2, 0, -1, -6, -3, 0
    .byte -7, 0, -4, -11, -9, -3, -3, -10, -15, -4, -11, 3, -2, -4, 2, 6, -6, 0, -12, -10, 0
    .byte -5, -9, -2, -11, -3, 4, -1, 6, -5, -10, 3, -4, -4, -5, 0, -6, 9, -10, -5, -5, 0
    .byte -6, 1, -3, -14, -7, -6, -5, -13, -16, 0, -17, 0, 0, -1, -1, 0, -10, 3, -11, -12, 0
    .byte 0, -7, -2, -6, 4, -4, -5, -5, 5, -9, -6, -9, -4, -2, -6, -12, -5, -11, 9, -6, 0
    .byte -2, -10, -2, -3, -4, -2, 3, -9, -9, -10, -10, -5, -5, -5, -3, -10, -5, -12, -6, 10, 0
    .byte 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
.section .text

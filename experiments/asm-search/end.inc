# Linux x86-64 AVX2. Score and 1-based endpoint only, for validated
# profile inputs that never consume the path. Pass known score in EDX
# for a reverse prefix, or zero to search all rows. Keep public trace
# semantics unchanged, including full statistics with no CIGAR buffer.
.intel_syntax noprefix
.text
.globl asm_sw_end
.type asm_sw_end, @function
asm_sw_end:
    cmp qword ptr [rdi+8],0
    je .Lend_fallback
    cmp qword ptr [rdi],32
    jb .Lend_fallback
    cmp qword ptr [rdi+88],0
    je .Lend_fallback
    cmp qword ptr [rdi+72],32767
    ja .Lend_fallback
    mov rax,[rdi]
    add rax,15
    and rax,-16
    mov ecx,25
    cmp qword ptr [rdi+48],0
    je .Lend_size
    mov ecx,46
.Lend_size:
    imul rcx,rax
    cmp [rdi+96],rcx
    jb .Lend_fallback
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov ebp,edx
    mov r14,rax
    mov rdi,rsi
    xor eax,eax
    mov ecx,11
    rep stosq
    mov r8,[r12+88]
    lea r9,[r8+r14*2]
    lea r15,[r9+r14*2]
    mov rdi,r15
    mov rsi,[r12+16]
    mov rbx,r14
    shr rbx,4
    call .Lend_pack
    mov rsi,[r12+48]
    test rsi,rsi
    jz .Lend_single
    call .Lend_pack
.Lend_single:
    vpbroadcastw ymm10,word ptr [r12+64]
    vpbroadcastw ymm11,word ptr [r12+72]
    vpbroadcastw ymm12,word ptr [r12+80]
    vpxor ymm9,ymm9,ymm9
    vpxor ymm13,ymm13,ymm13
    xor eax,eax
.Lend_zero:
    vmovdqu [r8+rax*2],ymm9
    vmovdqu [r9+rax*2],ymm9
    add rax,16
    cmp rax,r14
    jb .Lend_zero
    xor edx,edx
.Lend_row:
    mov rcx,[r12+24]
    movzx r10d,byte ptr [rcx+rdx]
    imul r10,r14
    add r10,r15
    mov r11,[r12+56]
    test r11,r11
    jz .Lend_ready
    movzx r11d,byte ptr [r11+rdx]
    add r11,21
    imul r11,r14
    add r11,r15
.Lend_ready:
    vmovdqu ymm0,[r9-32]
    vperm2i128 ymm6,ymm9,ymm0,0x21
    vpalignr ymm0,ymm0,ymm6,14
    vpxor ymm1,ymm1,ymm1
    vpxor ymm8,ymm8,ymm8
    xor eax,eax
.p2align 5
.Lend_step:
    vpmovzxbw ymm2,[r10+rax]
    test r11,r11
    jz .Lend_add
    vpmovzxbw ymm4,[r11+rax]
    vpaddw ymm2,ymm2,ymm4
.Lend_add:
    vpsubw ymm2,ymm2,ymm10
    vpaddsw ymm2,ymm2,ymm0
    vmovdqu ymm3,[r9+rax*2]
    vmovdqu ymm0,[r8+rax*2]
    vpmaxsw ymm2,ymm2,ymm1
    vpmaxsw ymm2,ymm2,ymm3
    vmovdqu [r8+rax*2],ymm2
    vpmaxsw ymm8,ymm8,ymm2
    vpsubusw ymm4,ymm2,ymm11
    vpsubusw ymm3,ymm3,ymm12
    vpsubusw ymm1,ymm1,ymm12
    vpmaxsw ymm3,ymm3,ymm4
    vpmaxsw ymm1,ymm1,ymm4
    vmovdqu [r9+rax*2],ymm3
    add rax,16
    cmp rax,r14
    jb .Lend_step
    vptest ymm1,ymm1
    jz .Lend_check
.Lend_carry:
    vperm2i128 ymm6,ymm9,ymm1,0x21
    vpalignr ymm1,ymm1,ymm6,14
    xor eax,eax
.Lend_fix:
    vmovdqu ymm5,[r8+rax*2]
    vpmaxsw ymm2,ymm1,ymm5
    vmovdqu [r8+rax*2],ymm2
    vpsubusw ymm4,ymm1,ymm11
    vpmaxsw ymm3,ymm4,[r9+rax*2]
    vmovdqu [r9+rax*2],ymm3
    vpsubusw ymm1,ymm1,ymm12
    vpsubusw ymm5,ymm5,ymm11
    vpsubusw ymm6,ymm1,ymm5
    vptest ymm6,ymm6
    jz .Lend_check
    add rax,16
    cmp rax,r14
    jb .Lend_fix
    jmp .Lend_carry
.Lend_check:
    # A gap extension cannot raise the row maximum. Keep the first
    # target row, then the first lane and first segment in that lane.
    vpcmpgtw ymm6,ymm8,ymm13
    vptest ymm6,ymm6
    jz .Lend_next
    vextracti128 xmm0,ymm8,1
    vpmaxsw xmm7,xmm8,xmm0
    .irp delta,8,4,2
        vpsrldq xmm0,xmm7,\delta
        vpmaxsw xmm7,xmm7,xmm0
    .endr
    vpextrw ecx,xmm7,0
    cmp ecx,32767
    je .Lend_retry
    vpbroadcastw ymm13,xmm7
    vpcmpeqw ymm6,ymm8,ymm13
    vpmovmskb eax,ymm6
    bsf eax,eax
    lea rdi,[r8+rax]
    shr eax,1
    imul rax,rbx
    inc rax
.Lend_find:
    cmp word ptr [rdi],cx
    je .Lend_found
    add rdi,32
    inc rax
    cmp rdi,r9
    jb .Lend_find
    jmp .Lend_retry
.Lend_found:
    mov [r13],rcx
    mov [r13+16],rax
    lea rax,[rdx+1]
    mov [r13+32],rax
    cmp ecx,ebp
    je .Lend_done
.Lend_next:
    inc rdx
    cmp rdx,[r12+8]
    jb .Lend_row
.Lend_done:
    xor eax,eax
    jmp .Lend_return
.Lend_retry:
    mov eax,1
.Lend_return:
    vzeroupper
    mov rdi,r12
    mov rsi,r13
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    test eax,eax
    jnz .Lend_fallback
    ret
.Lend_fallback:
    jmp asm_sw_trace

# Each of 16 lanes owns ceil(q/16) consecutive query positions.
# Missing columns have nonpositive substitution scores.
.Lend_pack:
    mov r10d,21
.Lend_symbol:
    xor r11d,r11d
.Lend_segment:
    mov rcx,r11
    mov edx,16
.Lend_lane:
    xor eax,eax
    cmp rcx,[r12]
    jae .Lend_pad
    mov al,[rsi+rcx]
.Lend_pad:
    stosb
    add rcx,rbx
    dec edx
    jnz .Lend_lane
    inc r11
    cmp r11,rbx
    jb .Lend_segment
    add rsi,[r12]
    dec r10d
    jnz .Lend_symbol
    ret
.size asm_sw_end, .-asm_sw_end
.section .note.GNU-stack,"",@progbits
.text

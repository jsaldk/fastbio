# SPDX-License-Identifier: GPL-3.0-only
# Linux x86-64, GNU as. Private procedure convention. No runtime library.
.intel_syntax noprefix
.global _start
.equ WINDOW,65536
.equ MAXRES,65536
.section .rodata
.balign 32
.Lindices: .byte 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
           .byte 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
.Lcr: .byte 13
.Llf: .byte 10
.Lblank: .byte 32
help: .ascii "usage: pdb3di NEW_AA.fa NEW_SS.fa INPUT.pdb [INPUT2.pdb ...]\n"
.equ nhelp,.-help
bad: .ascii "pdb3di: invalid/unsupported PDB or I/O error; discard partial outputs\n"
.equ nbad,.-bad
isa: .ascii "pdb3di: AVX2, FMA and OS vector support required\n"
.equ nisa,.-isa
.Lfd3: .asciz "--fd=3"
.Lfd4: .asciz "--fd=4"
alphabet: .ascii "ACDEFGHIKLMNPQRSTVWYX"
.balign 8
pinf: .quad 0x7ff0000000000000
qnan: .quad 0x7ff8000000000000
pow10: .double 1.0,10.0,100.0,1000.0,10000.0,100000.0,1000000.0,10000000.0
.include "weights.inc"

.section .bss
.balign 64
buffer: .skip WINDOW
line: .skip 128
header: .skip 272
base_len: .skip 4
fd: .skip 4
fd_aa: .skip 4
fd_ss: .skip 4
nr: .skip 4
pos: .skip 4
chains: .skip 4
model: .skip 4
chain: .skip 4
generation: .skip 4
res_key: .skip 4
res_kind: .skip 4
res_seg: .skip 4
has_ca: .skip 4
nres: .skip 4
valid: .skip 4
emitted: .skip 4
.balign 64
# Re-entering a terminated chain denotes non-polymer records.
terminated: .skip 65536
# Residue number [-999,9999] and ASCII insertion code.
seen: .skip 11000*128*4
.balign 64
atoms: .skip MAXRES*128
aa: .skip MAXRES+1
tokens: .skip MAXRES+1
mask: .skip MAXRES+4
.balign 64
partner: .skip MAXRES*4
vx: .skip (MAXRES+4)*8
vy: .skip (MAXRES+4)*8
vz: .skip (MAXRES+4)*8
lane: .skip 32
features: .skip 40
h1: .skip 40
h2: .skip 40

.section .text
_start:
    cmp QWORD PTR [rsp],4
    jb .Lusage
    mov eax,1
    cpuid
    and ecx,0x1c001000
    cmp ecx,0x1c001000
    jne .Lcpu
    xor ecx,ecx
    xgetbv
    and eax,6
    cmp eax,6
    jne .Lcpu
    mov eax,7
    xor ecx,ecx
    cpuid
    test ebx,32
    jz .Lcpu
    # Private launcher mode. Both inherited outputs must be empty and
    # sealable. Keep exclusive creation for ordinary path arguments.
    mov rdi,[rsp+16]
    lea rsi,[.Lfd3]
    call match_fd_arg
    test eax,eax
    jz .Lnormal
    mov rdi,[rsp+24]
    lea rsi,[.Lfd4]
    call match_fd_arg
    test eax,eax
    jz failure
    mov edi,3
    call check_memfd
    mov edi,4
    call check_memfd
    mov DWORD PTR [fd_aa],3
    mov DWORD PTR [fd_ss],4
    jmp .Linputs
.Lnormal:
    mov rdi,[rsp+16]
    call create
    mov [fd_aa],eax
    mov rdi,[rsp+24]
    call create
    mov [fd_ss],eax
.Linputs:
    lea r15,[rsp+32]
.Lfile:
    mov rdi,[r15]
    test rdi,rdi
    jz .Ldone
    call stem
    mov rdi,[r15]
    xor esi,esi
    xor edx,edx
    mov eax,2
    syscall
    test eax,eax
    js failure
    mov [fd],eax
    mov DWORD PTR [nr],0
    mov DWORD PTR [pos],0
    mov DWORD PTR [chains],0
    mov DWORD PTR [model],0
    mov DWORD PTR [chain],-1
    mov DWORD PTR [emitted],0
    lea rdi,[terminated]
    mov ecx,8192
    xor eax,eax
    rep stosq
    # Match the default chain suffix rule. This bounded first pass also
    # rejects multi-model input before encoding any chains in this file.
.Lfirst:
    call record
    test eax,eax
    jz .Lrewind
    cmp eax,3
    je .Lmodel
    cmp eax,4
    je .Lendmodel
    cmp eax,1
    jne .Lfirst
    cmp DWORD PTR [model],2
    je failure
    movzx eax,WORD PTR [line+20]
    cmp [chain],eax
    je .Lfirst
    mov [chain],eax
    inc DWORD PTR [chains]
    jmp .Lfirst
.Lmodel:
    cmp DWORD PTR [model],0
    jne failure
    cmp DWORD PTR [chains],0
    jne failure
    mov DWORD PTR [model],1
    jmp .Lfirst
.Lendmodel:
    cmp DWORD PTR [model],1
    jne failure
    mov DWORD PTR [model],2
    jmp .Lfirst
.Lrewind:
    cmp DWORD PTR [chains],0
    je failure
    mov eax,8
    mov edi,[fd]
    xor esi,esi
    xor edx,edx
    syscall
    test rax,rax
    jne failure
    mov DWORD PTR [nr],0
    mov DWORD PTR [pos],0
    mov DWORD PTR [chain],-1
.Lsecond:
    call record
    test eax,eax
    jz .Lendfile
    cmp eax,2
    je .Lter
    cmp eax,1
    jne .Lsecond
    movzx eax,WORD PTR [line+20]
    cmp [chain],eax
    je .Lsame
    call finish_chain
    movzx eax,WORD PTR [line+20]
    mov [chain],eax
    inc DWORD PTR [generation]
    jz failure
    mov DWORD PTR [res_key],-1
    mov DWORD PTR [nres],0
    mov DWORD PTR [valid],0
.Lsame:
    cmp BYTE PTR [terminated+rax],0
    jne .Lsecond
    call atom
    jmp .Lsecond
.Lter:
    mov eax,[chain]
    test eax,eax
    js .Lsecond
    mov BYTE PTR [terminated+rax],1
    jmp .Lsecond
.Lendfile:
    call finish_chain
    cmp DWORD PTR [emitted],0
    je failure
    mov edi,[fd]
    call close_fd
    add r15,8
    jmp .Lfile
.Ldone:
    mov edi,[fd_aa]
    call close_fd
    mov edi,[fd_ss]
    call close_fd
    xor edi,edi
    jmp quit

match_fd_arg:
    mov al,[rdi]
    cmp al,[rsi]
    jne .Lplain_arg
    inc rsi
    inc rdi
    test al,al
    jnz match_fd_arg
    mov eax,1
    ret
.Lplain_arg:
    xor eax,eax
    ret
check_memfd:
    mov eax,72                      # fcntl(F_GET_SEALS)
    mov esi,1034
    xor edx,edx
    syscall
    and rax,-33                     # allow F_SEAL_EXEC on noexec systems
    jne failure
    mov eax,8                       # lseek(fd,0,SEEK_END)
    xor esi,esi
    mov edx,2
    syscall
    test rax,rax
    jne failure
    ret

# Create fresh regular files only. Do not truncate caller data.
create:
    mov eax,2
    mov esi,193
    mov edx,420
    syscall
    test eax,eax
    js failure
    ret
close_fd:
    mov eax,3
    syscall
    test eax,eax
    js failure
    ret

# Use the filename stem as the FastBio name. Restrict to .pdb or .ent.
stem:
    mov BYTE PTR [header],'>'
    mov ecx,1
.Lchar:
    mov al,[rdi]
    inc rdi
    test al,al
    jz .Lext
    cmp al,'/'
    je .Lreset
    cmp al,32
    jbe failure
    cmp al,'>'
    je failure
    cmp ecx,256
    jae failure
    mov [header+rcx],al
    inc ecx
    jmp .Lchar
.Lreset:
    mov ecx,1
    jmp .Lchar
.Lext:
    cmp ecx,6
    jb failure
    sub ecx,4
    mov eax,[header+rcx]
    or eax,0x20202000
    cmp eax,0x6264702e
    je .Lok
    cmp eax,0x746e652e
    jne failure
.Lok:
    mov [base_len],ecx
    ret

# 64 KiB windows. Consume the entire line, retaining just its first
# 120 bytes, padded with blanks so a short record cannot leak old data.
read_line:
    vpbroadcastb ymm0,byte ptr [.Lblank]
    vpbroadcastb ymm1,byte ptr [.Lcr]
    vpbroadcastb ymm2,byte ptr [.Llf]
    vmovdqa [line],ymm0
    vmovdqa [line+32],ymm0
    vmovdqa [line+64],ymm0
    vmovdqa [line+96],ymm0
    xor r8d,r8d
    mov esi,[pos]
.Lread:
    cmp esi,[nr]
    jb .Lbyte
.Lrefill:
    mov edi,[fd]
    lea rsi,[buffer]
    mov edx,WINDOW
    xor eax,eax
    syscall
    cmp eax,-4
    je .Lrefill
    test eax,eax
    js failure
    jz .Leof
    mov [nr],eax
    xor esi,esi
.Lbyte:
    # Only read complete vectors within the current refill. For a
    # delimiter, copy the exact prefix and blank all subsequent lanes.
    # Preserve the scalar CR stripping and 120-byte truncation rules.
    lea eax,[rsi+32]
    cmp eax,[nr]
    ja .Lscalar_byte
    cmp r8d,88
    ja .Lscalar_byte
    vmovdqu ymm3,[buffer+rsi]
    vpcmpeqb ymm4,ymm3,ymm1
    vpcmpeqb ymm5,ymm3,ymm2
    vpor ymm4,ymm4,ymm5
    vpmovmskb eax,ymm4
    test eax,eax
    jnz .Ldelimited
    vmovdqu [line+r8],ymm3
    add esi,32
    add r8d,32
    jmp .Lread
.Ldelimited:
    bsf ecx,eax
    vmovd xmm4,ecx
    vpbroadcastb ymm4,xmm4
    vpcmpgtb ymm4,ymm4,[.Lindices]
    vpblendvb ymm3,ymm0,ymm3,ymm4
    vmovdqu [line+r8],ymm3
    add esi,ecx
    add r8d,ecx
.Lscalar_byte:
    mov al,[buffer+rsi]
    inc esi
    cmp al,10
    je .Lline
    cmp r8d,120
    jae .Lread
    cmp al,13
    je .Lread
    mov [line+r8],al
    inc r8d
    jmp .Lread
.Leof:
    xor esi,esi
    mov [nr],esi
    test r8d,r8d
    jnz .Lline
    mov eax,-1
    ret
.Lline:
    mov [pos],esi
    mov eax,r8d
    ret

# 0 = END or EOF, 1 = atom, 2 = TER, 3 = MODEL, 4 = ENDMDL
record:
    call read_line
    test eax,eax
    js .Lend
    mov edx,[line]
    and edx,0xdfdfdfdf
    cmp edx,0x4d4f5441
    je .Latom
    cmp edx,0x41544548
    je .Latom
    cmp edx,0x00444e45
    je .Lend
    mov eax,2
    cmp edx,0x00524554
    je .Lreturn
    inc eax
    cmp edx,0x45444f4d
    je .Lreturn
    inc eax
    cmp edx,0x4d444e45
    jne record
.Lreturn:
    ret
.Lend:
    xor eax,eax
    ret
.Latom:
    cmp eax,54
    jb failure
    mov eax,1
    ret

# Strict fixed-width decimal parser. rdi..rsi = field, ecx = 0 for an
# integer. Return integer significand in eax and rounded double in xmm0.
number:
    xor eax,eax
    xor edx,edx
    xor r8d,r8d
    xor r9d,r9d
    xor r10d,r10d
.Lleading:
    cmp rdi,rsi
    jae failure
    cmp BYTE PTR [rdi],' '
    jne .Lsign
    inc rdi
    jmp .Lleading
.Lsign:
    cmp BYTE PTR [rdi],'-'
    jne .Lplus
    mov r8d,1
    inc rdi
    jmp .Ldigits
.Lplus:
    cmp BYTE PTR [rdi],'+'
    jne .Ldigits
    inc rdi
.Ldigits:
    cmp rdi,rsi
    jae .Lvalue
    movzx r11d,BYTE PTR [rdi]
    inc rdi
    cmp r11d,' '
    je .Ltrailing
    cmp r11d,'.'
    je .Lpoint
    sub r11d,'0'
    cmp r11d,9
    ja failure
    imul eax,eax,10
    add eax,r11d
    add edx,r9d
    inc r10d
    jmp .Ldigits
.Lpoint:
    test ecx,ecx
    jz failure
    test r9d,r9d
    jnz failure
    mov r9d,1
    jmp .Ldigits
.Ltrailing:
    cmp rdi,rsi
    jae .Lvalue
    cmp BYTE PTR [rdi],' '
    jne failure
    inc rdi
    jmp .Ltrailing
.Lvalue:
    test r10d,r10d
    jz failure
    test r8d,r8d
    jz .Lpositive
    neg eax
.Lpositive:
    vcvtsi2sd xmm0,xmm0,eax
    vdivsd xmm0,xmm0,QWORD PTR [pow10+rdx*8]
    ret

atom:
    lea rdi,[line+22]
    lea rsi,[line+26]
    xor ecx,ecx
    call number
    add eax,1000
    cmp eax,11000
    jae failure
    shl eax,7
    movzx edx,BYTE PTR [line+26]
    cmp edx,127
    ja failure
    or eax,edx
    mov r12d,eax
    mov r13d,[line+17]
    and r13d,0xffffff
    cmp eax,[res_key]
    jne .Lnew
    # Match the first residue name/segment for a given residue identity.
    cmp r13d,[res_kind]
    jne .Lskip
    mov eax,[line+72]
    cmp eax,[res_seg]
    jne .Lskip
    jmp .Latom_name
.Lnew:
    call finish_residue
    mov eax,[generation]
    cmp eax,[seen+r12*4]
    je failure
    mov [seen+r12*4],eax
    mov [res_key],r12d
    mov [res_kind],r13d
    mov eax,[line+72]
    mov [res_seg],eax
    mov eax,[nres]
    cmp eax,MAXRES
    jae failure
    shl eax,7
    vbroadcastsd ymm0,QWORD PTR [qnan]
    vmovapd YMMWORD PTR [atoms+rax],ymm0
    vmovapd YMMWORD PTR [atoms+rax+32],ymm0
    vmovapd YMMWORD PTR [atoms+rax+64],ymm0
    vmovapd YMMWORD PTR [atoms+rax+96],ymm0
    mov DWORD PTR [has_ca],0
.Latom_name:
    xor eax,eax
    xor ecx,ecx
.Lname:
    movzx edx,BYTE PTR [line+rcx+12]
    cmp dl,' '
    je .Lspace
    shl eax,8
    or eax,edx
.Lspace:
    inc ecx
    cmp ecx,4
    jb .Lname
    mov r14d,[nres]
    shl r14d,7
    cmp eax,0x4341
    jne .Lnitrogen
    mov DWORD PTR [has_ca],1
    jmp .Lcoords
.Lnitrogen:
    add r14d,32
    cmp eax,'N'
    je .Lcoords
    add r14d,32
    cmp eax,'C'
    je .Lcoords
    add r14d,32
    cmp eax,0x4342
    jne .Lskip
.Lcoords:
    lea rdi,[line+30]
    lea rsi,[line+38]
    mov ecx,1
    call number
    vmovsd QWORD PTR [atoms+r14],xmm0
    lea rdi,[line+38]
    lea rsi,[line+46]
    mov ecx,1
    call number
    vmovsd QWORD PTR [atoms+r14+8],xmm0
    lea rdi,[line+46]
    lea rsi,[line+54]
    mov ecx,1
    call number
    vmovsd QWORD PTR [atoms+r14+16],xmm0
    mov QWORD PTR [atoms+r14+24],0
.Lskip:
    ret

finish_residue:
    cmp DWORD PTR [res_key],-1
    je .Lresdone
    cmp DWORD PTR [has_ca],0
    je .Lresdone
    lea rdi,[aa_names]
.Llookup:
    mov eax,[rdi]
    test eax,eax
    jz .Lunknown
    mov edx,eax
    and edx,0xffffff
    add rdi,4
    cmp edx,[res_kind]
    jne .Llookup
    shr eax,24
    jmp .Lletter
.Lunknown:
    mov al,'X'
.Lletter:
    mov edx,[nres]
    mov [aa+rdx],al
    inc DWORD PTR [nres]
    cmp al,'X'
    je .Lresdone
    mov DWORD PTR [valid],1
.Lresdone:
    ret

finish_chain:
    cmp DWORD PTR [chain],-1
    je .Lchaindone
    call finish_residue
    cmp DWORD PTR [nres],4
    jb .Lchaindone
    cmp DWORD PTR [valid],0
    je .Lchaindone
    call encode
    mov ebx,[base_len]
    cmp DWORD PTR [chains],1
    jbe .Lnochain
    mov eax,[chain]
    cmp ax,0x2020
    je .Lnochain
    mov BYTE PTR [header+rbx],'_'
    inc ebx
    cmp al,32
    je .Llast
    jb failure
    mov [header+rbx],al
    inc ebx
.Llast:
    cmp ah,32
    je .Lnochain
    jb failure
    mov [header+rbx],ah
    inc ebx
.Lnochain:
    mov BYTE PTR [header+rbx],10
    inc ebx
    mov edi,[fd_aa]
    lea rsi,[header]
    mov edx,ebx
    call write_all
    mov edi,[fd_ss]
    lea rsi,[header]
    mov edx,ebx
    call write_all
    mov edx,[nres]
    mov BYTE PTR [aa+rdx],10
    mov BYTE PTR [tokens+rdx],10
    inc edx
    mov edi,[fd_aa]
    lea rsi,[aa]
    call write_all
    mov edx,[nres]
    inc edx
    mov edi,[fd_ss]
    lea rsi,[tokens]
    call write_all
    inc DWORD PTR [emitted]
.Lchaindone:
    ret

write_all:
    mov eax,1
    syscall
    cmp rax,-4
    je write_all
    test rax,rax
    jle failure
    add rsi,rax
    sub rdx,rax
    jne write_all
    ret

.Lusage:
    lea rsi,[help]
    mov edx,nhelp
    jmp error
.Lcpu:
    lea rsi,[isa]
    mov edx,nisa
    jmp error
failure:
    lea rsi,[bad]
    mov edx,nbad
error:
    mov edi,2
    mov eax,1
    syscall
    mov edi,2
quit:
    mov eax,60
    syscall
    ud2

.include "encode.inc"
.section .note.GNU-stack,"",@progbits

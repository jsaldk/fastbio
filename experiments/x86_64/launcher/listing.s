# Freestanding Linux x86-64 FastBio list. GNU as, Intel syntax.
# No C runtime. r12 = row, r13 = output pointer, rbx = current directory.
.intel_syntax noprefix
.include "metadata.inc"

.section .rodata
cmd: .asciz "list"
shortcmd: .asciz "ls"
allarg: .asciz "--all"
procself: .asciz "/proc/self/exe"
tools: .asciz "tools"
scripts: .asciz "scripts"
bindir: .asciz "dist/bin"
libdir: .asciz "../lib"
missing: .asciz "not built  "
cpu: .asciz "cpu        "
gpu: .asciz "gpu+cpu    "
missing_c: .asciz "\033[33mnot built  \033[0m"
cpu_c: .asciz "\033[36mcpu        \033[0m"
gpu_c: .asciz "\033[32mgpu+cpu    \033[0m"
.ifdef EMBEDDED
.section .data.rel.ro,"aw",@progbits
.endif
.balign 8
states: .quad missing,cpu,gpu,missing_c,cpu_c,gpu_c
pathkey: .asciz "PATH="
rootkey: .asciz "FASTBIO_ROOT="
nocolor: .asciz "NO_COLOR="

.section .bss
.balign 16
exe: .skip 4096
root: .skip 4096
dist: .skip 4096
target: .skip 4096
lib: .skip 4096
scratch: .skip 4096
status: .skip 256
output: .skip 65536
pathptr: .skip 8
pathend: .skip 8
dirs: .skip 2048
ndir: .skip 8
prepared: .skip 1
all_rows: .skip 1
color: .skip 1

.section .text
.ifdef EMBEDDED
# SysV entry for the full Rust CLI. Scratch state is single-use, like _start.
.globl fb_list_asm
.type fb_list_asm,@function
fb_list_asm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [rip+all_rows],dil
    mov r15,rsi
.else
.globl _start
_start:
    cld
    mov r14, [rsp]
    cmp r14, 2
    jb .Lusage
    mov rdi, [rsp+16]
    lea rsi, [rip+cmd]
    call equal
    test eax, eax
    jnz .Largs
    mov rdi, [rsp+16]
    lea rsi, [rip+shortcmd]
    call equal
    test eax, eax
    jz .Lusage
.Largs:
    cmp r14, 3
    jb .Lenv
    mov rdi, [rsp+24]
    lea rsi, [rip+allarg]
    call equal
    mov [rip+all_rows], al
.Lenv:
    lea r15, [rsp+r14*8+16]
.endif
    lea rsi, [rip+nocolor]
    call getenv_start
    test rax, rax
    jnz .Lpath
    mov eax, 16                     # ioctl(1,TCGETS,...)
    mov edi, 1
    mov esi, 0x5401
    lea rdx, [rip+status]
    syscall
    test eax, eax
    sete [rip+color]
.Lpath:
    lea rsi, [rip+pathkey]
    call getenv_start
    mov [rip+pathptr], rax
    test rax,rax
    jz .Linit
    # The initial process stack is private and writable. Preserve empty entries.
.Lsplit:
    mov dl, [rax]
    test dl, dl
    jz .Lend
    cmp dl, ':'
    jne .Lnext
    mov byte ptr [rax], 0
.Lnext:
    inc rax
    jmp .Lsplit
.Lend:
    mov [rip+pathend], rax
.Linit:
    call discover
    lea r13, [rip+output]
    lea rsi, [rip+heading_plain]
    cmp byte ptr [rip+color], 0
    je .Lheader
    lea rsi, [rip+heading_color]
.Lheader:
    call append
    lea r12, [rip+registry]
.Lrow:
    cmp byte ptr [rip+all_rows],0
    jne .Lshow
    cmp qword ptr [r12+56],0
    jne .Ladvance
.Lshow:
    mov rsi, [r12+40]
    call append
    call lookup
    cmp byte ptr [rip+color],0
    je .Lnormal
    add eax,3
.Lnormal:
    lea rsi, [rip+states]
    mov rsi, [rsi+rax*8]
    call append
    mov rsi, [r12+48]
    call append
.Ladvance:
    add r12,64
    lea rax,[rip+registry_end]
    cmp r12,rax
    jb .Lrow
    lea rsi,[rip+footer]
    call append
    lea rsi,[rip+output]
    mov rdx,r13
    sub rdx,rsi
.Lwrite:
    mov eax,1                       # write(1, buf, remaining)
    mov edi,1
    syscall
    cmp rax,-4                      # EINTR
    je .Lwrite
    test rax,rax
    jle .Lfailed
    add rsi,rax
    sub rdx,rax
    jne .Lwrite
    xor edi,edi
    jmp .Lexit
.Lusage:
    mov edi,2
    jmp .Lexit
.Lfailed:
    mov edi,1
.Lexit:
.ifdef EMBEDDED
    mov eax,edi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.else
    mov eax,60
    syscall
.endif

# rdi and rsi are NUL-terminated strings. Return 0 or 1.
equal:
    mov al,[rdi]
    cmp al,[rsi]
    jne no
    inc rdi
    inc rsi
    test al,al
    jnz equal
    mov eax,1
    ret
no:
    xor eax,eax
    ret

# r15 = envp, rsi = key including '='. Return pointer or NULL.
getenv_start:
    mov r8,r15
.Lenv_next:
    mov rax,[r8]
    test rax,rax
    jz no
    add r8,8
    mov rdi,rsi
.Lenv_key:
    mov dl,[rdi]
    test dl,dl
    jz .Lenv_ok
    cmp dl,[rax]
    jne .Lenv_next
    inc rdi
    inc rax
    jmp .Lenv_key
.Lenv_ok:
    ret

# r13 tracks the output pointer. metadata.py verifies the maximum output length.
append:
    lodsb
    test al,al
    jz .Ldone
    mov [r13],al
    inc r13
    jmp append
.Ldone:
    ret

# join(rdi=4096-byte destination,rsi=directory,rdx=leaf or NULL).
# Return destination or zero on ENAMETOOLONG. Empty directory means cwd.
join:
    mov r8,rdi
    lea r9,[rdi+4096]
.Lcopy:
    cmp rdi,r9
    jae no
    lodsb
    stosb
    test al,al
    jnz .Lcopy
    test rdx,rdx
    jz .Ljoined
    dec rdi
    cmp rdi,r8
    je .Lleaf
    cmp byte ptr [rdi-1],'/'
    je .Lleaf
    mov byte ptr [rdi],'/'
    inc rdi
.Lleaf:
    mov rsi,rdx
    xor edx,edx
    jmp .Lcopy
.Ljoined:
    mov rax,r8
    ret

# Probe directory/leaf with stat(2), following symlinks like is_file/is_dir.
is_dir:
    mov r10d,0x4000
    jmp probe
is_file:
    mov r10d,0x8000
probe:
    mov rdx,rsi
    mov rsi,rdi
    lea rdi,[rip+scratch]
    call join
    test rax,rax
    jz no
    mov rdi,rax
    lea rsi,[rip+status]
    mov eax,4
    syscall
    test rax,rax
    jnz no
    mov eax,[rip+status+24]         # x86-64 struct stat.st_mode
    and eax,0xf000
    cmp eax,r10d
    sete al
    movzx eax,al
    ret

# Mutate absolute directory in rdi to its lexical parent. Stop at "/".
parent:
    mov rax,rdi
.Lscan:
    cmp byte ptr [rax],0
    je .Lback
    inc rax
    jmp .Lscan
.Lback:
    cmp rax,rdi
    je no
    dec rax
    cmp byte ptr [rax],'/'
    jne .Lback
    cmp rax,rdi
    jne .Lcut
    cmp byte ptr [rax+1],0
    je no
    inc rax
.Lcut:
    mov byte ptr [rax],0
    mov eax,1
    ret

# Determine sibling, repository and dist directories only once.
discover:
    mov eax,89
    lea rdi,[rip+procself]
    lea rsi,[rip+exe]
    mov edx,4096
    syscall
    cmp rax,4096
    jae .Lno_exe
    lea rdi,[rip+exe]
    call parent
    jmp .Loverride
.Lno_exe:
    mov byte ptr [rip+exe],0
.Loverride:
    lea rsi,[rip+rootkey]
    call getenv_start
    test rax,rax
    jz .Lexe_root
    mov rbx,rax
    lea rsi,[rip+tools]
    mov rdi,rbx
    call is_dir
    test eax,eax
    jnz .Lfound
.Lexe_root:
    lea rsi,[rip+exe]
    cmp byte ptr [rsi],0
    je .Lcwd
    lea rdi,[rip+root]
    xor edx,edx
    call join
    lea rbx,[rip+root]
    call walk
    test eax,eax
    jnz .Ldist
.Lcwd:
    mov eax,79                      # getcwd
    lea rdi,[rip+root]
    mov esi,4096
    syscall
    test rax,rax
    jle .Lnone
    call walk
    test eax,eax
    jnz .Ldist
.Lnone:
    mov byte ptr [rip+root],0
    ret
.Lfound:
    lea rdi,[rip+root]
    mov rsi,rbx
    xor edx,edx
    call join
    cmp byte ptr [rip+root],0
    jne .Ldist
    mov word ptr [rip+root],'.'
.Ldist:
    lea rdi,[rip+dist]
    lea rsi,[rip+root]
    lea rdx,[rip+bindir]
    call join
    test rax,rax
    jnz .Lret
    mov byte ptr [rip+dist],0
.Lret:
    ret
walk:
    lea rdi,[rip+root]
    lea rsi,[rip+tools]
    call is_dir
    test eax,eax
    jz .Lup
    lea rdi,[rip+root]
    lea rsi,[rip+scripts]
    call is_dir
    test eax,eax
    jnz .Lret
.Lup:
    lea rdi,[rip+root]
    call parent
    test eax,eax
    jnz walk
    ret

# r12 = row. Return eax=0 (absent), 1 (CPU), 2 (CUDA file present).
lookup:
    lea rbx,[rip+exe]
    cmp byte ptr [rbx],0
    je .Lrepo
    mov rdi,rbx
    mov rsi,[r12]
    call is_file
    test eax,eax
    jnz .Lcuda
.Lrepo:
    cmp byte ptr [rip+root],0
    je .Lpaths
    lea rbx,[rip+dist]
    cmp byte ptr [rbx],0
    je .Ltarget
    mov rdi,rbx
    mov rsi,[r12]
    call is_file
    test eax,eax
    jnz .Lcuda
.Ltarget:
    lea rbx,[rip+target]
    mov rdi,rbx
    lea rsi,[rip+root]
    mov rdx,[r12+8]
    call join
    test rax,rax
    jz .Lpaths
    mov rdi,rbx
    mov rsi,[r12]
    call is_file
    test eax,eax
    jnz .Lcuda
.Lpaths:
    cmp byte ptr [rip+prepared],0
    jne .Lready
    call prepare_path
.Lready:
    cmp byte ptr [rip+prepared],2
    je .Lslow
    lea r14,[rip+dirs]
    mov r15,[rip+ndir]
.Lcached:
    test r15,r15
    jz no
    mov rbx,[r14]
    mov rdi,rbx
    mov rsi,[r12]
    call is_file
    test eax,eax
    jnz .Lcuda
    add r14,8
    dec r15
    jmp .Lcached
.Lslow:
    mov rbx,[rip+pathptr]
    test rbx,rbx
    jz no
.Lprobe_path:
    mov rdi,rbx
    mov rsi,[r12]
    call is_file
    test eax,eax
    jnz .Lcuda
.Lskip:
    mov al,[rbx]
    inc rbx
    test al,al
    jnz .Lskip
    cmp rbx,[rip+pathend]
    jbe .Lprobe_path
    jmp no
.Lcuda:
    mov rdi,[r12+16]
    cmp byte ptr [rdi],0
    je .Lcpu
    call libs
    test eax,eax
    jnz .Lgpu
    lea rdi,[rip+lib]
    mov rsi,rbx
    lea rdx,[rip+libdir]
    call join
    test rax,rax
    jz .Lfallback
    mov rbx,rax
    call libs
    test eax,eax
    jnz .Lgpu
.Lfallback:
    lea rbx,[rip+dist]
    cmp byte ptr [rbx],0
    je .Lcpu
    call libs
    test eax,eax
    jnz .Lgpu
.Lcpu:
    mov eax,1
    ret
.Lgpu:
    mov eax,2
    ret
libs:
    mov rdi,rbx
    mov rsi,[r12+16]
    call is_file
    test eax,eax
    jnz .Lret
    mov rdi,rbx
    mov rsi,[r12+24]
    call is_file
    test eax,eax
    jnz .Lret
    mov rdi,rbx
    mov rsi,[r12+32]
    jmp is_file
# Cache the first search plan within the current process. Fall back to the
# uncapped split-string loop for more than 256 searchable directories.
prepare_path:
    mov byte ptr [rip+prepared],1
    mov rbx,[rip+pathptr]
    test rbx,rbx
    jz .Lret
    lea r14,[rip+dirs]
    xor r15d,r15d
.Linspect:
    cmp byte ptr [rbx],0
    je .Lcheckdup
    mov rdi,rbx
    xor esi,esi
    call is_dir
    test eax,eax
    jz .Lskipdir
.Lcheckdup:
    xor ecx,ecx
.Lmatchdir:
    cmp rcx,r15
    je .Lsave
    mov rdi,[r14+rcx*8]
    mov rsi,rbx
    call equal
    test eax,eax
    jnz .Lskipdir
    inc rcx
    jmp .Lmatchdir
.Lsave:
    cmp r15,256
    jae .Loverflow
    mov [r14+r15*8],rbx
    inc r15
.Lskipdir:
    mov al,[rbx]
    inc rbx
    test al,al
    jnz .Lskipdir
    cmp rbx,[rip+pathend]
    jbe .Linspect
    mov [rip+ndir],r15
    ret
.Loverflow:
    mov byte ptr [rip+prepared],2
    ret
.section .note.GNU-stack,"",@progbits

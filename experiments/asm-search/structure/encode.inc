# SPDX-License-Identifier: GPL-3.0-only
# Packed (x,y,z,unused) doubles. Work registers ymm10..ymm15.
# dot(a,b) -> xmm10; final lane does not contribute.
.macro DOT a,b
    vmulpd ymm10,\a,\b
    vextractf128 xmm11,ymm10,1
    vpermilpd xmm12,xmm10,1
    vaddsd xmm10,xmm10,xmm12
    vaddsd xmm10,xmm10,xmm11
.endm
.macro NORMALIZE v
    DOT \v,\v
    vsqrtsd xmm10,xmm10,xmm10
    vbroadcastsd ymm10,xmm10
    vdivpd \v,\v,ymm10
.endm
.macro CROSS dst,a,b
    vpermq ymm10,\a,0xc9
    vpermq ymm11,\b,0xd2
    vpermq ymm12,\a,0xd2
    vpermq ymm13,\b,0xc9
    vmulpd ymm10,ymm10,ymm11
    vmulpd ymm12,ymm12,ymm13
    vsubpd \dst,ymm10,ymm12
.endm
.macro FEAT index,a,b
    DOT \a,\b
    vcvtsd2ss xmm10,xmm10,xmm10
    vmovss DWORD PTR [features+4*\index],xmm10
.endm

# Two hidden layers. Eight outputs in one vector and two more in the low
# lanes of a separate register. Bias follows the ten ordered products.
.macro RELU src,w,b,dst
    vxorps ymm0,ymm0,ymm0
    vxorps xmm1,xmm1,xmm1
    xor eax,eax
    xor edx,edx
.Ldense\@:
    vbroadcastss ymm2,DWORD PTR [\src+rax*4]
    vmovq xmm3,QWORD PTR [\w+rdx+32]
    vfmadd231ps ymm0,ymm2,YMMWORD PTR [\w+rdx]
    vfmadd231ps xmm1,xmm2,xmm3
    inc eax
    add edx,40
    cmp eax,10
    jb .Ldense\@
    vaddps ymm0,ymm0,YMMWORD PTR [\b]
    vmovq xmm3,QWORD PTR [\b+32]
    vaddps xmm1,xmm1,xmm3
    vxorps ymm2,ymm2,ymm2
    vmaxps ymm0,ymm2,ymm0
    vmaxps xmm1,xmm2,xmm1
    vmovups YMMWORD PTR [\dst],ymm0
    vmovq QWORD PTR [\dst+32],xmm1
.endm

# Private single-chain entry. len >= 4. ca,n,c,cb occupy consecutive
# 32-byte fields in each 128-byte residue. NaN marks a missing atom.
encode:
    mov r8d,DWORD PTR [nres]
    xor ecx,ecx
.Lcenter:
    mov eax,ecx
    shl eax,7
    vmovapd ymm0,YMMWORD PTR [atoms+rax]
    vmovapd ymm1,YMMWORD PTR [atoms+rax+32]
    vmovapd ymm2,YMMWORD PTR [atoms+rax+64]
    vmovapd ymm3,YMMWORD PTR [atoms+rax+96]
    # CA was required by the parser. If N or C is missing, neither
    # a center nor a nearest-neighbor candidate may be used here.
    mov BYTE PTR [mask+rcx],0
    vucomisd xmm1,xmm1
    jp .Linvalid
    vucomisd xmm2,xmm2
    jp .Linvalid
    mov BYTE PTR [mask+rcx],1
    vsubpd ymm1,ymm1,ymm0
    vucomisd xmm3,xmm3
    jnp .Lhave_cb
    # Missing CB (glycine or incomplete sidechain).
    vsubpd ymm2,ymm2,ymm0
    NORMALIZE ymm2
    vmovapd ymm5,ymm1
    NORMALIZE ymm5
    vfmadd231pd ymm5,ymm2,YMMWORD PTR [third]
    CROSS ymm6,ymm2,ymm5
    NORMALIZE ymm5
    NORMALIZE ymm6
    vmulpd ymm5,ymm5,YMMWORD PTR [neg_half]
    vfnmadd231pd ymm5,ymm6,YMMWORD PTR [root3]
    vmulpd ymm3,ymm2,YMMWORD PTR [neg_third]
    vfmadd231pd ymm3,ymm5,YMMWORD PTR [root8]
    vfmadd132pd ymm3,ymm0,YMMWORD PTR [bond]
.Lhave_cb:
    # Rodrigues rotation: alpha 270 degrees, beta 0, distance 2.
    vsubpd ymm3,ymm3,ymm0
    CROSS ymm4,ymm3,ymm1
    NORMALIZE ymm4
    CROSS ymm5,ymm4,ymm3
    DOT ymm4,ymm3
    vbroadcastsd ymm10,xmm10
    vmulpd ymm4,ymm4,ymm10
    vmulpd ymm5,ymm5,YMMWORD PTR [sin_a]
    vfmadd231pd ymm5,ymm3,YMMWORD PTR [cos_a]
    vfmadd231pd ymm5,ymm4,YMMWORD PTR [omcos]
    vaddpd ymm5,ymm5,ymm5
    vaddpd ymm5,ymm5,ymm0
    jmp .Lstore_center
.Linvalid:
    vbroadcastsd ymm5,QWORD PTR [qnan]
.Lstore_center:
    vmovsd QWORD PTR [vx+rcx*8],xmm5
    vmovhpd QWORD PTR [vy+rcx*8],xmm5
    vextractf128 xmm5,ymm5,1
    vmovsd QWORD PTR [vz+rcx*8],xmm5
    inc ecx
    cmp ecx,r8d
    jb .Lcenter
    # Exclude first and last residues. A NaN x coordinate masks every
    # padded lane in a four-wide tail without reading past allocated data.
    dec r8d
    vbroadcastsd ymm0,QWORD PTR [qnan]
    vmovupd YMMWORD PTR [vx+r8*8],ymm0
    mov ecx,1
.Lneighbor:
    mov DWORD PTR [partner+rcx*4],-1
    cmp BYTE PTR [mask+rcx],0
    je .Lnext_i
    vbroadcastsd ymm0,QWORD PTR [vx+rcx*8]
    vbroadcastsd ymm1,QWORD PTR [vy+rcx*8]
    vbroadcastsd ymm2,QWORD PTR [vz+rcx*8]
    mov rax,QWORD PTR [qnan]
    mov QWORD PTR [vx+rcx*8],rax
    vbroadcastsd ymm7,QWORD PTR [pinf]
    mov edx,1
.Lscan4:
    vsubpd ymm3,ymm0,YMMWORD PTR [vx+rdx*8]
    vsubpd ymm4,ymm1,YMMWORD PTR [vy+rdx*8]
    vsubpd ymm5,ymm2,YMMWORD PTR [vz+rdx*8]
    vmulpd ymm4,ymm4,ymm4
    vfmadd231pd ymm4,ymm3,ymm3
    vfmadd231pd ymm4,ymm5,ymm5
    vcmppd ymm6,ymm4,ymm7,17
    vmovmskpd esi,ymm6
    test esi,esi
    jz .Lnext4
    # Visit contenders in increasing order for strict first-minimum ties.
    vmovapd YMMWORD PTR [lane],ymm4
.Lcandidate:
    bsf eax,esi
    lea edi,[rsi-1]
    and esi,edi
    vmovsd xmm6,QWORD PTR [lane+rax*8]
    vucomisd xmm7,xmm6
    jbe .Lcandidate_next
    vbroadcastsd ymm7,xmm6
    add eax,edx
    mov DWORD PTR [partner+rcx*4],eax
.Lcandidate_next:
    test esi,esi
    jne .Lcandidate
.Lnext4:
    add edx,4
    cmp edx,r8d
    jb .Lscan4
    vmovsd QWORD PTR [vx+rcx*8],xmm0
    cmp DWORD PTR [partner+rcx*4],-1
    jne .Lnext_i
    mov BYTE PTR [mask+rcx],0
.Lnext_i:
    inc ecx
    cmp ecx,r8d
    jb .Lneighbor
    mov BYTE PTR [tokens],'D'
    mov BYTE PTR [tokens+r8],'D'
    mov ecx,1
.Lfeatures:
    mov BYTE PTR [tokens+rcx],'D'
    mov eax,DWORD PTR [mask+rcx-1]
    and eax,0xffffff
    cmp eax,0x010101
    jne .Lnext_feat
    mov edx,DWORD PTR [partner+rcx*4]
    cmp edx,1
    jl .Lnext_feat
    mov eax,DWORD PTR [mask+rdx-1]
    and eax,0xffffff
    cmp eax,0x010101
    jne .Lnext_feat
    mov eax,ecx
    shl eax,7
    mov esi,edx
    shl esi,7
    vmovapd ymm5,YMMWORD PTR [atoms+rax]
    vmovapd ymm6,YMMWORD PTR [atoms+rsi]
    vsubpd ymm0,ymm5,YMMWORD PTR [atoms+rax-128]
    vmovapd ymm1,YMMWORD PTR [atoms+rax+128]
    vsubpd ymm1,ymm1,ymm5
    vsubpd ymm2,ymm6,YMMWORD PTR [atoms+rsi-128]
    vmovapd ymm3,YMMWORD PTR [atoms+rsi+128]
    vsubpd ymm3,ymm3,ymm6
    vsubpd ymm4,ymm6,ymm5
    NORMALIZE ymm0
    NORMALIZE ymm1
    NORMALIZE ymm2
    NORMALIZE ymm3
    NORMALIZE ymm4
    vcvtsd2ss xmm10,xmm10,xmm10
    vmovss DWORD PTR [features+28],xmm10
    FEAT 0,ymm0,ymm1
    FEAT 1,ymm2,ymm3
    FEAT 2,ymm0,ymm4
    FEAT 3,ymm2,ymm4
    FEAT 4,ymm0,ymm3
    FEAT 5,ymm1,ymm2
    FEAT 6,ymm0,ymm2
    sub edx,ecx
    mov edi,edx
    sar edi,31
    xor edx,edi
    sub edx,edi
    mov eax,4
    cmp edx,eax
    cmovb eax,edx
    xor eax,edi
    sub eax,edi
    vcvtsi2ss xmm0,xmm0,eax
    vmovss DWORD PTR [features+32],xmm0
    inc edx
    mov DWORD PTR [features+36],edx
    fldln2
    fild DWORD PTR [features+36]
    fyl2x
    fstp DWORD PTR [features+36]
    shl edi,31
    xor DWORD PTR [features+36],edi
    RELU features,L0_W,L0_B,h1
    RELU h1,L1_W,L1_B,h2
    vxorps xmm0,xmm0,xmm0
    xor eax,eax
.Lout:
    vbroadcastss xmm2,DWORD PTR [h2+rax*4]
    vmovq xmm3,QWORD PTR [L2_W+rax*8]
    vfmadd231ps xmm0,xmm2,xmm3
    inc eax
    cmp eax,10
    jb .Lout
    vmovq xmm3,QWORD PTR [L2_B]
    vaddps xmm0,xmm0,xmm3
    vcvtps2pd xmm0,xmm0
    vmovsd xmm3,QWORD PTR [pinf]
    xor eax,eax
    mov edx,2
.Lcentroid:
    vsubpd xmm1,xmm0,XMMWORD PTR [centroids+rax*8]
    vmulpd xmm1,xmm1,xmm1
    vpermilpd xmm2,xmm1,1
    vaddsd xmm1,xmm1,xmm2
    vucomisd xmm3,xmm1
    jbe .Ladvance
    vmovapd xmm3,xmm1
    mov edx,eax
    shr edx,1
.Ladvance:
    add eax,2
    cmp eax,40
    jb .Lcentroid
    mov al,BYTE PTR [alphabet+rdx]
    mov BYTE PTR [tokens+rcx],al
.Lnext_feat:
    inc ecx
    cmp ecx,r8d
    jb .Lfeatures
    vzeroupper
    ret

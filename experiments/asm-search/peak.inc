# SPDX-License-Identifier: GPL-3.0-only
# Score-only stripes. The original unsigned update is
# H' = clamp(H + (profile - bias), 0, 255 - bias).
# Encode zero as -128 and use one signed saturating addition. The first
# crossing of 255-bias already decides the final maximum, so clipping
# just the final peak is exact. Never use this for endpoints or paths.
#
# Require signed byte deltas. A zero padding delta merely copies a
# predecessor that has already contributed to the peak. Pad cells
# never precede a real cell. Fall back for arbitrary unsigned profiles.
# In: rdi=profile, rsi=n, dl=bias. Preserve the six ABI arguments.
.macro PEAK_CHECK fallback
    cmp dl,128
    ja \fallback
    imul rax,rsi,21
    jo \fallback
    test rax,rax
    jle \fallback
    mov r10,rdi
    add r10,rax
    jc \fallback
    mov r11,rdi
    movzx eax,dl
    add eax,127
.Lpeak_range\@:
    cmp byte ptr [r11],al
    ja \fallback
    inc r11
    cmp r11,r10
    jb .Lpeak_range\@
.endm

# Save the inclusive unsigned ceiling in a caller-chosen GPR.
.macro PEAK_INIT cap, bias, zero
    movzx \cap,\bias
    xor \cap,255
    mov eax,128
    vmovd xmm0,eax
    vpbroadcastb \zero,xmm0
.endm

.macro PEAK_STORE result, cap, off
    vpextrb eax,\result,0
    cmp eax,\cap
    cmova eax,\cap
    mov byte ptr [r13+\off],al
.endm

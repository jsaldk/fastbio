/* Linker script for PGO / hot-cold code-layout variant of mafft_asm.
 * Packs all hot kernels (.text.hot) contiguously at page boundary first for
 * minimal iTLB/iCache footprint, followed by cold setup/teardown (.text.cold). */
ENTRY(_start)
SECTIONS
{
    . = 0x400000 + SIZEOF_HEADERS;
    .text : ALIGN(4096) {
        *(.text.hot .text.hot.*)
        . = ALIGN(4096);
        *(.text .text.*)
        . = ALIGN(4096);
        *(.text.cold .text.cold.*)
    }
    .rodata : ALIGN(4096) {
        *(.rodata .rodata.*)
    }
    .data : ALIGN(4096) {
        *(.data .data.*)
    }
    .bss : ALIGN(4096) {
        *(.bss .bss.*)
        *(COMMON)
    }
    /DISCARD/ : {
        *(.comment)
        *(.note.gnu.property)
    }
}

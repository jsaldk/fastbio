#define _GNU_SOURCE
#include "oracle.h"

#include <elf.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static unsigned char *g_file;
static size_t g_size;

static uint64_t sym_addr(const char *name)
{
    Elf64_Ehdr *eh = (Elf64_Ehdr *)g_file;
    Elf64_Shdr *sh = (Elf64_Shdr *)(g_file + eh->e_shoff);
    for (int i = 0; i < eh->e_shnum; i++) {
        if (sh[i].sh_type != SHT_SYMTAB) continue;
        Elf64_Sym *sy = (Elf64_Sym *)(g_file + sh[i].sh_offset);
        const char *str = (const char *)(g_file + sh[sh[i].sh_link].sh_offset);
        size_t n = sh[i].sh_size / sizeof(Elf64_Sym);
        for (size_t k = 0; k < n; k++)
            if (sy[k].st_name && strcmp(str + sy[k].st_name, name) == 0)
                return sy[k].st_value;
    }
    fprintf(stderr, "oracle: symbol %s not found\n", name);
    exit(2);
}

int tm_oracle_load(const char *path, tm_oracle *o)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st;
    fstat(fd, &st);
    g_size = st.st_size;
    g_file = malloc(g_size);
    if (read(fd, g_file, g_size) != (ssize_t)g_size) { perror("read"); return -1; }
    close(fd);
    Elf64_Ehdr *eh = (Elf64_Ehdr *)g_file;
    if (eh->e_type != ET_EXEC || eh->e_machine != EM_X86_64) {
        fprintf(stderr, "oracle: %s is not a static x86-64 executable\n", path);
        return -1;
    }
    Elf64_Phdr *ph = (Elf64_Phdr *)(g_file + eh->e_phoff);
    for (int i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type != PT_LOAD) continue;
        uint64_t start = ph[i].p_vaddr & ~0xfffULL;
        uint64_t end = (ph[i].p_vaddr + ph[i].p_memsz + 0xfff) & ~0xfffULL;
        void *m = mmap((void *)start, end - start, PROT_READ | PROT_WRITE | PROT_EXEC,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (m == MAP_FAILED || (uint64_t)m != start) { perror("oracle mmap"); return -1; }
        memcpy((void *)ph[i].p_vaddr, g_file + ph[i].p_offset, ph[i].p_filesz);
    }
#define F(field, sym) o->field = (void *)sym_addr(sym)
    F(u3b, "u3b_"); F(score_fun8, "score_fun8_"); F(score_fun, "score_fun_");
    F(dp, "dp_"); F(get_gl, "get_gl_"); F(get_score, "get_score_");
    F(get_score1, "get_score1_"); F(get_initial1, "get_initial1_");
    F(get_initial2, "get_initial2_"); F(get_initial3, "get_initial3_");
    F(get_initial4, "get_initial4_"); F(get_initial5, "get_initial5_");
    F(tm_align, "tm_align_"); F(tmscore8_search, "tmscore8_search_");
    F(tmscore8, "tmscore8_"); F(tmscore, "tmscore_");
    F(cbrtf, "__cbrtf"); F(powf, "__powf");
    F(atan2, "__ieee754_atan2"); F(sincos, "__sincos");
    F(length, "length_"); F(backbone, "backbone_");
    o->dpc_score = (float *)sym_addr("dpc_");
    o->dpc_gap = o->dpc_score + 5000 * 5000;
    o->dpc_invmap = (int *)(o->dpc_gap + 1);
    F(alignrst, "alignrst_"); F(init, "init_"); F(d0, "d0_"); F(d0min, "d0min_");
    F(d00, "d00_"); F(d8, "d8_"); F(tm, "tm_"); F(ut, "ut_"); F(sec, "sec_");
    F(initial4, "initial4_"); F(alignment, "alignment_"); F(alignment1, "alignment1_");
    F(stru, "stru_"); F(nres, "nres_"); F(para, "para_"); F(align, "align_");
    F(nscore, "nscore_"); F(scores, "scores_");
#undef F
    return 0;
}

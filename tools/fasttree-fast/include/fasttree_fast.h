/* fasttree-fast C ABI (libfasttree_fast.so). GPL-2.0-or-later. */
#ifndef FASTTREE_FAST_H
#define FASTTREE_FAST_H
#ifdef __cplusplus
extern "C" {
#endif
/* Run FastTree with a command line (argv[0] = program name); returns the exit code.
   Options and worker threads are process-global: one run at a time per process. */
int fasttree_main(int argc, const char *const *argv);
const char *fasttree_version(void);
#ifdef __cplusplus
}
#endif
#endif

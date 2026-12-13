#if defined(__linux__) && defined(__riscv)
#include <dlfcn.h>
#include <grp.h>
#include <pwd.h>
#include <unistd.h>
static int (*native_project)(int, int, const void *, float *);

__attribute__((constructor)) static void kpu_load(void) {
    // The service initializes MMZ before permanently dropping privileges.
    if (!getenv("BITCPM_GNNE"))
        return;
    struct passwd *pw = getpwnam("k230llm");
    if (!pw)
        _exit(91);
    uid_t u = pw->pw_uid;
    gid_t g = pw->pw_gid;

    void *h = dlopen("/opt/k230-llm/gnne/native.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "native: %s\n", dlerror());
        _exit(92);
    }
    int (*init)(void) = dlsym(h, "native_init");
    native_project = dlsym(h, "native_project");
    if (!init || !native_project || init())
        _exit(93);
    if (!u || setgroups(0, NULL) || setgid(g) || setuid(u) || geteuid() != u)
        _exit(94);
    fprintf(stderr, "native KPU ready uid=%d\n", (int)geteuid());
}
#include "attention.inc"
static int kpu_try(struct ggml_compute_params *p, struct ggml_tensor *t) {
    if (t->op != GGML_OP_MUL_MAT || p->nth != 1 || !native_project)
        return 0;
    const struct ggml_tensor *w = t->src[0], *x = t->src[1];
    int head = w->type == GGML_TYPE_Q6_K && x->ne[1] == 1 && w->ne[1] == 73448 &&
               (!strcmp(w->name, "token_embd.weight") || !strcmp(w->name, "output.weight"));
    if ((!head && w->type != GGML_TYPE_Q4_0) || x->type != GGML_TYPE_F32 ||
        t->type != GGML_TYPE_F32 || x->ne[1] < 1 || x->ne[1] > 512 || x->nb[0] != 4 ||
        !ggml_is_contiguous(t) || ggml_nrows(x) != x->ne[1] || ggml_nrows(t) != x->ne[1])
        return 0;
    int l = -1, pos = 0;
    char suffix[32] = {0};
    if (!head && (sscanf(w->name, "blk.%d.%31s%n", &l, suffix, &pos) != 2 || !pos || w->name[pos] ||
                  l < 0 || l >= 24))
        return 0;
    const char *names[] = {"attn_k.weight",     "attn_v.weight",   "ffn_up.weight",
                           "ffn_gate.weight",   "ffn_down.weight", "attn_q.weight",
                           "attn_output.weight"};
    int j = 0;
    while (j < 7 && strcmp(suffix, names[j]))
        j++;
    if (head) {
        l = 24;
        j = 0;
    } else if (j == 7)
        return 0;
    int K = j == 4 ? 4096 : 1024, N = head ? 73448 : j < 2 ? 128 : j >= 4 ? 1024 : 4096;
    if (w->ne[0] != K || w->ne[1] != N || x->ne[0] != K || t->ne[0] != N)
        return 0;
    int n = (int)x->ne[1];
    int id = j >= 5 ? 121 + 2 * l + j - 5 : 5 * l + j;
    static _Thread_local block_q8_0 q[512 * 128];
    for (int i = 0; i < n; i++)
        quantize_row_q8_0((float *)((char *)x->data + i * x->nb[1]), q + i * (K / 32), K);
    int rc = native_project(id, n, q, t->data);
    if (rc) {
        // Single stream: retire the backend and its fused cache together.
        // GGML recomputes the entire output, including any partial tiles.
        native_project = NULL;
        fprintf(stderr, "GNNE failed on %s (%d), switching to CPU until restart\n", w->name, rc);
        return 0;
    }
    return 1;
}
#endif

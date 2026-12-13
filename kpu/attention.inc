#include <math.h>
#include <riscv_vector.h>
static int tiled_attn(struct ggml_tensor *t) {
    const struct ggml_tensor *q = t->src[0], *k = t->src[1], *v = t->src[2], *m = t->src[3];
    float par[3];
    memcpy(par, t->op_params, sizeof par);
    int d = q->ne[0], h = q->ne[2], nk = k->ne[1], nq = q->ne[1];
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
        t->type != GGML_TYPE_F32 || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        d != k->ne[0] || d != v->ne[0] || k->ne[2] != v->ne[2] || v->ne[1] != nk || h != 16 ||
        d != 64 || nk > 2048 || nq > 512 || k->ne[2] != 2 || par[1] || par[2] || t->src[4] ||
        t->src[5] || t->src[6] || t->src[7] || q->nb[0] != 4 || k->nb[0] != 2 || v->nb[0] != 2 ||
        !ggml_is_contiguous(t) ||
        (m && (m->type != GGML_TYPE_F16 || m->nb[0] != 2 || m->ne[0] < nk || m->ne[1] < nq ||
               m->ne[2] != 1)))
        return 0;
    size_t vl = __riscv_vsetvl_e32m4(16);
    if (vl != 16)
        return 0;
    // Decode FP16 cache entries once per KV head, shared across all grouped queries.
    static _Thread_local float kc[2][2048][64], vc[2][2048][64];
    int loaded[2] = {0};
    for (int row = 0; row < nq; row++) {
        const uint16_t *mask = m ? (void *)((char *)m->data + row * m->nb[1]) : NULL;
        int last = nk;
        if (mask)
            while (last && mask[last - 1] == 0xfc00)
                last--;
        for (int a = 0; a < h; a++) {
            const float *qr = (const void *)((char *)q->data + row * q->nb[1] + a * q->nb[2]);
            int g = a / (h / k->ne[2]);
            const char *kb = (char *)k->data + g * k->nb[2], *vb = (char *)v->data + g * v->nb[2];
            for (; loaded[g] < last; loaded[g]++) {
                int ix = loaded[g];
                const uint16_t *kp = (const uint16_t *)(kb + ix * k->nb[1]),
                               *vp = (const uint16_t *)(vb + ix * v->nb[1]);
                for (int j = 0; j < 64; j++) {
                    kc[g][ix][j] = GGML_CPU_FP16_TO_FP32(kp[j]);
                    vc[g][ix][j] = GGML_CPU_FP16_TO_FP32(vp[j]);
                }
            }
            float *out = (float *)t->data + (row * h + a) * d;
            memset(out, 0, d * 4);
            float peak = -INFINITY, sum = 0;
            for (int b = 0; b < last; b += 32) {
                float s[32], mx = peak;
                int len = last - b < 32 ? last - b : 32;
                for (int i = 0; i < len; i++) {
                    if (mask && mask[b + i] == 0xfc00) {
                        s[i] = -INFINITY;
                        continue;
                    }
                    const float *kr = kc[g][b + i];
                    vfloat32m4_t dot = __riscv_vfmv_v_f_f32m4(0, vl);
                    for (int j = 0; j < d; j += 16)
                        dot = __riscv_vfmacc_vv_f32m4(dot, __riscv_vle32_v_f32m4(qr + j, vl),
                                                      __riscv_vle32_v_f32m4(kr + j, vl), vl);
                    float x = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(
                                  dot, __riscv_vfmv_v_f_f32m1(0, 1), vl)) *
                              par[0];
                    if (mask && mask[b + i])
                        x += GGML_CPU_FP16_TO_FP32(mask[b + i]);
                    s[i] = x;
                    if (x > mx)
                        mx = x;
                }
                if (mx == -INFINITY)
                    continue;
                float rescale = mx == peak ? 1.f : expf(peak - mx);
                sum *= rescale;
                peak = mx;
                for (int i = 0; i < len; i++) {
                    s[i] = expf(s[i] - mx);
                    sum += s[i];
                }
                for (int j = 0; j < d; j += 16) {
                    vfloat32m4_t acc =
                        __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(out + j, vl), rescale, vl);
                    for (int i = 0; i < len; i++)
                        if (s[i])
                            acc = __riscv_vfmacc_vf_f32m4(
                                acc, s[i], __riscv_vle32_v_f32m4(vc[g][b + i] + j, vl), vl);
                    __riscv_vse32_v_f32m4(out + j, acc, vl);
                }
            }
            if (sum > 0)
                for (int j = 0; j < d; j += 16)
                    __riscv_vse32_v_f32m4(
                        out + j,
                        __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(out + j, vl), 1.f / sum, vl),
                        vl);
        }
    }
    return 1;
}

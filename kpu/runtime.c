// Single-stream GNNE runtime for BitCPM4 on K230 Linux.
#include <fcntl.h>
#include <math.h>
#include <nncase/runtime/k230/gnne.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>
// Exported by the board's nncaseruntime library.
int kd_mpi_mmz_init(void);
int kd_mpi_mmz_deinit(void);
int kd_mpi_sys_mmz_alloc_cached(unsigned long *, void **, const char *, const char *, unsigned int);
int kd_mpi_sys_mmz_flush_cache(unsigned long, void *, unsigned int);
int kd_mpi_sys_mmz_free(unsigned long, void *);
static int fd;
static volatile unsigned char *g;
static unsigned long dest;
static void *result;
static unsigned long pa;
static void *va;
static unsigned long addr[864];
static void *mem[864];
static int used = 0;
static int reserve(int bytes) {
    if (used >= 864 || bytes <= 0 || bytes > 528384)
        return -1;
    if (kd_mpi_sys_mmz_alloc_cached(addr + used, mem + used, "bitweights", "anonymous",
                                    (bytes + 4095) & ~4095) ||
        !mem[used])
        return -2;
    return used++;
}
static int setup(void) {
    fd = open("/dev/k230-gnne", O_RDWR);
    int m = open("/dev/mmz", O_RDWR | O_SYNC);
    if (fd < 0 || m < 0 || flock(fd, LOCK_EX | LOCK_NB))
        return 1;
    g = mmap(NULL, 4194304, 3, MAP_SHARED, m, L2_BASE_ADDR);
    void *r = mmap(NULL, 4096, 3, MAP_SHARED, m, GNNE_BASE_ADDR);
    if (g == MAP_FAILED || r == MAP_FAILED)
        return 2;
    close(m);
    gnne_set_base(r);
    if (gnne_get_status().bits.kpu_work_status)
        return 3;
    if (kd_mpi_mmz_init() != 0)
        return 4;
    if (kd_mpi_sys_mmz_alloc_cached(&dest, &result, "result", "anonymous", 65536))
        return 5;
    *(volatile uint64_t *)g = dest;
    return kd_mpi_sys_mmz_alloc_cached(&pa, &va, "program", "anonymous", 17 * 65536);
}
static void finish(void) {
    while (used) {
        --used;
        kd_mpi_sys_mmz_free(addr[used], mem[used]);
    }
    if (result)
        kd_mpi_sys_mmz_free(dest, result);
    if (va)
        kd_mpi_sys_mmz_free(pa, va);
    kd_mpi_mmz_deinit();
}
static void put(int addr, const unsigned char *s, int n) {
    for (int i = 0; i < n; i += 8) {
        uint64_t x;
        memcpy(&x, s + i, 8);
        *(volatile uint64_t *)(g + addr + i) = x;
    }
}

typedef struct {
    unsigned long pc;
    size_t size;
} Program;
static Program prefill[3][4], qkv, upgate, output, down, head;
static int load_program(Program *p, const char *path) {
    static int slot;
    if (slot >= 17)
        return 1;
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return 1;
    }
    void *data = (char *)va + slot * 65536;
    p->pc = pa + slot++ * 65536;
    p->size = fread(data, 1, 65536, f);
    int invalid = !p->size || p->size % 2 || fgetc(f) != EOF || ferror(f);
    fclose(f);
    return invalid || kd_mpi_sys_mmz_flush_cache(p->pc, data, 65536);
}
static int execute(Program p) {
    unsigned long pc = p.pc, n = p.size;
    if (gnne_get_status().bits.kpu_work_status)
        return -3;
    gnne_init();
    gnne_set_time_out(200000);
    if (gnne_enable(pc, pc + n, 0))
        return -4;
    struct pollfd ev = {fd, POLLIN, 0};
    if (poll(&ev, 1, 2000) != 1 || !(ev.revents & POLLIN)) {
        gnne_disable();
        return -5;
    }
    return gnne_get_status().bits.exception_status;
}

// The activation table clamps overflow to +/-65504. Treat both finite
// endpoints as possible saturation, in addition to rejecting Inf and NaN.
enum { GNNE_CLAMP = 0x7bff };
static float fp[65536];
#include <riscv_vector.h>

// GNNE results are signed integer dot products scaled by 1/16.
// Expand finite normal half values with integer operations; subnormal blocks
// fall back to the exact scalar table. No vector indexed memory operations.
static int unpack(const uint16_t *v, float *o, const float *s, float gain, int n) {
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e16m2(n - i);
        vuint16m2_t h = __riscv_vle16_v_u16m2(v + i, vl);
        vuint16m2_t mag = __riscv_vand_vx_u16m2(h, 32767, vl);
        if (__riscv_vfirst_m_b8(__riscv_vmsgeu_vx_u16m2_b8(mag, GNNE_CLAMP, vl), vl) >= 0)
            return -21;
        if (__riscv_vfirst_m_b8(
                __riscv_vmsltu_vx_u16m2_b8(__riscv_vsub_vx_u16m2(mag, 1, vl), 1023, vl), vl) >= 0) {
            for (int j = i; j < i + vl; j++)
                o[j] += fp[v[j]] * gain * s[j];
        } else {
            vuint32m4_t bits = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(mag, vl), 13, vl);
            bits = __riscv_vadd_vx_u32m4(bits, 0x38000000, vl);
            bits = __riscv_vmerge_vxm_u32m4(bits, 0, __riscv_vmseq_vx_u16m2_b8(mag, 0, vl), vl);
            vuint32m4_t sign = __riscv_vsll_vx_u32m4(
                __riscv_vzext_vf2_u32m4(__riscv_vand_vx_u16m2(h, 32768, vl), vl), 16, vl);
            vfloat32m4_t x =
                __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vor_vv_u32m4(bits, sign, vl));
            x = __riscv_vfmul_vf_f32m4(x, gain, vl);
            __riscv_vse32_v_f32m4(o + i,
                                  __riscv_vfmacc_vv_f32m4(__riscv_vle32_v_f32m4(o + i, vl), x,
                                                          __riscv_vle32_v_f32m4(s + i, vl), vl),
                                  vl);
        }
        i += vl;
    }
    return 0;
}
// Tensor order is part of pack.py's file format. Each slot holds one 128 or
// 512 output tile for one 1024-element input group.
typedef struct {
    int first, K, N;
    float *scales;
    Program *programs;
} Matrix;
static Matrix model[169];
static int load_matrix(FILE *f, int id, int K, int N, int bits) {
    int count = K / 1024 * N, tile = N == 128 ? 128 : 512;
    int size = tile * 1032 * bits / 8;
    float *s = malloc(count * sizeof(float));
    if (!s || fread(s, sizeof(float), count, f) != (size_t)count)
        return 1;
    model[id] = (Matrix){used, K, N, s, prefill[N == 128 ? 0 : bits == 4 ? 1 : 2]};
    for (int j = 0; j < count; j += tile) {
        int slot = reserve(size);
        if (slot < 0 || fread(mem[slot], 1, size, f) != (size_t)size ||
            kd_mpi_sys_mmz_flush_cache(addr[slot], mem[slot], size))
            return 1;
    }
    return 0;
}
static void weight_address(int index, int slot) {
    ((volatile uint64_t *)(g + 8))[index] = addr[slot];
}

// GGML supplies Q8_0 blocks. The hardware expects one scale for 1024
// channels and an unsigned zero point of 128. Padding weights are zero.
static float pack_row(const uint8_t *q, uint8_t *dst, int stride) {
    float x[1024], peak = 0;
    for (int k = 0; k < 32; k++, q += 34) {
        float d = fp[q[0] + 256 * q[1]];
        for (int j = 0; j < 32; j++) {
            float v = d * (int8_t)q[j + 2];
            x[32 * k + j] = v;
            peak = fmaxf(peak, fabsf(v));
        }
    }
    float inv = peak ? 127 / peak : 0;
    for (int i = 0; i < 1024; i++)
        dst[i * stride] = (int)lrintf(x[i] * inv) + 128;
    return (peak / 127) * 16;
}

static int prompt(Matrix m, int n, const uint8_t *q, float *out) {
    int j = n <= 8 ? 0 : n <= 16 ? 1 : n <= 32 ? 2 : 3;
    int width = 8 << j, groups = m.K / 1024, tile = m.N == 128 ? 128 : 512;
    static uint8_t input[1032 * 64];
    float gain[64];
    memset(out, 0, n * m.N * 4);
    for (int group = 0; group < groups; group++) {
        for (int start = 0; start < n; start += width) {
            int rows = n - start < width ? n - start : width;
            for (int r = 0; r < rows; r++)
                gain[r] = pack_row(q + ((start + r) * groups + group) * 1088, input + r, width);
            put(0x4000, input, 1032 * width);
            for (int base = 0; base < m.N; base += tile) {
                weight_address(0, m.first + (group * m.N + base) / tile);
                if (execute(m.programs[j]) ||
                    kd_mpi_sys_mmz_flush_cache(dest, result, tile * width * 2))
                    return 1;
                for (int r = 0; r < rows; r++)
                    for (int i = 0; i < tile; i++) {
                        uint16_t v = ((uint16_t *)result)[i * width + r];
                        if ((v & 32767) >= GNNE_CLAMP)
                            return 1;
                        out[(start + r) * m.N + base + i] +=
                            fp[v] * gain[r] * m.scales[group * m.N + base + i];
                    }
            }
        }
    }
    return 0;
}

// A single launch covers each projection group. Down has four distinct
// activation and weight scales, so sum its four partials in their original order.
static int decode(Matrix m, Program p, int tiles, const uint8_t *q, float *out) {
    int groups = m.K / 1024;
    uint8_t x[1032] = {0};
    float gain[4];
    for (int part = 0; part < groups; part++) {
        gain[part] = pack_row(q + part * 1088, x, 1);
        put(0x4000 + part * 1032, x, 1032);
    }
    memset(out, 0, m.N * 4);
    int step = tiles * 512;
    for (int base = 0; base < m.N; base += step) {
        if (m.first >= 0)
            for (int t = 0; t < tiles; t++)
                weight_address(t, m.first + base / 512 + t);
        int size = m.N - base < step ? m.N - base : step;
        if (execute(p) || kd_mpi_sys_mmz_flush_cache(dest, result, groups * size * 2))
            return 1;
        if (groups == 1) {
            if (unpack(result, out + base, m.scales + base, gain[0], size))
                return 1;
        } else
            for (int part = 0; part < 4; part++)
                for (int i = 0; i < 1024; i++) {
                    int ix = part * 1024 + i;
                    uint16_t v = ((uint16_t *)result)[ix];
                    if ((v & 32767) >= GNNE_CLAMP)
                        return 1;
                    out[i] += fp[v] * gain[part] * m.scales[ix];
                }
    }
    return 0;
}

// Q/K/V and Up/Gate may reach the hook in either order. Reuse an output
// once, only for the same layer and byte-identical quantized activation.
static int fused(int id, const uint8_t *q, float *out) {
    typedef struct {
        int layer, remaining;
        uint8_t input[1088];
        float out[8192];
    } Cache;
    static Cache cache[2];
    int l = id >= 121 ? (id - 121) / 2 : id / 5, j = id >= 121 ? 4 : id % 5;
    int ffn = j == 2 || j == 3, bit = 1 << j;
    Cache *c = &cache[ffn];
    if (c->layer != l || !(c->remaining & bit) || memcmp(q, c->input, sizeof c->input)) {
        int ids[] = {121 + 2 * l, 5 * l, 5 * l + 1, 5 * l + 2, 5 * l + 3};
        float scales[8192];
        int n = 0, slot = 0;
        for (int i = ffn ? 3 : 0; i < (ffn ? 5 : 3); i++) {
            Matrix m = model[ids[i]];
            for (int t = 0; t < m.N; t += 512)
                weight_address(slot++, m.first + t / 512);
            memcpy(scales + n, m.scales, m.N * 4);
            n += m.N;
        }
        Matrix joint = {-1, 1024, n, scales, NULL};
        if (decode(joint, ffn ? upgate : qkv, slot, q, c->out))
            return 1;
        c->layer = l;
        c->remaining = ffn ? 12 : 19;
        memcpy(c->input, q, sizeof c->input);
    }
    c->remaining &= ~bit;
    int offset = ffn ? (j - 2) * 4096 : j == 4 ? 0 : 1024 + j * 128;
    memcpy(out, c->out + offset, model[id].N * 4);
    return 0;
}

int native_project(int id, int n, const void *q, float *out) {
    if (id < 0 || id >= 169 || n < 1 || n > 512 || (id == 120 && n != 1))
        return 1;
    Matrix m = model[id];
    if (n > 1)
        return prompt(m, n, q, out);
    if (id == 120) {
        static float logits[73728];
        if (decode(m, head, 8, q, logits))
            return 1;
        memcpy(out, logits, 73448 * 4);
        return 0;
    }
    if (m.K == 4096)
        return decode(m, down, 8, q, out);
    if (id >= 121 && !(id % 2))
        return decode(m, output, 2, q, out);
    return fused(id, q, out);
}

static int self_test(void) {
    static float a[73728], b[73728];
    uint8_t q[4352];
    for (int j = 0; j < 4352; j++)
        q[j] = j % 34 == 0   ? 0
               : j % 34 == 1 ? 0x34 + j / 1088
                             : (j * 71 + j / 1088 * 13) % 255 - 127;
    for (int i = 0; i < 169; i++) {
        int n = i == 120 ? 73448 : model[i].N;
        if (prompt(model[i], 1, q, a) || native_project(i, 1, q, b) || memcmp(a, b, n * 4)) {
            fprintf(stderr, "GNNE self-test failed at tensor %d\n", i);
            return 1;
        }
    }
    // Exercise the wider prefill programs on one tile of each format.
    static uint8_t rows[65 * 1088];
    for (int r = 0; r < 65; r++)
        memcpy(rows + r * 1088, q + (r % 2) * 1088, 1088);
    const int ids[] = {0, 2, 121}; // INT4/128, INT4/512, INT6/512
    for (int i = 0; i < 3; i++) {
        Matrix m = model[ids[i]];
        m.N = i == 0 ? 128 : 512;
        if (prompt(m, 2, rows, a))
            return 1;
        for (int width = 8; width <= 64; width *= 2) {
            int n = width + 1;
            if (prompt(m, n, rows, b))
                return 1;
            for (int r = 0; r < n; r++)
                if (memcmp(a + (r % 2) * m.N, b + r * m.N, m.N * sizeof(float)))
                    return 1;
        }
    }
    fprintf(stderr, "GNNE verified all 169 projections and prefill widths\n");
    return 0;
}

int native_init(void) {
    if (setup())
        return 1;
    atexit(finish);
    for (int i = 0; i < 65536; i++) {
        float v =
            ldexpf(i % 1024 + ((i & 31744) ? 1024 : 0), ((i & 31744) ? (i >> 10 & 31) : 1) - 25);
        fp[i] = i & 32768 ? -v : v;
    }
    uint8_t zp[32];
    memset(zp, 128, 32);
    put(0x3800, zp, 32);
    uint16_t act[224] = {0};
    for (int i = 0; i < 224; i += 7) {
        act[i] = act[i + 1] = 0x3c00;
        act[i + 4] = 0x8000 | GNNE_CLAMP;
        act[i + 5] = GNNE_CLAMP;
    }
    put(0x3000, (void *)act, sizeof act);
    FILE *f = fopen("weights.bin", "rb");
    if (!f)
        return 1;
    for (int i = 0; i < 120; i++)
        if (load_matrix(f, i, i % 5 == 4 ? 4096 : 1024,
                        i % 5 < 2    ? 128
                        : i % 5 == 4 ? 1024
                                     : 4096,
                        4))
            return 1;
    if (load_matrix(f, 120, 1024, 73728, 6))
        return 1;
    for (int i = 121; i < 169; i++)
        if (load_matrix(f, i, 1024, 1024, 6))
            return 1;
    if (fgetc(f) != EOF || ferror(f) || used != 864)
        return 1;
    fclose(f);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++) {
            char path[80];
            snprintf(path, sizeof path, "programs/p%d_%d_%d.bin", i == 2 ? 6 : 4,
                     i == 0 ? 128 : 512, 8 << j);
            if (load_program(&prefill[i][j], path))
                return 1;
        }
    return load_program(&qkv, "programs/qkv.bin") || load_program(&upgate, "programs/upgate.bin") ||
           load_program(&down, "programs/down.bin") ||
           load_program(&output, "programs/output.bin") ||
           load_program(&head, "programs/head.bin") || self_test();
}

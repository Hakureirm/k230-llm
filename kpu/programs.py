"""Generate the fixed BitCPM4 GNNE program set. Run with k230-as on PATH."""

import subprocess
import sys
from pathlib import Path

# GLB offsets 0 and 8..128 hold the result and weight physical addresses.
# x19..23 drive weight DMA, x24..27 walk the tile table and x28..31
# select the four input groups of the down projection.
CONFIG = """li x5, 12288
li x7, 1
li x8, 24
li x9, {width}
li x11, 32
li x12, 24
li x17, 448
li x13, 31
li x14, 128
li x15, 14336
ss_pack_shape x7, x8, x7, x9, s1
ss_pack_stride x8, x7, x9, s2
ss_pack_shape x7, x11, x7, x9, s3
ss_pack_stride x11, x7, x9, s4
ss_pack_stride x0, x0, x11, s5
ss_pack_shape x0, x0, x0, x0, s6
dm_load_l1_conf 0, 0, s2, 0, 0
dm_load_w_conf 0, 0, 1, 1, x12
dm_load_w_conf_deq 0, 0, 1
dm_load_w_conf2 0, 0, x7, x11
pu_fetchif_conf1 0, 0, 1, 1, s2
pu_fetchif_conf2 0, 0, x8, x0
pu_fetchif_conf3 0, 0, x0, x7, s1
pu_fetchif_conf4 0, 0, x0, s6
pu_fetchif_conf_deq 0, 0, x13, x14, 1
pu_w_conf 0, 0, 1, 1
pu_of_conf1 0, 0, x11, x0, s4
pu_of_conf2 0, 0, x0, s3"""


def weights(bits, start, count):
    # Each burst covers 32 output channels, padded to 43 groups of 24 lanes.
    for i in range(start, start + count):
        yield f"""li x19, {0x20000 + i * 33024}
li x21, 33024
li x22, {33024 * bits // 8}
l2_load_w_conf x22, x21, 0, {3 if bits == 4 else 4}, 0
l2_load_w x19, x20, x23
add x20, x20, x22"""


def compute(i, width, bits, down):
    yield f"li x6, {0x120000 + i * 32 * width * 2}"
    for k in range(43):
        yield f"li x1, {0x4000 + k * 24 * width}"
        if down:
            yield "add x1, x1, x28"
        yield f"""li x3, {0x20000 + (i * 43 + k) * 768}
dm_load_l1 0, 0, x1, x0, s1, 0
dm_load_w 0, 0, x3, x15, s5, 0
pu_compute_conf 0, 0, {int(k > 0)}, 0, {int(k == 42)}, 1, 0"""
        if k == 42:
            yield f"""dm_load_act0 0, 0, x5, x17, 0, 1
dm_store_of_conf 0, 0, s4, 2
dm_store_of 0, 0, x6, s3, 0
act0_src1_conf 0, 0, 0, s3, {12 - bits}
act0_compute x0, 0, 0, 1, 2, 1"""
        yield "pu_compute 0, 0"


def matrix(bits, width, channels=512, tiles=1, down=False, offset=8):
    loop = tiles > 1
    step = 1 if tiles >= 8 else 2
    groups = channels // 32
    if loop:
        yield f"""lw x24, x0, 0
li x25, 8
li x26, {8 + tiles * 8}
li x27, {channels * width * 2}"""
        if down:
            yield "li x28, 0\nli x29, 0\nli x30, 1032"
    yield "lw x20, x25, 0" if loop else f"lw x20, x0, {offset}"
    yield "li x23, 23"
    yield from weights(bits, 0, step)
    yield "fence"
    if loop:
        yield "tile:"
    yield CONFIG.format(width=width)
    for i in range(0, groups, step):
        if i + step < groups:
            yield from weights(bits, i + step, step)
        elif loop:
            # Reuse the already consumed prefix while computing the final group.
            yield "addi x16, x25, 8\nbeq x16, x26, tail\nlw x20, x25, 8"
            if step == 2:
                yield "li x23, 23"
            yield from weights(bits, 0, step)
            yield "tail:"
        for j in range(i, i + step):
            yield from compute(j, width, bits, down)
        yield "fence"
    yield "add x1, x24, x0" if loop or offset != 8 else "lw x1, x0, 0"
    yield f"""li x2, 0x120000
li x3, 1
li x4, {channels}
li x5, {2 * width}
ss_pack_shape x3, x3, x4, x5, s1
ss_pack_stride x3, x4, x5, s2
l2_store_conf s2, s2, 0, 0
l2_store x1, x2, s1"""
    if loop:
        yield "fence\nadd x24, x24, x27\naddi x25, x25, 8\nbeq x25, x26, done"
        if down:
            yield """addi x29, x29, 1
li x31, 2
blt x29, x31, again
add x28, x28, x30
li x29, 0
again:"""
        yield "jal x0, tile\ndone:"


def qkv():
    yield from matrix(6, 1, tiles=2)
    yield from matrix(4, 1, 128, offset=24)
    yield "fence\nli x27, 256\nadd x24, x24, x27"
    yield from matrix(4, 1, 128, offset=32)


def build(directory):
    directory.mkdir(exist_ok=True)

    def emit(name, lines):
        source = "\n".join(lines) + "\nend\n"
        dst = directory / (name + ".bin")
        subprocess.run(["k230-as", "-o", dst, "-"], input=source, text=True, check=True)
        if not 0 < dst.stat().st_size <= 65536:
            raise ValueError(name)

    for width in (8, 16, 32, 64):
        for bits, channels in ((4, 128), (4, 512), (6, 512)):
            emit(f"p{bits}_{channels}_{width}", matrix(bits, width, channels))
    emit("qkv", qkv())
    emit("upgate", matrix(4, 1, tiles=16))
    emit("down", matrix(4, 1, tiles=8, down=True))
    emit("output", matrix(6, 1, tiles=2))
    emit("head", matrix(6, 1, tiles=8))


if __name__ == "__main__":
    build(Path(sys.argv[1]))

"""Build a little-endian GNNE weight stream for the supported BitCPM4 GGUF."""

import hashlib
import struct
import sys
from pathlib import Path

import numpy as np

MODEL = "0efdb51e6259f773b4570555ce5b590afcd2f1a91c8f192093646cc57750a887"
DATA = 1690208


def write_projection(out, scale, w, bits):
    # Each 1024-channel group occupies 43 rows of 24 lanes, tiled over 32 outputs.
    scale.astype("<f4").tofile(out)
    w = np.pad(w, ((0, 0), (0, 0), (0, 8)))
    codes = (
        w.reshape(-1, 32, 43, 24).transpose(0, 2, 1, 3).reshape(-1, 4)
        + (1 << (bits - 1))
    ).astype("u1")
    a, b, c, d = codes.T
    if bits == 4:
        (codes[:, ::2] | (codes[:, 1::2] << 4)).tofile(out)
    else:
        np.stack(
            [a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)], axis=1
        ).tofile(out)


def pack_q4(model, out, layer, name):
    # The digest pins both GGUF metadata offsets and the per-row scale convention.
    key = f"blk.{layer}.{name}.weight".encode()
    pos = model.index(key + b"\x02\0\0\0", 0, DATA)
    _, k, n, t, off = struct.unpack_from("<IQQIQ", model, pos + len(key))
    if t != 2:
        raise ValueError(name)
    raw = (
        np.frombuffer(model, "u1", n * k // 32 * 18, DATA + off)
        .reshape(n, k // 1024, 32, 18)
        .transpose(1, 0, 2, 3)
    )
    scales = raw[:, :, :, :2].copy().view("<f2").astype("f")
    q = raw[:, :, :, 2:]
    w = (np.concatenate((q & 15, q >> 4), 3).astype("i1") - 8) * scales
    w = w.reshape(k // 1024, n, 1024)
    if name in ("attn_q", "attn_output"):
        scale = np.abs(w).max(axis=2) / 8
        code = np.rint(w / np.where(scale == 0, 1, scale)[:, :, None])
        if not np.array_equal(w, code * scale[:, :, None]):
            raise ValueError(name)
        write_projection(out, scale, code.astype("i1"), 6)
    else:
        # Map both non-zero magnitudes (7 and 8) to the symmetric INT4 range.
        scale = np.abs(scales[:, :, 0, 0]) * np.float32(7.52 / 7)
        write_projection(out, scale, (7 * np.sign(w)).astype("i1"), 4)


def pack_head(model, out):
    # Tied Q6_K embedding. Pad the vocabulary to a multiple of 4096.
    w = np.zeros((73728, 1024), "i1")
    scale = np.zeros(73728, "f")
    raw = np.frombuffer(model, "u1", 73448 * 4 * 210, DATA + 4352).reshape(
        73448, 4, 210
    )
    for i in range(0, len(raw), 1024):
        block = raw[i : i + 1024]
        lo = block[:, :, :128].reshape(-1, 2, 2, 32)
        hi = block[:, :, 128:192].reshape(-1, 2, 1, 32)
        q = np.concatenate([lo & 15, lo >> 4], axis=2)
        q |= ((hi >> np.array([0, 2, 4, 6], "u1")[None, None, :, None]) & 3) << 4
        d = block[:, :, 208:].copy().view("<f2").astype("f")
        group = d * block[:, :, 192:208].view("i1")
        x = (
            (q.astype("i1").reshape(-1, 4, 16, 16) - 32) * group[:, :, :, None]
        ).reshape(-1, 1024)
        s = np.abs(x).max(axis=1) / 31
        scale[i : i + len(s)] = s
        w[i : i + len(s)] = np.rint(x / np.where(s == 0, 1, s)[:, None])
    write_projection(out, scale, w[None, :, :], 6)


def main(src, dst):
    model = Path(src).read_bytes()
    if hashlib.sha256(model).hexdigest() != MODEL:
        raise ValueError("Unsupported GGUF, see README")
    with Path(dst).open("xb") as out:
        for layer in range(24):
            for name in ("attn_k", "attn_v", "ffn_up", "ffn_gate", "ffn_down"):
                pack_q4(model, out, layer, name)
        pack_head(model, out)
        for layer in range(24):
            for name in ("attn_q", "attn_output"):
                pack_q4(model, out, layer, name)


if __name__ == "__main__":
    main(*sys.argv[1:])

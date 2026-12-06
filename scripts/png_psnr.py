#!/usr/bin/env python3
"""PSNR in dB between two 8-bit PNG images of the same size (standard library only; used by scripts/test.sh).

Usage: png_psnr.py A.png B.png        prints the PSNR (inf if identical) and the mean absolute difference.
Exit status 2 if a file is not an 8-bit, non-interlaced gray/RGB/RGBA PNG, or the sizes differ.
"""
import math
import struct
import sys
import zlib

CHANNELS = {0: 1, 2: 3, 4: 2, 6: 4}  # PNG color type -> channels (palette images are not supported)


def read_png(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    pos, idat, hdr = 8, [], None
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if kind == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
    if hdr is None:
        raise ValueError(f"{path}: no IHDR")
    w, h, depth, ctype, _, _, interlace = hdr
    if depth != 8 or ctype not in CHANNELS or interlace:
        raise ValueError(f"{path}: unsupported PNG (depth {depth}, color type {ctype}, interlace {interlace})")
    bpp = CHANNELS[ctype]
    raw = zlib.decompress(b"".join(idat))
    stride = w * bpp
    out = bytearray(h * stride)
    prev = bytearray(stride)
    for y in range(h):
        ftype = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if ftype == 1:
                line[i] = (line[i] + a) & 255
            elif ftype == 2:
                line[i] = (line[i] + b) & 255
            elif ftype == 3:
                line[i] = (line[i] + ((a + b) >> 1)) & 255
            elif ftype == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 255
            elif ftype != 0:
                raise ValueError(f"{path}: bad filter type {ftype}")
        out[y * stride:(y + 1) * stride] = line
        prev = line
    # compare color only: drop an alpha channel
    if ctype in (4, 6):
        keep = bpp - 1
        out = bytearray(v for i, v in enumerate(out) if i % bpp < keep)
    return w, h, out


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    try:
        wa, ha, a = read_png(sys.argv[1])
        wb, hb, b = read_png(sys.argv[2])
    except (OSError, ValueError, zlib.error) as e:
        print(e, file=sys.stderr)
        return 2
    if (wa, ha, len(a)) != (wb, hb, len(b)):
        print(f"size differs: {wa}x{ha} vs {wb}x{hb}", file=sys.stderr)
        return 2
    sq = sum((x - y) * (x - y) for x, y in zip(a, b))
    ab = sum(abs(x - y) for x, y in zip(a, b))
    mse = sq / len(a)
    psnr = math.inf if mse == 0 else 10 * math.log10(255 * 255 / mse)
    print(f"{psnr:.2f} {ab / len(a):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Generates tiny deterministic placeholder reference PNGs for the demo story cards.

Pure Python standard library (zlib + struct PNG writer) so the offline demo
runs anywhere. These are schematic stand-ins, NOT the paper's frozen asset bank.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
STORIES_PATH = Path(__file__).resolve().parent / "stories.jsonl"


def write_png(path: Path, width: int, height: int, pixel_fn) -> None:
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            r, g, b = pixel_fn(x, y)
            raw.extend((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def color_for(name: str):
    h = zlib.crc32(name.encode("utf-8"))
    return (70 + h % 150, 70 + (h >> 8) % 150, 70 + (h >> 16) % 150)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    stories = [json.loads(line) for line in STORIES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    written = set()
    for story in stories:
        for entity in (*story.get("cast", []), *story.get("props", [])):
            ref = entity.get("reference_image")
            if not ref or ref in written:
                continue
            written.add(ref)
            base = color_for(entity["id"])
            accent = color_for(entity["visible_description"])

            def px(x: int, y: int, base=base, accent=accent) -> tuple:
                if x < 6 or y < 6 or x >= 122 or y >= 122:
                    return (245, 242, 235)
                cx, cy = x - 64, y - 56
                if cx * cx + cy * cy < 22 * 22:
                    return (232, 196, 168)
                if 80 <= y <= 118 and 40 <= x <= 88:
                    return base
                if 76 <= y <= 82 and 40 <= x <= 88:
                    return accent
                return (252, 250, 246)

            out = ASSETS_DIR / Path(ref).name
            write_png(out, 128, 128, px)
    print(f"Wrote {len(written)} placeholder reference PNGs to {ASSETS_DIR}")


if __name__ == "__main__":
    main()

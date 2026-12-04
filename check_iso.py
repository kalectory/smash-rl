"""Verify that a disc image is Super Smash Bros. Melee NTSC 1.02 and print its MD5."""

import argparse
import hashlib
import json
import os
import sys

from paths import ISO as DEFAULT_ISO
EXPECTED_GAME_ID = b"GALE01"
EXPECTED_REVISION = 2
GC_MAGIC = bytes.fromhex("c2339f3d")
GC_MAGIC_OFFSET = 0x1C
FULL_DISC_SIZE = 1459978240
KNOWN_MD5_NTSC_102 = "0e63d4223b01d9aba596259dc155a174"
CONTAINER_MAGICS = {
    b"CISO": "CISO compressed image",
    b"\x01\xc0\x0b\xb1": "GCZ compressed image",
    b"RVZ\x01": "RVZ compressed image",
    b"WIA\x01": "WIA compressed image",
    b"WBFS": "WBFS image",
}

EXIT_OK = 0
EXIT_MISSING = 2
EXIT_NOT_MELEE = 3
EXIT_WRONG_REVISION = 4
EXIT_MD5_MISMATCH = 5


class IsoError(Exception):
    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


def read_header(path):
    if not os.path.exists(path):
        raise IsoError(
            f"Melee disc image not found at {path}. Place an NTSC 1.02 image (game id GALE01, revision 2) there. "
            "Nothing in this project downloads one.",
            EXIT_MISSING,
        )
    if not os.path.isfile(path):
        raise IsoError(f"{path} exists but is not a regular file.", EXIT_MISSING)
    size = os.path.getsize(path)
    if size < 0x440:
        raise IsoError(f"{path} is only {size} bytes, too small to be a GameCube disc image.", EXIT_NOT_MELEE)
    with open(path, "rb") as f:
        head = f.read(0x440)
    container = CONTAINER_MAGICS.get(head[:4])
    if container:
        raise IsoError(
            f"{path} is a {container}, not a plain ISO/GCM. Convert it to an uncompressed ISO first.",
            EXIT_NOT_MELEE,
        )
    return {
        "path": path,
        "size_bytes": size,
        "game_id": head[0:6].decode("ascii", "replace"),
        "disc_number": head[6],
        "revision": head[7],
        "gc_magic_ok": head[GC_MAGIC_OFFSET:GC_MAGIC_OFFSET + 4] == GC_MAGIC,
        "internal_name": head[0x20:0x60].split(b"\x00")[0].decode("ascii", "replace"),
    }


def verify_header(info):
    path = info["path"]
    if not info["gc_magic_ok"]:
        raise IsoError(f"{path} has no GameCube magic word at 0x1C, so it is not a plain GameCube disc image.", EXIT_NOT_MELEE)
    if info["game_id"].encode("ascii", "replace") != EXPECTED_GAME_ID:
        raise IsoError(
            f"{path} has game id {info['game_id']!r}, expected 'GALE01' (Melee NTSC). "
            "GALP01 is PAL and GALJ01 is Japanese; neither works with the Slippi GALE01r2 codes.",
            EXIT_NOT_MELEE,
        )
    if info["revision"] != EXPECTED_REVISION:
        raise IsoError(
            f"{path} is Melee NTSC 1.{info['revision']:02d} (revision byte {info['revision']}), expected 1.02 (revision byte 2).",
            EXIT_WRONG_REVISION,
        )


def md5_of(path, chunk=8 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def check_iso(path=DEFAULT_ISO, with_md5=True):
    info = read_header(path)
    verify_header(info)
    info["version"] = "NTSC 1.02"
    info["size_is_full_disc"] = info["size_bytes"] == FULL_DISC_SIZE
    if with_md5:
        info["md5"] = md5_of(path)
        info["md5_matches_vanilla_ntsc_102"] = info["md5"] == KNOWN_MD5_NTSC_102
    return info


def require_iso(path=DEFAULT_ISO):
    return check_iso(path, with_md5=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", nargs="?", default=DEFAULT_ISO)
    ap.add_argument("--no-md5", action="store_true", help="header check only, skip hashing")
    ap.add_argument("--strict", action="store_true", help="fail unless the MD5 equals the vanilla NTSC 1.02 hash")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    args = ap.parse_args(argv)

    try:
        info = check_iso(args.path, with_md5=not args.no_md5)
    except IsoError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return e.code

    if args.json:
        print(json.dumps(info, indent=1))
    else:
        print(f"path:      {info['path']}")
        print(f"game id:   {info['game_id']}  revision byte: {info['revision']}  disc: {info['disc_number']}")
        print(f"title:     {info['internal_name']}")
        print(f"size:      {info['size_bytes']} bytes ({'full disc' if info['size_is_full_disc'] else 'not the 1459978240-byte full disc size'})")
        if "md5" in info:
            print(f"MD5:       {info['md5']}")
        print("OK: header is Super Smash Bros. Melee NTSC 1.02 (GALE01, revision 2)")

    if "md5" in info and not info["md5_matches_vanilla_ntsc_102"]:
        msg = (
            f"MD5 {info['md5']} differs from the vanilla NTSC 1.02 hash {KNOWN_MD5_NTSC_102}. "
            "The header is right, so this is a modified, trimmed or re-dumped image."
        )
        if args.strict:
            print(f"ERROR: {msg}", file=sys.stderr)
            return EXIT_MD5_MISMATCH
        print(f"WARNING: {msg}", file=sys.stderr)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())

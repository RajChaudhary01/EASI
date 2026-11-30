"""Fetch one SODA-D split out of the official 25 GB Images.zip without downloading all of it.

    python benchmarks/soda_download.py data/SODA-D --split val            # 5,017 images, 5.5 GB
    python benchmarks/soda_download.py data/SODA-D --split val --limit 20 # fail-fast check

The authors share SODA-D on OneDrive (https://shaunyuan22.github.io/SODA, CC BY-NC 4.0,
academic use). This script opens their public share link for a guest cookie, downloads
Annotations.zip (9 MB) and unpacks ``train/val/test.json``, then reads the Images.zip
directory and each image of the split with HTTP range requests. Resumable: images already
on disk with the right size are skipped. Images land in ``<root>/Images/``.
"""

from __future__ import annotations

import argparse
import http.cookiejar
import io
import json
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

SHARE = ("https://nwpueducn-my.sharepoint.com/:f:/g/personal/gcheng_nwpu_edu_cn/"
         "EhXUvvPZLRRLnmo0QRmd4YUBvDLGMixS11_Sr6trwJtTrQ?e=PellK6")  # fmt: skip
SITE = "https://nwpueducn-my.sharepoint.com/personal/gcheng_nwpu_edu_cn"
FOLDER = "/personal/gcheng_nwpu_edu_cn/Documents/SODA/SODA-D"


def file_url(name: str) -> str:
    source = urllib.parse.quote(f"{FOLDER}/{name}", safe="")
    return f"{SITE}/_layouts/15/download.aspx?SourceUrl={source}"


class RangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests."""

    def __init__(self, opener: urllib.request.OpenerDirector, url: str):
        self.opener, self.url, self.pos = opener, url, 0
        with opener.open(urllib.request.Request(url, headers={"Range": "bytes=0-0"})) as r:
            if r.status != 206:
                raise RuntimeError(f"server ignores range requests ({r.status})")
            self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = (offset, self.pos + offset, self.size + offset)[whence]
        return self.pos

    def readinto(self, buffer) -> int:
        end = min(self.pos + len(buffer), self.size) - 1
        if end < self.pos:
            return 0
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with self.opener.open(req, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", default="val", choices=("val", "test", "train"))
    parser.add_argument("--limit", type=int, default=None, help="first N images by file name")
    args = parser.parse_args()
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    opener.open(SHARE, timeout=60).read()  # sets the guest cookie
    args.root.mkdir(parents=True, exist_ok=True)
    if not (args.root / f"{args.split}.json").is_file():
        data = opener.open(file_url("Annotations.zip"), timeout=300).read()
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for name in zf.namelist():
                if name.endswith(".json") and "/" not in name.strip("/"):
                    (args.root / name).write_bytes(zf.read(name))
    split = json.loads((args.root / f"{args.split}.json").read_text())
    names = sorted(im["file_name"] for im in split["images"])[: args.limit or None]
    archive = zipfile.ZipFile(io.BufferedReader(RangeFile(opener, file_url("Images.zip")),
                                                buffer_size=4 << 20))  # fmt: skip
    members = {Path(n).name: archive.getinfo(n) for n in archive.namelist()}
    out = args.root / "Images"
    out.mkdir(exist_ok=True)
    total = sum(members[n].compress_size for n in names)
    print(f"{args.split}: {len(names)} images, {total / 1e9:.2f} GB", flush=True)
    start = time.time()
    for k, name in enumerate(names, 1):
        dst = out / name
        if not (dst.is_file() and dst.stat().st_size == members[name].file_size):
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(archive.read(members[name]))
            tmp.rename(dst)
        if k % 100 == 0 or k == len(names):
            print(f"{k}/{len(names)} ({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

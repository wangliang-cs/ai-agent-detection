"""Fetch the five pinned AIDev v3 files and verify their Hugging Face LFS digests."""
from hashlib import file_digest
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/aidev_v3"
REV = "68ed5f4b80d27a9e057fc57567f38bd322ac73ec"
BASE = f"https://huggingface.co/datasets/hao-li/AIDev/resolve/{REV}/"
# https://huggingface.co/api/datasets/hao-li/AIDev/tree/68ed5f4b80d27a9e057fc57567f38bd322ac73ec
FILES = {
    "repository": (167251, "5b76717c39be1cada097d680aa0fcecd03611aa52ae05ef7f1d1e0e1e8b34192"),
    "pull_request": (16855612, "08f520b5ef36b6281f82090db09ac14aefc3534ee113886e7bc85131fd8d214c"),
    "human_pull_request": (4387171, "910238f8fe5deb544ae82be343232ff6838f271f3de4b4e4787a515336a91248"),
    "pr_commits": (8314097, "339228e250d420cd20ffe4b90583d57040263427ea605c1c039631b8ca2bfb4f"),
    "pr_commit_details": (485214032, "28efcc5b23c657fad8aa3da374fad40d164934e5aeefc5e23ad55ec69a592836"),
}


def verify(path, size, sha):
    with path.open("rb") as f:
        if path.stat().st_size != size or file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Size or SHA-256 mismatch: {path}")


def fetch(name, size, sha):
    target = RAW / (name + ".parquet")
    if target.exists():
        verify(target, size, sha)
        return
    part = target.with_suffix(".parquet.part")
    for attempt in range(5):
        start = part.stat().st_size if part.exists() else 0
        if start == size:
            break
        try:
            headers = {"Range": f"bytes={start}-"} if start else {}
            with requests.get(BASE + target.name, headers=headers, stream=True, timeout=(20, 90)) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    if not r.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                        raise ValueError("Wrong response range")
                else:
                    start = 0
                with part.open("ab" if start else "wb") as f:
                    for chunk in r.iter_content(1024 * 1024):
                        f.write(chunk)
            if part.stat().st_size == size:
                break
        except requests.RequestException as exc:
            print(name, type(exc).__name__, flush=True)
            if attempt == 4:
                raise
        time.sleep(2**attempt)
    verify(part, size, sha)
    part.rename(target)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (size, sha) in FILES.items():
        fetch(name, size, sha)
        print("Verified", name, size, flush=True)

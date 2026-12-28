"""Extract just the two required Parquet members of Zenodo 23069843 (rp-v2)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import time
import requests

RAW = Path(__file__).resolve().parents[2] / 'data/raw/agent_or_human'
URL = 'https://zenodo.org/records/23069843/files/agent-or-human-commits-data-rp-v2.tar.part-'
PART = 1048576000
# Tar data offsets after the corresponding headers, sizes and MANIFEST.tsv digests.
MEMBERS = {
    'features__fixed15m__feat-v0.4.parquet': (
        1446370304, 1372162206, 'f642312544675b74a35f224ab280c862df9647b63a73868f413243c6b28123e2'),
    'rq2_predictions_xgb_hv1_reduced.parquet': (
        3456628736, 278333604, '402ac10739b3e46ebec5c3aa268c2a674f212d9f41013babf8f153422b82cef1'),
}


def check(path):
    _, size, digest = MEMBERS[path.name]
    with path.open('rb') as stream:
        if path.stat().st_size != size or hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError(f'SHA-256 mismatch: {path}')


def download(name):
    path = RAW / name
    if path.exists():
        check(path)
        return
    base, size, digest = MEMBERS[name]
    tmp = path.with_suffix('.partial')
    done = path.with_suffix('.ranges')
    if not tmp.exists():
        with tmp.open('xb') as f:
            f.truncate(size)
        done.write_text('')
    completed = set(done.read_text().splitlines()) if done.exists() else set()
    chunks = []
    position = 0
    while position < size:
        part, start = divmod(base + position, PART)
        length = min(32*1024**2, size-position, PART-start)
        if str(position) not in completed:
            chunks.append((position, part, start, length))
        position += length

    def fetch(chunk):
        offset, part, start, length = chunk
        end = start + length - 1
        for attempt in range(7):
            try:
                with requests.get(URL+f'{part:02}', headers={'Range': f'bytes={start}-{end}'},
                                  timeout=(25, 100), stream=True) as r:
                    r.raise_for_status()
                    if r.status_code != 206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                        raise ValueError('Range mismatch')
                    with tmp.open('r+b') as f:
                        f.seek(offset)
                        for block in r.iter_content(1024**2):
                            if f.tell()+len(block)>offset+length:
                                raise ValueError('Oversize range')
                            f.write(block)
                        if f.tell() != offset + length:
                            raise IOError('Short download')
                with done.open('a') as log:
                    log.write(f'{offset}\n')
                print(name, offset, length, flush=True)
                return
            except (requests.RequestException, IOError) as exc:
                print('Retry', offset, str(exc)[:85], flush=True)
                if attempt == 6:
                    raise
                time.sleep(min(60,4*2**attempt))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, reversed(chunks)))
    with tmp.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            done.write_text('')
            raise ValueError('Checksum failed, rerun download')
    tmp.rename(path)
    done.unlink()
    print('Verified', name, flush=True)


if __name__ == '__main__':
    RAW.mkdir(parents=True, exist_ok=True)
    for name in MEMBERS:
        download(name)

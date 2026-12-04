#!/usr/bin/env python3
"""Download the real DeepMind dSprites dataset to persistent local storage."""
import argparse
import hashlib
from pathlib import Path
import requests

URL="https://github.com/google-deepmind/dsprites-dataset/raw/master/dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--destination",type=Path,default=Path("inputs/dsprites.npz"))
    p.add_argument("--force",action="store_true",help="Replace existing local file")
    a=p.parse_args()
    dest=a.destination
    if dest.exists() and not a.force:
        print("Already downloaded:",dest)
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_suffix(".part")
    h=hashlib.sha256()
    with requests.get(URL,stream=True,timeout=120) as r:
        r.raise_for_status()
        with temp.open("wb") as w:
            for chunk in r.iter_content(chunk_size=1024*1024):
                if chunk:w.write(chunk);h.update(chunk)
    import zipfile
    if not zipfile.is_zipfile(temp):
        temp.unlink(missing_ok=True)
        raise RuntimeError("Downloaded file is not a valid .npz ZIP. Source:",URL)
    temp.replace(dest)
    print("Downloaded REAL DeepMind dSprites",dest,"SHA256",h.hexdigest())
    print("Dataset license/redistribution terms: inspect the original DeepMind repository.")

if __name__=="__main__":main()

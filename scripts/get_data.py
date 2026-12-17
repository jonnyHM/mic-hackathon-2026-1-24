"""Download the challenge 1.24 .ibw files from the organisers' public Box folder into data/raw/Dataset1..4.

python -m scripts.get_data            (about 740 MB, 328 files)
The data belong to the challenge owners (UC Merced); they are not stored in this repository.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import re
import urllib.request

SHARED = "spb7ag52o64ahdscqbahuyvs6evp7nsm"
BASE = "https://ucmerced.app.box.com"
FOLDERS = {"Dataset1": 445088233490, "Dataset2": 445087652529, "Dataset3": 445084021596, "Dataset4": 445085075366}


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def list_folder(fid):
    items, page = {}, 1
    while True:
        html = _get(f"{BASE}/s/{SHARED}/folder/{fid}?page={page}").decode("utf-8", "replace")
        for t, n in re.findall(r'"typedID":"(f_\d+)".{0,400}?"name":"([^"]+)"', html):
            items[n] = t
        pc = re.search(r'"pageCount":(\d+)', html)
        if not pc or page >= int(pc.group(1)):
            return items
        page += 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--datasets", default="1,2,3,4")
    a = ap.parse_args(argv)
    jobs = []
    for k in a.datasets.split(","):
        name = f"Dataset{k}"
        os.makedirs(f"{a.out}/{name}", exist_ok=True)
        files = {n: t for n, t in list_folder(FOLDERS[name]).items() if n.endswith(".ibw")}
        print(name, len(files), "ibw files")
        for n, t in files.items():
            dst = f"{a.out}/{name}/{n}"
            if not os.path.exists(dst) or os.path.getsize(dst) == 0:
                jobs.append((f"{BASE}/index.php?rm=box_download_shared_file&shared_name={SHARED}&file_id={t}", dst))

    def fetch(job):
        url, dst = job
        data = _get(url)
        with open(dst + ".part", "wb") as f:
            f.write(data)
        os.replace(dst + ".part", dst)
        return dst

    with cf.ThreadPoolExecutor(8) as ex:
        for i, _ in enumerate(ex.map(fetch, jobs), 1):
            if i % 40 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} downloaded")


if __name__ == "__main__":
    main()

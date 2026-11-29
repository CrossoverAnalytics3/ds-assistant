"""Download the two public datasets for the product case and verify them before use.

Usage: python get_data.py   (writes into ./data, which git ignores)

Both files come from third-party GitHub mirrors, because the original hosts (Kaggle, UCI) are
not reachable from every environment. Each download is checked against a SHA-256 checksum and
the dataset's known shape; the script stops if either doesn't match.
"""
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
SOURCES = {
    # Cookie Cats mobile game A/B test (originally on Kaggle / DataCamp). Two independent mirrors
    # were compared and are identical.
    "cookie_cats.csv": {
        "url": "https://raw.githubusercontent.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats/master/cookie_cats.csv",
        "sha256": "5ab54d761fbddcd50de7b88e4eaf7837cba4569474f50c043a4d17ee342c46bd",
    },
    # UCI Online Retail II (Chen, 2019), mirrored by the dsfsi group's datasets repo via Git LFS.
    "online_retail_II.csv.zip": {
        "url": "https://media.githubusercontent.com/media/dsfsi/dsfsi-datasets/master/data/cos781/online_retail_II.csv.zip",
        "sha256": "cd8933885509825c8e78db04d697c58e62909ded854c4084e094bd31f7e417cc",
    },
}


def fetch(name, spec):
    path = DATA / name
    if not path.exists():
        print(f"downloading {name} ...")
        with urllib.request.urlopen(spec["url"], timeout=300) as r:
            path.write_bytes(r.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        sys.exit(f"{name}: checksum mismatch ({digest}); delete it and retry, or check the source")
    return path


def main():
    DATA.mkdir(exist_ok=True)
    cc = pd.read_csv(fetch("cookie_cats.csv", SOURCES["cookie_cats.csv"]))
    assert cc.shape == (90189, 5) and cc["userid"].is_unique, "Cookie Cats shape check failed"
    z = zipfile.ZipFile(fetch("online_retail_II.csv.zip", SOURCES["online_retail_II.csv.zip"]))
    csv = DATA / "online_retail_II.csv"
    if not csv.exists():
        csv.write_bytes(z.read("online_retail_II.csv"))
    head = pd.read_csv(io.BytesIO(csv.read_bytes()), encoding="latin1", usecols=["Invoice"])
    assert len(head) == 1_067_371, "Online Retail II row count check failed"
    print("both datasets downloaded and verified")


if __name__ == "__main__":
    main()

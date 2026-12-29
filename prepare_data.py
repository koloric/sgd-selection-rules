"""Download CIFAR-10 (binary release) and store it as one uint8 .npz file.

The binary release is plain bytes (1 label byte + 3072 pixel bytes per image),
so nothing is unpickled. The archive is read in place and never extracted.

    python -I prepare_data.py --out data
"""
import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
TRAIN_FILES = ["data_batch_%d.bin" % i for i in range(1, 6)]
TEST_FILES = ["test_batch.bin"]
RECORD = 1 + 3 * 32 * 32


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_split(tar, names):
    members = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
    xs, ys = [], []
    for name in names:
        raw = np.frombuffer(tar.extractfile(members[name]).read(), dtype=np.uint8)
        raw = raw.reshape(-1, RECORD)
        ys.append(raw[:, 0].copy())
        xs.append(raw[:, 1:].reshape(-1, 3, 32, 32).copy())
    return np.concatenate(xs), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "cifar-10-binary.tar.gz"
    target = out / "cifar10.npz"

    if not archive.exists():
        print("downloading", URL)
        tmp = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.rename(archive)
    digest = md5sum(archive)
    if digest != MD5:
        raise SystemExit("md5 mismatch: got %s, expected %s" % (digest, MD5))
    print("md5 ok")

    with tarfile.open(archive, "r:gz") as tar:
        x_train, y_train = read_split(tar, TRAIN_FILES)
        x_test, y_test = read_split(tar, TEST_FILES)
    assert x_train.shape == (50000, 3, 32, 32) and x_test.shape == (10000, 3, 32, 32)
    assert set(np.unique(y_train)) == set(range(10))
    np.savez(target, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    print("wrote", target, "| train", x_train.shape, "| test", x_test.shape)
    print("class counts (train):", np.bincount(y_train).tolist())


if __name__ == "__main__":
    main()

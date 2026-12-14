"""Загрузка неизменённого архива UCI с проверкой SHA-256."""
import argparse
import hashlib
from pathlib import Path
import ssl
from urllib.request import urlopen

import certifi

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "steel.zip"
URL = "https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip"
SHA256 = "cb8eb9859198b63f053e443513036b401746fa517ef58bd17c846c6741c93919"


def download(force=False):
    if ARCHIVE.exists() and not force:
        content = ARCHIVE.read_bytes()
    else:
        context = ssl.create_default_context(cafile=certifi.where())
        with urlopen(URL, timeout=45, context=context) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("SHA-256 не совпадает. Проверьте архив и версию UCI.")
    if force or not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(exist_ok=True)
        ARCHIVE.write_bytes(content)
    return ARCHIVE


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Загрузить заново")
    try:
        print("SHA-256 совпадает.", download(parser.parse_args().force).name)
    except (OSError, ValueError) as error:
        parser.error(str(error))

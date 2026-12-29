"""Obtain the exact external JMLR style and refuse to replace another file."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import argparse
from build import STYLE_SHA, STYLE_URL


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--local", type=Path, help="Read a local copy instead of using HTTPS")
    args = cli.parse_args()
    dest = Path(__file__).resolve().parent / "jmlr2e.sty"
    if dest.exists():
        data = dest.read_bytes()
    elif args.local:
        data = args.local.read_bytes()
    else:
        with urlopen(STYLE_URL, timeout=45) as r:
            data = r.read()
    if sha256(data).hexdigest() != STYLE_SHA:
        raise SystemExit("Unexpected JMLR style bytes. Check the upstream revision and LF endings.")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(data)
    print("Verified", dest.name, STYLE_SHA)


if __name__ == "__main__":
    main()

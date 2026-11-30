"""Install the offline-by-default update in a downloaded Krummholz Search Kit.

Requires Python 3.10+. Uses standard library only. No network, installation,
or execution of the kit. Only touches the four named files in a compatible
existing kit. The human-readable privacy-fallback.patch shows the same changes.
"""
import argparse
import base64
from hashlib import sha256
import os
from pathlib import Path
import tempfile
import zlib

FILES = {
    'README.md': (
        'df0750808508051be82bcf86fefac4b18fd79d47d9d39bbc61f6d7a9479e7830',
        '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'
        'pJzLNpbA7v8ovHun3v6ZXp+pEyga/AurmnUB'
    ),
    'krummholz_search/chat.py': (
        '2098cd853c9755d97a8eac889acc0f2fa4a159c020f815be1a5c68ec189ea3bd',
        '508c1ab5a20680363b12fd04718694b3b0897f78f66e37b2baf85278ca2cb2aa',
        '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'
        'BgfB6P8Ay+3qmQ=='
    ),
    'krummholz_search/web.py': (
        'e8ea02e6ad5acbe61fe28bf70ea068041a94534c57444456d94d67086bc0b381',
        '681c17974eb7a1a11dc057336ba21b62c8c12a178ecfef29d489f66b63bffea9',
        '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'
    ),
    'tests/test_kit.py': (
        'b3377f4c1b1dd41532da88bc99021654a88636ce21b0c571572df5c75ade6bec',
        '741a236521d1ebf8543fde09a5b437a6437ceb321492fecf0216ea78ad866d92',
        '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'
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path, help="downloaded search directory")
    parser.add_argument("--check", action="store_true", help="verify without changing any files")
    args = parser.parse_args()
    root = args.kit.resolve(strict=True)
    updates = {}
    for name, (before, after, payload) in FILES.items():
        path = root / name
        if path.resolve(strict=True) != path or not path.is_file():
            parser.error(f"expected a regular file within the kit: {name}")
        current = sha256(path.read_bytes()).hexdigest()
        if current == after:
            continue
        if current != before:
            parser.error(f"unrecognized version of {name}; no files modified")
        data = zlib.decompress(base64.b64decode(payload, validate=True))
        if sha256(data).hexdigest() != after:
            parser.error(f"update data failed hash verification: {name}")
        updates[path] = data
    if args.check:
        print("Compatible kit" if updates else "Update is already installed")
        return
    for path, data in updates.items():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(data)
        os.replace(temp.name, path)
    print(f"Updated {len(updates)} files. Web search is now off unless you add --allow-web-search.")


if __name__ == "__main__":
    main()

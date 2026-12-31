"""Copies an APK and replaces the home folder of the build computer in its native libraries."""
import sys
import zipfile
from pathlib import Path

source, target = sys.argv[1:]
home = str(Path.home()).encode()
placeholder = b'/' + b'x' * (len(home) - 1)
with zipfile.ZipFile(source) as apk, zipfile.ZipFile(target, 'w') as out:
    for entry in apk.infolist():
        data = apk.read(entry)
        if entry.filename.endswith('.so'):
            data = data.replace(home, placeholder)
        out.writestr(entry, data)

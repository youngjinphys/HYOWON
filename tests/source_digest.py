"""The source digest that the programs report: SHA-256 over sorted "name SHA-256"
lines of the files below app, include and src, without dot files, dot
directories and editor backups."""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

source, cmake = Path(sys.argv[1]).resolve(), sys.argv[2]
program = {"app/main.cpp": b"int main() {}\n", "include/a/b.hpp": b"#pragma once\n",
           "src/a.cpp": b"", "src/a/b.cpp": b"int b;\n"}
ignored = ("app/main.cpp~", "include/.b.hpp.swp", "src/.settings/a.json", "README.md")

with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    for name in (*program, *ignored):
        path = root / "source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(program.get(name, b"ignored"))
    subprocess.run([
        cmake, f"-DSOURCE_DIR={root / 'source'}",
        f"-DTEMPLATE={source / 'cmake/build_info.hpp.in'}",
        f"-DOUTPUT={root / 'build_info.hpp'}",
        "-P", source / "cmake/capture_source_provenance.cmake"], check=True)
    header = (root / "build_info.hpp").read_text()

lines = "".join(f"{name} {hashlib.sha256(program[name]).hexdigest()}\n" for name in sorted(program))
expected = hashlib.sha256(lines.encode()).hexdigest()
if f'SOURCE_DIGEST = "{expected}"' not in header:
    sys.exit("FAIL: the rendered digest is not that of the program files:\n" + header)

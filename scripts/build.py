"""Package only the paper inputs. Compile a freshly unpacked source archive."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
RELEASE = ROOT / "output" / "pdf"
ALLOWED = re.compile(
    r"(?:00README\.json|[a-zA-Z0-9-]+\.tex|figures/[a-zA-Z0-9-]+\.pdf)\Z"
)
INCLUDE = re.compile(r"\\(input|includegraphics)(?:\[[^]]*\])?\{([^}]+)\}")


def inputs(source=PAPER):
    pending = ["main.tex"]
    if (source / "00README.json").exists():
        pending.append("00README.json")
    content = {}
    while pending:
        name = pending.pop()
        if name in content:
            continue
        if not ALLOWED.fullmatch(name):
            raise ValueError(f"unexpected file requested by TeX: {name}")
        path = source / name
        if not path.resolve().is_relative_to(source.resolve()) or path.is_symlink():
            raise ValueError("only local regular files")
        data = path.read_bytes()
        if name.endswith(".tex"):
            s = data.decode()
            if any(
                m in s
                for m in (
                    "/Users/",
                    "/private/",
                    "/home/",
                    "\\write18",
                    "\\immediate",
                    "\\openout",
                )
            ):
                raise ValueError("non-portable source")
            for kind, item in INCLUDE.findall(s):
                suffix = ".tex" if kind == "input" else ".pdf"
                pending.append(item if item.endswith(suffix) else item + suffix)
        elif name == "00README.json":
            if json.loads(data) != {
                "spec_version": 1,
                "process": {"compiler": "xelatex"},
                "sources": [{"filename": "main.tex", "usage": "toplevel"}],
            }:
                raise ValueError("invalid source or arXiv compiler selection")
        elif not data.startswith(b"%PDF-"):
            raise ValueError(name)
        content[name] = data
    return content


def pack(files):
    buff = io.BytesIO()
    with tarfile.open(fileobj=buff, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = info.uid = info.gid = 0
            archive.addfile(info, io.BytesIO(data))
    compressed = io.BytesIO()
    with gzip.GzipFile(
        fileobj=compressed, mode="wb", filename="", mtime=0, compresslevel=9
    ) as output:
        output.write(buff.getvalue())
    return compressed.getvalue()


def unpack(payload, folder):
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for f in archive.getmembers():
            if not f.isfile() or not ALLOWED.fullmatch(f.name):
                raise ValueError("unexpected archive member")
            dest = folder / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as output:
                output.write(archive.extractfile(f).read())


def compile_tex(folder, engine, bundle):
    env = os.environ.copy()
    env.setdefault("SOURCE_DATE_EPOCH", "1797379200")
    if engine in ("pdflatex", "xelatex"):
        cmd = [
            engine,
            "-halt-on-error",
            "-file-line-error",
            "-no-shell-escape",
            "-interaction=nonstopmode",
            "main.tex",
        ]
        passes = 3
    else:
        cmd = ["tectonic", "--keep-logs", "--keep-intermediates"]
        env.setdefault("TECTONIC_CACHE_DIR", str(ROOT / ".cache" / "tex"))
        if bundle:
            cmd += ["--only-cached", "--bundle", str(bundle.resolve())]
        cmd.append("main.tex")
        passes = 1
    for _ in range(passes):
        proc = subprocess.run(
            cmd,
            check=False,
            cwd=folder,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        (folder / "compiler.txt").write_text(proc.stdout)
        if proc.returncode:
            raise RuntimeError(proc.stdout[-2750:])
    log = (folder / "main.log").read_text(errors="replace")
    issues = [
        line
        for line in log.splitlines()
        if re.search(
            r"Overfull \\[hv]box|Missing character|undefined references|Citation .*undefined|Reference .*undefined|Label\(s\) may have changed|multiply defined|^! ",
            line,
        )
    ]
    if issues:
        raise RuntimeError("Check the TeX log\n" + "\n".join(issues))
    pdf = (folder / "main.pdf").read_bytes()
    if not pdf.startswith(b"%PDF-") or b"%%EOF" not in pdf[-128:]:
        raise ValueError("bad PDF")
    return pdf


def publish(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    assert path.read_bytes() == data
    print(hashlib.sha256(data).hexdigest(), path.relative_to(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=("tectonic", "pdflatex", "xelatex"))
    p.add_argument(
        "--bundle", type=Path, help="local Tectonic resources for offline compilation"
    )
    p.add_argument(
        "--render",
        action="store_true",
        help="render every page for visual review with Poppler",
    )
    a = p.parse_args()
    engine = a.engine or (
        "tectonic"
        if a.bundle
        else next(
            (
                name
                for name in ("xelatex", "tectonic", "pdflatex")
                if shutil.which(name)
            ),
            "",
        )
    )
    if not engine:
        p.error("install XeLaTeX, Tectonic or pdfLaTeX")
    files = inputs()
    data = pack(files)
    tmp = ROOT / "tmp" / "pdfs"
    tmp.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(prefix="build-", dir=tmp))
    print("Fresh build in", folder.relative_to(ROOT), flush=True)
    source = folder / "verifier-repair-source.tar.gz"
    source.write_bytes(data)
    unpack(source.read_bytes(), folder)
    if inputs(folder) != files:
        raise ValueError("unpacked sources differ")
    pdf = compile_tex(folder, engine, a.bundle)
    if a.render:
        subprocess.run(
            ["pdftoppm", "-r", "115", "-png", "main.pdf", "page"],
            cwd=folder,
            check=True,
        )
        pages = list(folder.glob("page-*.png"))
        if not pages:
            raise RuntimeError("empty render")
        print(len(pages), "pages rendered")
    publish(RELEASE / source.name, source.read_bytes())
    publish(RELEASE / "verifier-repair.pdf", pdf)
    print("Bundle members", *sorted(files))


if __name__ == "__main__":
    main()

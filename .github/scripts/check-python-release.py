"""Validate Python release artifacts without executing archive contents, then smoke-test the installed wheel."""

import argparse
import importlib.metadata
import json
import math
from email.parser import BytesParser
from pathlib import Path
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_version(version, root):
    workspace = tomllib.loads((root / "Cargo.toml").read_text())
    project = tomllib.loads((root / "crates/popsam-py/pyproject.toml").read_text())
    require(workspace["workspace"]["package"]["version"] == version, "Rust workspace version mismatch")
    require(project["project"]["name"] == "popsam", "Unexpected Python project")
    require(project["project"]["version"] == version, "Python package version mismatch")
    require(project["project"]["requires-python"] == ">=3.9", "Python support changed")
    require(project["project"]["license"] == "MIT", "License changed")


def check_metadata(data, version):
    meta = BytesParser().parsebytes(data)
    require(meta["Name"] == "popsam" and meta["Version"] == version, "Distribution identity mismatch")
    require(meta["Requires-Python"] == ">=3.9", "Unexpected Python requirement")
    require(meta["License-Expression"] == "MIT", "MIT expression missing")
    require("LICENSE" in meta.get_all("License-File", []), "License file metadata missing")


def check_artifacts(version, root, dist):
    check_version(version, root)
    whl = dist / f"popsam-{version}-cp39-abi3-manylinux_2_39_x86_64.whl"
    sdist = dist / f"popsam-{version}.tar.gz"
    require(set(dist.iterdir()) == {whl, sdist}, "Expected exactly one wheel and one source distribution")
    require(all(p.is_file() and not p.is_symlink() for p in (whl, sdist)), "Artifacts must be regular files")
    license_bytes = (root / "LICENSE").read_bytes()
    prefix = f"popsam-{version}.dist-info/"
    with zipfile.ZipFile(whl) as archive:
        check_metadata(archive.read(prefix + "METADATA"), version)
        require(archive.read(prefix + "licenses/LICENSE") == license_bytes, "Wheel license differs")
        wheel_meta = archive.read(prefix + "WHEEL").decode()
        require("Tag: cp39-abi3-manylinux_2_39_x86_64" in wheel_meta, "Expected platform tag missing")
        require("popsam/popsam.abi3.so" in archive.namelist(), "Native wheel extension missing")
    prefix = f"popsam-{version}/"
    with tarfile.open(sdist) as archive:
        def read(name):
            info = archive.getmember(prefix + name)
            require(info.isfile(), f"Non-regular archive member: {name}")
            with archive.extractfile(info) as file:
                return file.read()
        check_metadata(read("PKG-INFO"), version)
        require(read("LICENSE") == license_bytes, "Source distribution license differs")
        # Maturin rewrites workspace membership and manifest paths when making an sdist.
        # Verify the application source bytes and exact dependency lock instead.
        # Cargo/Maturin remove CLI-only packages when rewriting workspace membership.
        # Every remaining entry must be identical to its reviewed lockfile entry;
        # the locked build from the sdist verifies the resulting graph is complete.
        reviewed = tomllib.loads((root / "Cargo.lock").read_text())
        packaged = tomllib.loads(read("Cargo.lock").decode())
        def identity(entry):
            return entry["name"], entry["version"], entry.get("source")
        expected = {identity(entry): entry for entry in reviewed["package"]}
        require(packaged["version"] == reviewed["version"], "Lockfile format changed")
        actual = packaged["package"]
        require(len({identity(entry) for entry in actual}) == len(actual), "Duplicate lock entries")
        for entry in actual:
            require(expected.get(identity(entry)) == entry, f"Unreviewed dependency: {entry['name']}")
        require({(entry["name"], entry["version"]) for entry in actual}.issuperset({("popsam-core", version), ("popsam-py", version)}), "Python workspace lock entries missing")
        for crate in ("popsam-core", "popsam-py"):
            for path in (root / "crates" / crate / "src").rglob("*"):
                if path.is_file():
                    require(read(path.relative_to(root).as_posix()) == path.read_bytes(), f"Source mismatch: {path.name}")
    print("Wheel and source distribution identity, ABI, MIT license, dependency lock, and application source verified")


def check_inference(version, cli, model):
    import popsam

    require(importlib.metadata.version("popsam") == version, "Installed wheel version mismatch")
    texts = [
        "Product quality is excellent.", "The product is very robust.",
        "Die Lieferung war langsam.", "La livraison a été lente.",
        "包装很好，产品不错。", "Pelayanan pelanggan sangat membantu.",
        "الدعم الفني مفيد للغاية.",
        "Die Rücksendung war schwierig. " + "Ein längerer Testtext. " * 80,
    ]
    records = [{"id": str(i), "text": text} for i, text in enumerate(texts)]
    model_args = {
        "config_file": str(model / "config.json"),
        "tokenizer_file": str(model / "tokenizer.json"),
        "weights_file": str(model / "model.safetensors"),
    }
    with tempfile.TemporaryDirectory() as temp_dir:
        input_path = Path(temp_dir) / "multilingual.jsonl"
        input_path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
        args = [str(cli), "embed-elect", "--input", str(input_path), "--format", "jsonl",
                "--report-last-k", "3", "--max-length", "128", "--seed", "42"]
        for key, value in model_args.items():
            args += ["--" + key.replace("_", "-"), value]
        a = json.loads(subprocess.check_output(args, text=True, timeout=180))
    b = popsam.elect_texts_local(
        [popsam.PyInputRecord(record["id"], record["text"]) for record in records],
        report_last_k=3, max_length=128, seed=42, **model_args,
    )
    for key in ("winner_id", "representative_ids", "all_ranked_ids", "rounds", "candidate_best_results"):
        require(a[key] == b[key], f"CLI/Python election mismatch: {key}")
    require(a["representative_ids"] == ["0", "3", "5"], "Regression fixture representatives changed")
    require(len(a["embeddings"]) == len(b["embeddings"]) == 8, "Missing embeddings")
    max_delta = 0.0
    for x, y in zip(a["embeddings"], b["embeddings"]):
        require(x["id"] == y["id"], "Embedding identifiers differ")
        require(len(x["embedding"]) == len(y["embedding"]) == 384, "Embedding dimension changed")
        require(all(math.isfinite(z) for z in x["embedding"] + y["embedding"]), "Non-finite embedding")
        max_delta = max(max_delta, max(abs(i - j) for i, j in zip(x["embedding"], y["embedding"])))
    require(max_delta < 1e-6, f"CLI/Python embedding mismatch: {max_delta}")
    print(f"Pinned multilingual model: 8 × 384 embeddings, matching elections, max absolute difference {max_delta:g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="check", required=True)
    for name in ("version", "artifacts"):
        cmd = sub.add_parser(name)
        cmd.add_argument("version")
        cmd.add_argument("root", type=Path)
        if name == "artifacts":
            cmd.add_argument("dist", type=Path)
    cmd = sub.add_parser("inference")
    cmd.add_argument("version")
    cmd.add_argument("cli", type=Path)
    cmd.add_argument("model", type=Path)
    args = parser.parse_args()
    if args.check == "version":
        check_version(args.version, args.root)
    elif args.check == "artifacts":
        check_artifacts(args.version, args.root, args.dist)
    else:
        check_inference(args.version, args.cli, args.model)


if __name__ == "__main__":
    main()

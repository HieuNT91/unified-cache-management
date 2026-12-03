#!/usr/bin/env python3
"""Mirror one Hugging Face repo revision into a plain directory with curl only.

No huggingface_hub client: the hub client hangs silently on this network.
Lists files through the public tree API, downloads each with `curl -C -`
(resume + retry), then verifies size and, for LFS files, sha256 == lfs.oid.

Usage:
  hf_curl_download.py --kind model|dataset --repo ORG/NAME [--rev main]
                      --dest DIR [--include REGEX] [--jobs 8] [--verify-only]
Token (for gated repos) is read from $HF_TOKEN_FILE or $HF_HOME/token; it is
never printed.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile


def token():
    path = os.environ.get("HF_TOKEN_FILE") or os.path.join(os.environ.get("HF_HOME", ""), "token")
    return open(path).read().strip() if os.path.isfile(path) else None


def auth_args(tok):
    return ["-H", f"Authorization: Bearer {tok}"] if tok else []


def list_tree(kind, repo, rev, tok):
    url = f"https://huggingface.co/api/{kind}s/{repo}/tree/{rev}?recursive=true&limit=1000"
    files = []
    with tempfile.TemporaryDirectory() as td:
        hdr, body = os.path.join(td, "h"), os.path.join(td, "b")
        while url:
            subprocess.run(["curl", "-sSL", "--retry", "5", "--max-time", "180", *auth_args(tok),
                            "-D", hdr, "-o", body, url], check=True)
            page = json.load(open(body))
            if isinstance(page, dict):
                sys.exit(f"tree API error: {page}")
            files += [x for x in page if x["type"] == "file"]
            m = re.search(r'<([^>]+)>; rel="next"', open(hdr).read())
            url = m.group(1) if m else None
    return files


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def check(entry, dest):
    path = os.path.join(dest, entry["path"])
    if not os.path.isfile(path) or os.path.getsize(path) != entry["size"]:
        return "size"
    oid = (entry.get("lfs") or {}).get("oid")
    if oid and sha256(path) != oid:
        return "sha256"
    return None


def fetch(entry, kind, repo, rev, dest, tok):
    path = os.path.join(dest, entry["path"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.isfile(path) and os.path.getsize(path) == entry["size"]:
        return entry["path"], check(entry, dest)
    if os.path.isfile(path) and os.path.getsize(path) > entry["size"]:
        os.remove(path)
    prefix = "datasets/" if kind == "dataset" else ""
    url = f"https://huggingface.co/{prefix}{repo}/resolve/{rev}/{entry['path']}"
    for _ in range(20):
        r = subprocess.run(["curl", "-sSL", "-C", "-", "--retry", "10", "--retry-delay", "5",
                            "--speed-limit", "10000", "--speed-time", "120",
                            *auth_args(tok), "-o", path, url])
        if os.path.isfile(path) and os.path.getsize(path) == entry["size"]:
            break
        if r.returncode == 33:  # server refused range: restart the file
            os.remove(path)
    return entry["path"], check(entry, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["model", "dataset"], required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--rev", default="main")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--include", default=None)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()

    tok = token()
    files = list_tree(a.kind, a.repo, a.rev, tok)
    if a.include:
        files = [f for f in files if re.search(a.include, f["path"])]
    os.makedirs(a.dest, exist_ok=True)
    json.dump({"repo": a.repo, "kind": a.kind, "rev": a.rev, "files": files},
              open(os.path.join(a.dest, ".hf_manifest.json"), "w"))
    total = sum(f["size"] for f in files)
    print(f"{a.repo}@{a.rev}: {len(files)} files, {total / 1e9:.2f} GB -> {a.dest}", flush=True)

    bad = []
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        if a.verify_only:
            futs = {ex.submit(check, f, a.dest): f["path"] for f in files}
            results = ((futs[fu], fu.result()) for fu in cf.as_completed(futs))
        else:
            futs = [ex.submit(fetch, f, a.kind, a.repo, a.rev, a.dest, tok) for f in files]
            results = (fu.result() for fu in cf.as_completed(futs))
        for i, (p, err) in enumerate(results, 1):
            if err:
                bad.append((p, err))
                print(f"[BAD {err}] {p}", flush=True)
            if i % 200 == 0 or i == len(files):
                print(f"  {i}/{len(files)} checked, {len(bad)} bad", flush=True)
    if bad:
        sys.exit(f"CÒN {len(bad)} FILE HỎNG — chạy lại lệnh để resume")
    print("OK all files verified (size + sha256 for LFS)")


if __name__ == "__main__":
    main()

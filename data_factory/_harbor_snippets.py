"""Sealed baseline snapshot and tiny Harbor verifier entrypoint."""

BASELINE_SNAPSHOT = r"""#!/usr/bin/env python3
import hashlib, json, os, stat


HOME, VENDOR, SCRATCH = "/home/omarchy", "/usr/share/omarchy", ("/tmp", "/var/tmp", "/dev/shm")


def visit(path, out):
    s = os.lstat(path)
    if stat.S_ISDIR(s.st_mode):
        stamp = (s.st_uid, s.st_gid) if path == HOME else (s.st_mode, s.st_uid, s.st_gid)
    else:
        stamp = (s.st_mode, s.st_uid, s.st_gid, s.st_size, int(s.st_mtime))
    h = hashlib.sha256(repr(stamp).encode())
    if stat.S_ISLNK(s.st_mode):
        h.update(os.fsencode(os.readlink(path)))
    elif stat.S_ISREG(s.st_mode):
        opener = lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
        with open(path, "rb", opener=opener) as fh:
            while chunk := fh.read(262144):
                h.update(chunk)
    elif stat.S_ISDIR(s.st_mode):
        for name in sorted(os.listdir(path)):
            visit(os.path.join(path, name), out)
    out[path] = h.hexdigest()


def snap(root):
    out = {}
    visit(root, out)
    return out


def digest(root):
    payload = json.dumps(snap(root), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


print(json.dumps({
    "home": snap(HOME),
    "vendor": digest(VENDOR),
    "scratch": [digest(p) for p in SCRATCH],
}, sort_keys=True))"""

LOCAL_RUNNER_TEST = r"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
printf '0\n' > /logs/verifier/reward.txt
chmod 0600 /logs/verifier/reward.txt
cd /tmp
ROOT="${OMARCHY_GYM_ROOT:-/var/lib/gym-verify/gym}"
if [ -z "${OMARCHY_GYM_ROOT:-}" ] || [ ! -d "$ROOT" ]; then
  rm -rf "$ROOT" && mkdir -p "$ROOT" && chmod 700 "$ROOT"
  tar --no-same-owner -xJf /tests/gym.tar.xz -C "$ROOT"
  chown -R root:root "$ROOT"
fi
exec env -i PATH=/usr/bin:/bin HOME=/home/omarchy LANG=C.UTF-8 LC_ALL=C.UTF-8 \
  PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMARCHY_GYM_ROOT="$ROOT" \
  /usr/bin/python3 -I -P -B "$ROOT/core/harbor_verify.py"
"""

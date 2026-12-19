# omarchy-sandbox:4.6

Reproducible, digest-pinned Arch Linux base image with Omarchy **4.6.0-1**, built for `omarchy-rl` (50 procedural families / Harbor release) and `omarchy-bench` (143 held-out Harbor tasks).

## Image identity (this build)

| Item | Value |
|---|---|
| Local tag | `omarchy-sandbox:4.6` |
| OCI image index digest (`docker image inspect .Id`) | `sha256:c8e72c974da7fcff2dc3d8f304f1381efa8395787938e869ba392884ef87df57` |
| `linux/amd64` manifest digest (BuildKit) | `sha256:9ff124a92d5dd071f655e87c1449445660df02ce91439fd5f2daff5db4725763` |
| Config blob digest | `sha256:39673cedc8c20b1499e3f8b704500281fe3003a74f4e7963dab46717eb4ef8a7` |
| Image size | 4,039,932,584 bytes (~3.76 GiB) |
| Built | 2026-12-18 (build host local time) |
| Base image | `archlinux@sha256:41533ff3bb032b592d715e3b9cb77853bb2135778af096eb618cec6e80eac08c` |

Attestation manifest: `sha256:a93366798a4e45a613b7dc4a691b9ecb9dfcef3b3693c5964d055d29292854ff`. Re-building on another day can keep filesystem contents/vendor hashes identical but change the OCI digest due to config timestamps/attestations.

## Pinned inputs

Arch repositories are pinned to the Arch Linux Archive snapshot `2026/12/04`:

```text
Server = https://archive.archlinux.org/repos/2026/12/04/$repo/os/$arch
```

Current `extra` ships `hyprgraphics 0.8.0-1` (`libhyprgraphics.so=7-64`), while Omarchy stable `hyprland 0.57.2-12.1` needs `libhyprgraphics.so=6-64`; the snapshot has `hyprgraphics 0.7.0-1`. Override `ARCH_ARCHIVE_DATE` to change it.
All five Omarchy packages are SHA-256 pinned (downloaded from `https://pkgs.omarchy.org/stable/x86_64/` or staged from a local cache):

| Package | Version | SHA-256 |
|---|---|---|
| `omarchy-keyring` | 20261203-1 | `ff593d83b09465e7424e7d1f7be8a4892e9ddd677d95ffb849d2f4c9a896ad95` |
| `omarchy` | 4.6.0-1 | `1ff1aff29d8b2ea33c1267c6998f3192f44cddb3a04924469c4964942bae5091` |
| `omarchy-settings` | 4.6.0-1 | `f9626d25a57adfa1934e0dc5a296a29458be1ff62eee066f33ff27015344bc36` |
| `omarchy-themes-backgrounds` | 2026.12.01-1 | `3e13538737a8f27b29a99a5c2c9144b24dced74118f5954d99c256115844ef21` |
| `omarchy-themes-intros` | 2026.12.03-1 | `1a439995aada1fe2095ae29a23453e70819d927eac630dc6b430b88620eec7f7` |

The Omarchy repo is placed **before** `[core]`/`[extra]` so its patched builds of `hyprland` (`0.57.2-12.1`) and `quickshell` (`0.3.2.r7.g2b4501a-15`) win. `omarchy-keyring` is bootstrapped from its verified package, then `pacman-key --populate omarchy` trusts it. Installing unrelated Omarchy packages (`omarchy-themes-loops`, `omarchy-local-ai`, `omarchy-nvim`) changes the vendor tree hash and is intentionally excluded.

## Build

```bash
cd docker/omarchy-sandbox
./build.sh                 # auto: exact local cache if complete, else pinned download
./build.sh --local-cache   # require exact cached packages (default /var/cache/pacman/pkg)
./build.sh --online        # clean pinned download from pkgs.omarchy.org
./build.sh --no-cache      # force docker build --no-cache
./build.sh --tag my:tag    # override tag (default omarchy-sandbox:4.6)
```

`OMARCHY_PKG_CACHE=/path/to/cache ./build.sh --local-cache` overrides the cache path. `docker build -f docker/omarchy-sandbox/Dockerfile docker/omarchy-sandbox` also works directly (pinned online downloads with no staged packages). `build.sh` stages/verifies packages under `packages/` (bind-mounted, never COPYed), compiles/stages `tools/omarchy-snap.c` via `tools/Makefile`, and removes staging files on exit. BuildKit cache mounts keep downloads out of image layers. An independent `--online` build passed all assertions and both vendor hashes.

## What is in the image

- Arch Linux `base` from the pinned digest; user `omarchy` (`uid=1000`, `gid=1000`, home `/home/omarchy`, stock `/etc/skel`); `C.UTF-8`/`en_US.utf8`.
- Tools: `python`/`python3`, `python-pytest`, `python-yaml`, `lua`, `jq`, `git`, `perl`, `perl-yaml-libyaml`, `perl-json`, `nftables`, `openssl`, `tmux`, `systemd`, `inotify-tools`, `bubblewrap`, `qt6-declarative`, `hyprland`, `quickshell`, `foot`, `hyprsunset`, `util-linux`, `procps-ng`, `iproute2`, `tar`, `gzip`, `diffutils`, `grep`, `sed`, `gawk`, `findutils`, `coreutils`, `curl`, `socat`, `bats`, `openssh`, `desktop-file-utils`, `xdg-utils`, `nodejs`, `npm`, `dbus`, `sudo`, `gettext`, `m4`, `which`, `file`, `unzip`.
- `/usr/local/bin/omarchy-snap` (`root:root`, 0755) when staged by `build.sh`; otherwise the build logs and uses the pure-Python snapshot fallback. `/etc/pacman.conf` plus sync databases are retained; pacman/download caches and build staging files are not committed to the final image.

## Verification

```bash
id omarchy                                   # uid=1000(omarchy) gid=1000(omarchy)
pacman -Q omarchy                            # omarchy 4.6.0-1
pacman -Qkk omarchy                          # 3296 total files, 0 altered files
LC_ALL=C /usr/bin/tar --sort=name --format=gnu --mtime=@0 --numeric-owner -cf - -C / usr/share/omarchy | sha256sum
# ddb5a97eaec67a76509f34740ce19ec811a59fe1afc6d6f4f0aa3d69f0a14653  -
LC_ALL=C /usr/bin/tar --sort=name --format=gnu --numeric-owner --mtime=@0 -cf - -C /usr/share omarchy | sha256sum
# 03b05682b4da9e1659cebdde0a1eb73d97460a5a22bf02ee518f1ecfe03d6846  -
```

The build asserts `omarchy 4.6.0-1`, `0 altered files`, and both vendor hashes; they match `omarchy-rl` (`VENDOR`) and `omarchy-bench` v2-hard. Checked tools: Python 3.14.10, pytest 9.2.0, python-yaml 6.0.4, Lua 5.5.1, jq 1.8.2, git 2.56.1, perl 5.44.0, node 26.13.1, npm 12.2.3, Qt 6.12.1 (`qml6`; `qml` is not shipped, `qmltestrunner` is at `/usr/lib/qt6/bin/qmltestrunner`), Hyprland 0.57.2-12.1, Quickshell 0.3.2, foot 1.28.0-2, hyprsunset 0.4.0-3, bwrap 0.13.1, nftables 1.1.7, tmux 3.8, OpenSSL 4.1.1, systemd 262.2-1, util-linux 2.42.4, procps-ng 4.0.7, inotify-tools 4.26.291, OpenSSH 10.6p2, bats 1.14.0, and the `omarchy` CLI plus 687 `omarchy*` binaries under `/usr/share/omarchy/bin/`. `make` is not included; v4-hard tasks needing Go, Node, Bun, or m4 copy those toolchains in their task Dockerfiles. `bwrap` needs `--security-opt seccomp=unconfined` under Docker's default seccomp (host with `kernel.unprivileged_userns_clone=1`).

Recorded checks: all 50 `omarchy-rl` families tier 1 passed (100 verifications); 25/25 cross-track controls (tiers 1 and 4) passed untouched=0 / oracle=1; 8/8 selected `omarchy-bench` fresh-container dirty=0 / clean=1 checks passed across v1-core/v2-hard/v3-real/v4-hard. `omarchy` post-install hooks emit expected non-fatal boot/EFI warnings; package-state and vendor assertions gate success. `packages/` contains only `.gitkeep` in git; no package binaries are tracked.

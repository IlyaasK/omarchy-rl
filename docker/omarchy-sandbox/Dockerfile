# syntax=docker/dockerfile:1
# Reproducible Omarchy 4.6.0-1 sandbox base (x86_64 only).
# Arch repos are pinned to the 2026-12-04 snapshot because current extra
# hyprgraphics 0.8.0 (so=7) conflicts with Omarchy hyprland 0.57.2-12.1 (so=6).
# The Omarchy repo is placed before [core]/[extra] so its patched packages win.
# Layers: 1 mirror+keyring+exact pkg cache, 2 tools+locale,
# 3 exact Omarchy packages+vendor hashes+snap+user+cleanup.
# Build with ./build.sh (stages packages and compiles omarchy-snap).
FROM archlinux@sha256:41533ff3bb032b592d715e3b9cb77853bb2135778af096eb618cec6e80eac08c

ARG ARCH_ARCHIVE_DATE=2026/12/04
ARG OMARCHY_STABLE_URL=https://pkgs.omarchy.org/stable
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

# Layer 1: pinned Arch mirror, Omarchy keyring, verified exact-package cache.
RUN --mount=type=bind,source=packages,target=/tmp/local-packages \
    --mount=type=cache,target=/var/cache/pacman/pkg,sharing=locked \
    --mount=type=cache,target=/var/cache/omarchy-exact,id=omarchy-exact-packages,sharing=locked \
    <<'EOF'
set -euo pipefail
if [ "$(uname -m)" != x86_64 ]; then
  echo "ERROR: omarchy-sandbox:4.6 requires linux/amd64 (got $(uname -m))" >&2
  exit 1
fi
cat > /etc/pacman.d/mirrorlist <<ML
Server = https://archive.archlinux.org/repos/${ARCH_ARCHIVE_DATE}/\$repo/os/\$arch
ML
awk '
  /^\[core\]/ && !done {
    print "[omarchy]"
    print "SigLevel = Required DatabaseOptional"
    print "Server = https://pkgs.omarchy.org/stable/$arch"
    print ""
    done=1
  }
  {print}
' /etc/pacman.conf > /etc/pacman.conf.new
mv /etc/pacman.conf.new /etc/pacman.conf
cat > /usr/local/lib/omarchy-fetch-pinned.sh <<'FETCH'
#!/bin/bash
set -euo pipefail
pkgdir="${1:?usage: omarchy-fetch-pinned.sh PKGDIR [LOCALDIR]}"
localdir="${2:-/tmp/local-packages}"
mkdir -p "$pkgdir"
fetch_pinned() {
  local name="$1" sha="$2" dest="$pkgdir/$1"
  if [ ! -f "$dest" ] || ! printf '%s  %s\n' "$sha" "$dest" | sha256sum -c - >/dev/null 2>&1; then
    if [ -f "$localdir/$name" ]; then cp "$localdir/$name" "$dest"
    else curl -fsSL --retry 3 --connect-timeout 20 \
      "https://pkgs.omarchy.org/stable/x86_64/$name" -o "$dest"; fi
  fi
  printf '%s  %s\n' "$sha" "$dest" | sha256sum -c -
}
fetch_pinned omarchy-keyring-20261203-1-any.pkg.tar.zst ff593d83b09465e7424e7d1f7be8a4892e9ddd677d95ffb849d2f4c9a896ad95
fetch_pinned omarchy-4.6.0-1-x86_64.pkg.tar.zst 1ff1aff29d8b2ea33c1267c6998f3192f44cddb3a04924469c4964942bae5091
fetch_pinned omarchy-settings-4.6.0-1-x86_64.pkg.tar.zst f9626d25a57adfa1934e0dc5a296a29458be1ff62eee066f33ff27015344bc36
fetch_pinned omarchy-themes-backgrounds-2026.12.01-1-any.pkg.tar.zst 3e13538737a8f27b29a99a5c2c9144b24dced74118f5954d99c256115844ef21
fetch_pinned omarchy-themes-intros-2026.12.03-1-any.pkg.tar.zst 1a439995aada1fe2095ae29a23453e70819d927eac630dc6b430b88620eec7f7
FETCH
chmod 0755 /usr/local/lib/omarchy-fetch-pinned.sh
/usr/local/lib/omarchy-fetch-pinned.sh /var/cache/omarchy-exact /tmp/local-packages
# Trust Omarchy only after installing its SHA-256-verified keyring package.
cp /etc/pacman.conf /tmp/pacman-unsig.conf
sed -E -i 's/^SigLevel.*/SigLevel = Never/' /tmp/pacman-unsig.conf
pacman-key --init >/dev/null 2>&1 || true
pacman -U --noconfirm --config /tmp/pacman-unsig.conf \
  /var/cache/omarchy-exact/omarchy-keyring-20261203-1-any.pkg.tar.zst >/dev/null
pacman-key --populate omarchy >/dev/null
rm -f /tmp/pacman-unsig.conf
EOF

# Layer 2: system tools + en_US.UTF-8 locale (pacman cache is mounted, not baked).
RUN --mount=type=cache,target=/var/cache/pacman/pkg,sharing=locked \
    <<'EOF'
set -euo pipefail
pacman_retry() {
  local n rc=1
  for n in 1 2 3 4 5; do "$@" && return 0; rc=$?; echo "WARN: pacman attempt $n failed (rc=$rc); retrying..." >&2; sleep 3; done
  return "$rc"
}
pacman_retry pacman -Sy --noconfirm
pacman_retry pacman -S --needed --noconfirm \
  python python-pytest python-yaml \
  lua jq git perl perl-yaml-libyaml perl-json \
  nftables openssl tmux systemd inotify-tools bubblewrap \
  qt6-declarative hyprland quickshell foot hyprsunset \
  util-linux procps-ng iproute2 \
  tar gzip diffutils grep sed gawk findutils coreutils \
  curl socat bats openssh desktop-file-utils xdg-utils \
  nodejs npm dbus sudo gettext m4 which file unzip
sed -i 's/^#en_US.UTF-8 UTF-8/en_US.UTF-8 UTF-8/' /etc/locale.gen
grep -q '^en_US.UTF-8 UTF-8' /etc/locale.gen || echo 'en_US.UTF-8 UTF-8' >> /etc/locale.gen
locale-gen
EOF

# Layer 3: exact Omarchy packages, vendor hashes, snap install, user, cleanup.
RUN --mount=type=bind,source=.,target=/ctx \
    --mount=type=cache,target=/var/cache/pacman/pkg,sharing=locked \
    --mount=type=cache,target=/var/cache/omarchy-exact,id=omarchy-exact-packages,sharing=locked \
    <<'EOF'
set -euo pipefail
/usr/local/lib/omarchy-fetch-pinned.sh /var/cache/omarchy-exact /ctx/packages
pacman_retry() {
  local n rc=1
  for n in 1 2 3 4 5; do "$@" && return 0; rc=$?; echo "WARN: pacman attempt $n failed (rc=$rc); retrying..." >&2; sleep 3; done
  return "$rc"
}
pacman_retry pacman -U --noconfirm \
  /var/cache/omarchy-exact/omarchy-4.6.0-1-x86_64.pkg.tar.zst \
  /var/cache/omarchy-exact/omarchy-settings-4.6.0-1-x86_64.pkg.tar.zst \
  /var/cache/omarchy-exact/omarchy-themes-backgrounds-2026.12.01-1-any.pkg.tar.zst \
  /var/cache/omarchy-exact/omarchy-themes-intros-2026.12.03-1-any.pkg.tar.zst
test "$(pacman -Q omarchy)" = "omarchy 4.6.0-1"
pacman -Qkk omarchy 2>&1 | tee /tmp/qkk.txt
grep -q '0 altered files' /tmp/qkk.txt
rl_hash="$(LC_ALL=C /usr/bin/tar --sort=name --format=gnu --mtime=@0 --numeric-owner -cf - -C / usr/share/omarchy | sha256sum | cut -d' ' -f1)"
bench_hash="$(LC_ALL=C /usr/bin/tar --sort=name --format=gnu --numeric-owner --mtime=@0 -cf - -C /usr/share omarchy | sha256sum | cut -d' ' -f1)"
test "$rl_hash" = "ddb5a97eaec67a76509f34740ce19ec811a59fe1afc6d6f4f0aa3d69f0a14653"
test "$bench_hash" = "03b05682b4da9e1659cebdde0a1eb73d97460a5a22bf02ee518f1ecfe03d6846"
echo "vendor hash verified: rl=$rl_hash bench=$bench_hash"
# Optional binary staged by ./build.sh; otherwise use pure-Python fallback.
if [ -f /ctx/omarchy-snap ] && [ ! -L /ctx/omarchy-snap ]; then
  /usr/bin/install -o 0 -g 0 -m 0755 /ctx/omarchy-snap /usr/local/bin/omarchy-snap
else
  echo "omarchy-snap binary not staged; using pure-Python snapshot fallback" >&2
fi
groupadd -g 1000 omarchy
useradd -m -k /etc/skel -u 1000 -g omarchy -d /home/omarchy -s /bin/bash omarchy
install -d -o 1000 -g 1000 -m 0755 /home/omarchy
rm -f /usr/local/lib/omarchy-fetch-pinned.sh /tmp/qkk.txt /tmp/*.log /tmp/pacman-unsig.conf
EOF

USER root
WORKDIR /home/omarchy
ENV HOME=/home/omarchy \
    OMARCHY_PATH=/usr/share/omarchy \
    LANG=C.UTF-8
ENTRYPOINT []
CMD ["sleep", "infinity"]

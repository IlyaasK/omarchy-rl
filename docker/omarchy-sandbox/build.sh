#!/usr/bin/env bash
# Build omarchy-sandbox:4.6 with cached BuildKit layers.
# Modes:
#   ./build.sh                 # auto: exact local cache if complete, else pinned download
#   ./build.sh --local-cache   # require exact cached packages (no network for Omarchy pkgs)
#   ./build.sh --online        # clean pinned download from pkgs.omarchy.org
#   ./build.sh --no-cache      # pass --no-cache to docker build
#   ./build.sh --tag NAME      # override tag (default omarchy-sandbox:4.6)
# Local packages come from $OMARCHY_PKG_CACHE (default /var/cache/pacman/pkg),
# staged under packages/ (bind-mounted, never COPYed), and removed on exit.
# tools/omarchy-snap.c is compiled/staged temporarily for optional image install.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CACHE_DIR="${OMARCHY_PKG_CACHE:-/var/cache/pacman/pkg}"
TAG="omarchy-sandbox:4.6"
MODE="auto"; NO_CACHE=0
usage() {
  sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}
while (($#)); do
  case "$1" in
    --local-cache) MODE="local" ;;
    --online) MODE="online" ;;
    --no-cache) NO_CACHE=1 ;;
    --tag|-t) shift; TAG="${1:?missing tag}" ;;
    -h|--help) usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 2 ;;
  esac
  shift
done
PACKAGES=(
  "omarchy-keyring-20261203-1-any.pkg.tar.zst:ff593d83b09465e7424e7d1f7be8a4892e9ddd677d95ffb849d2f4c9a896ad95"
  "omarchy-4.6.0-1-x86_64.pkg.tar.zst:1ff1aff29d8b2ea33c1267c6998f3192f44cddb3a04924469c4964942bae5091"
  "omarchy-settings-4.6.0-1-x86_64.pkg.tar.zst:f9626d25a57adfa1934e0dc5a296a29458be1ff62eee066f33ff27015344bc36"
  "omarchy-themes-backgrounds-2026.12.01-1-any.pkg.tar.zst:3e13538737a8f27b29a99a5c2c9144b24dced74118f5954d99c256115844ef21"
  "omarchy-themes-intros-2026.12.03-1-any.pkg.tar.zst:1a439995aada1fe2095ae29a23453e70819d927eac630dc6b430b88620eec7f7"
)
mkdir -p "$SCRIPT_DIR/packages"
staged=()
cleanup() {
  for f in "${staged[@]}"; do rm -f "$SCRIPT_DIR/packages/$f"; done
  rm -f "$SCRIPT_DIR/omarchy-snap"
}
trap cleanup EXIT
verify_sha() { printf '%s  %s\n' "$2" "$1" | sha256sum -c -; }
have_all_local=1
for entry in "${PACKAGES[@]}"; do
  [[ -f "$CACHE_DIR/${entry%%:*}" ]] || { have_all_local=0; break; }
done
if [[ "$MODE" == "local" && "$have_all_local" -ne 1 ]]; then
  echo "ERROR: --local-cache requested but exact packages are missing from $CACHE_DIR" >&2
  for entry in "${PACKAGES[@]}"; do
    f="${entry%%:*}"
    [[ -f "$CACHE_DIR/$f" ]] || echo "  missing: $f" >&2
  done
  exit 1
fi
if [[ "$MODE" == "online" || "$have_all_local" -ne 1 ]]; then
  if [[ "$MODE" == "auto" ]]; then
    echo "[build] exact local pacman cache incomplete in $CACHE_DIR; using pinned upstream downloads"
  else
    echo "[build] using pinned upstream downloads from https://pkgs.omarchy.org/stable/x86_64"
  fi
  rm -f "$SCRIPT_DIR"/packages/*.pkg.tar.zst
else
  echo "[build] staging exact packages from $CACHE_DIR (bind mount; not COPY)"
  for entry in "${PACKAGES[@]}"; do
    f="${entry%%:*}"
    cp "$CACHE_DIR/$f" "$SCRIPT_DIR/packages/$f"
    verify_sha "$SCRIPT_DIR/packages/$f" "${entry##*:}"
    staged+=("$f")
  done
fi
echo "[build] compiling tools/omarchy-snap.c"
make -C "$REPO_ROOT/tools" OUT="$SCRIPT_DIR/omarchy-snap"
staged+=(omarchy-snap)
build_args=(build -f "$SCRIPT_DIR/Dockerfile" -t "$TAG")
[[ "$NO_CACHE" -eq 1 ]] && build_args+=(--no-cache)
build_args+=("$SCRIPT_DIR")
DOCKER_BUILDKIT=1 docker "${build_args[@]}"
image_id="$(docker image inspect --format '{{.Id}}' "$TAG")"
echo "[build] image:  $TAG"
echo "[build] image id: $image_id"

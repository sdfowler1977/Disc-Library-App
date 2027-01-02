#!/bin/sh
# Stage a pure-Rust QNAP QTS / QuTS hero QPKG bundle (and build .qpkg when QDK qbuild is present).
set -eu

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
ARCH="$(uname -m)"
OUT_DIR="$TARGET_DIR/qnap-package-$ARCH"

cd "$REPO_ROOT"
echo "Building stripped pure-Rust release binaries for $ARCH..."
cargo build --release --bins

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR/shared/bin"
cp "$REPO_ROOT/packaging/qnap/qpkg.cfg" "$OUT_DIR/"
cp "$REPO_ROOT/packaging/qnap/shared/disc-library.sh" "$OUT_DIR/shared/"
chmod 755 "$OUT_DIR/shared/disc-library.sh"
cp "$TARGET_DIR/release/disc-node" "$OUT_DIR/shared/bin/"
cp "$TARGET_DIR/release/disc-library" "$OUT_DIR/shared/bin/"
chmod 755 "$OUT_DIR/shared/bin/disc-node" "$OUT_DIR/shared/bin/disc-library"

if command -v strip >/dev/null 2>&1; then
    strip "$OUT_DIR/shared/bin/disc-node" "$OUT_DIR/shared/bin/disc-library" || true
fi

(cd "$OUT_DIR/shared/bin" && sha256sum disc-node disc-library > "$OUT_DIR/checksums.txt")

BUILD_STAMP="$(date -u +%Y.%m.%d)"
if command -v qbuild >/dev/null 2>&1; then
    echo "Running QDK qbuild..."
    (cd "$OUT_DIR" && qbuild --build-version "$BUILD_STAMP")
else
    TARBALL="$TARGET_DIR/DiscLibrary-qnap-$ARCH.tar.gz"
    tar -C "$OUT_DIR" -czf "$TARBALL" .
    echo "QDK qbuild not installed; created reproducible NAS bundle at $TARBALL"
fi

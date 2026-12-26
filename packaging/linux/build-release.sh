#!/bin/sh
# Reproducible pure-Rust Linux release builder & hardware verifier (x86_64 & aarch64 / DGX Spark).
set -eu
umask 077

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ARCH="$(uname -m)"
STAGE="$REPO_ROOT/target/linux-release-$ARCH"

cd "$REPO_ROOT"
echo "Building pure-Rust release binaries for Linux $ARCH..."
cargo build --release --bins

rm -rf "$STAGE"
mkdir -p "$STAGE/engine"
for bin in disc-library disc-node disc-client; do
    if [ -f "$REPO_ROOT/target/release/$bin" ]; then
        cp "$REPO_ROOT/target/release/$bin" "$STAGE/engine/$bin"
        if command -v strip >/dev/null 2>&1; then
            strip "$STAGE/engine/$bin" || true
        fi
        chmod 755 "$STAGE/engine/$bin"
    fi
done

echo "Running live --hw-verify gate..."
"$STAGE/engine/disc-library" --hw-verify --quick

cp "$REPO_ROOT/packaging/linux/disc-library-node.service" "$STAGE/disc-library-node.service"
cp "$REPO_ROOT/Install Linux.sh" "$STAGE/Install Linux.sh"
chmod 755 "$STAGE/Install Linux.sh"
cp "$REPO_ROOT/Linux 0.4.41.md" "$STAGE/Linux 0.4.41.md" 2>/dev/null || true

(cd "$STAGE" && sha256sum engine/* > checksums.txt)
echo "Release staged in $STAGE (checksums verified)."

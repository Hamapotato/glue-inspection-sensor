#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Use the aarch64 glibc cross compiler from the TL3588-EVM tools package:
#   ARM GNU: aarch64-none-linux-gnu-gcc
#   Ubuntu:  aarch64-linux-gnu-gcc
LINKER="${LINKER:-aarch64-none-linux-gnu-gcc}"

rustup target add aarch64-unknown-linux-gnu

if ! command -v "$LINKER" >/dev/null 2>&1; then
  echo "Cross linker not found: $LINKER" >&2
  echo "Add the TL3588 toolchain to PATH or run: LINKER=/path/to/aarch64-linux-gnu-gcc $0" >&2
  exit 1
fi

export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$LINKER"

cargo build --release -p glue-cli --target aarch64-unknown-linux-gnu --features rknn
cargo build --release -p glue-agent --target aarch64-unknown-linux-gnu --features rknn

echo "Built:"
echo "  target/aarch64-unknown-linux-gnu/release/glue-cli"
echo "  target/aarch64-unknown-linux-gnu/release/glue-agent"

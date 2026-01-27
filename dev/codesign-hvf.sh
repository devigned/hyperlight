#!/bin/bash
# Codesign binaries with macOS Hypervisor.framework entitlement
# Usage: codesign-hvf.sh <type> <target> <entitlements_plist>
#   type: "tests" or "examples"
#   target: "debug" or "release"
#   entitlements_plist: path to entitlements plist file

set -e

TYPE="$1"
TARGET="$2"
ENTITLEMENTS="$3"

if [ -z "$TYPE" ] || [ -z "$TARGET" ] || [ -z "$ENTITLEMENTS" ]; then
    echo "Usage: $0 <tests|examples> <debug|release> <entitlements.plist>"
    exit 1
fi

# Determine the target directory
if [ "$TARGET" = "debug" ]; then
    TARGET_DIR="debug"
else
    TARGET_DIR="$TARGET"
fi

case "$TYPE" in
    tests)
        # Codesign test binaries (they have hash suffixes)
        for bin in target/"$TARGET_DIR"/deps/*-????????????????; do
            if [ -x "$bin" ] && [ ! -d "$bin" ]; then
                codesign --sign - --entitlements "$ENTITLEMENTS" --deep --force "$bin" 2>/dev/null || true
            fi
        done
        ;;
    examples)
        # Codesign example binaries
        if [ -d "target/$TARGET_DIR/examples" ]; then
            for bin in target/"$TARGET_DIR"/examples/*; do
                if [ -x "$bin" ] && [ ! -d "$bin" ]; then
                    codesign --sign - --entitlements "$ENTITLEMENTS" --deep --force "$bin" 2>/dev/null || true
                fi
            done
        fi
        ;;
    *)
        echo "Unknown type: $TYPE (expected 'tests' or 'examples')"
        exit 1
        ;;
esac

echo "Codesigned $TYPE binaries in target/$TARGET_DIR"

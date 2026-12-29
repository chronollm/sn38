#!/bin/bash
set -e

# Reconstruct the bittensor hotkey file from the encrypted secret
if [ -n "$HOTKEY_FILE_CONTENT" ]; then
    # We use the environment variables provided in docker-compose
    WALLET_NAME="${WALLET_NAME:-validator}"
    WALLET_HOTKEY="${WALLET_HOTKEY:-default}"
    WALLET_PATH="/root/.bittensor/wallets/${WALLET_NAME}/hotkeys"
    mkdir -p "$WALLET_PATH"
    echo "$HOTKEY_FILE_CONTENT" > "$WALLET_PATH/${WALLET_HOTKEY}"
    echo "✅ Hotkey file successfully provisioned at $WALLET_PATH/${WALLET_HOTKEY}"
else
    echo "⚠️  HOTKEY_FILE_CONTENT not set. Ensure the wallet exists at the default path."
fi

# sqlite does not create parent directories, and a network volume is mounted
# at its root, not at the subdirectory DATA_DIR points into.
if [ -n "$DATA_DIR" ]; then
    mkdir -p "$DATA_DIR"
fi

# Client certificate for a validator running outside a TEE. It travels as
# base64 so it can be held in a secret store; the validator wants paths.
if [ -n "$TEE_CLIENT_CERT_B64" ] && [ -n "$TEE_CLIENT_KEY_B64" ]; then
    export TEE_CLIENT_CERT="${TEE_CLIENT_CERT:-/app/client-cert.pem}"
    export TEE_CLIENT_KEY="${TEE_CLIENT_KEY:-/app/client-key.pem}"
    printf %s "$TEE_CLIENT_CERT_B64" | base64 -d > "$TEE_CLIENT_CERT"
    printf %s "$TEE_CLIENT_KEY_B64" | base64 -d > "$TEE_CLIENT_KEY"
    chmod 600 "$TEE_CLIENT_KEY"
    echo "✅ Client certificate written to $TEE_CLIENT_CERT"
fi

exec "$@"

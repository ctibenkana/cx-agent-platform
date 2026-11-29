#!/bin/sh
# Store your Anthropic API key in the macOS Keychain for cx-eval.
# The key is typed at a hidden prompt: it never appears on screen, in your
# shell history, in a file, or in the process list.
#   ./scripts/set-anthropic-key.sh          # store or replace the key
#   ./scripts/set-anthropic-key.sh --check  # say whether a key is stored
set -eu
SERVICE="cx-agent-platform-anthropic"
if [ "${1:-}" = "--check" ]; then
  if security find-generic-password -s "$SERVICE" -a "$USER" >/dev/null 2>&1; then
    echo "A key is stored in the Keychain ($SERVICE)."
  else
    echo "No key stored yet."; exit 1
  fi
  exit 0
fi
echo "Paste your Anthropic API key at the prompt (nothing will show), then press Enter."
# -w as the last argument makes `security` prompt for the secret itself.
security add-generic-password -U -s "$SERVICE" -a "$USER" -l "Anthropic API key (cx-eval)" -w
echo "Stored. cx-eval will read it from the Keychain."

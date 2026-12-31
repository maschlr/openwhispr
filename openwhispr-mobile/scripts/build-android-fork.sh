#!/usr/bin/env bash
# Builds and signs the APK of this unofficial fork. KEYSTORE and KEYSTORE_PASSWORD_FILE stay outside the repository.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${KEYSTORE:?Set KEYSTORE to the signing key store}"
: "${KEYSTORE_PASSWORD_FILE:?Set KEYSTORE_PASSWORD_FILE to a file that holds its password}"
export OPENWHISPR_ANDROID_PACKAGE=io.github.maschlr.openwhispr
export OPENWHISPR_SCHEME=openwhispr-fork
export OPENWHISPR_DISPLAY_NAME='OW Local'
# The development build that this script makes has OTA updates turned off.
bash scripts/build-android-review.sh
tools="$(ls -d "$ANDROID_HOME"/build-tools/36* | tail -1)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
python3 scripts/strip-build-paths.py android/app/build/outputs/apk/release/app-release.apk "$work/stripped.apk"
"$tools/zipalign" -P 16 4 "$work/stripped.apk" "$work/aligned.apk"
"$tools/apksigner" sign --ks "$KEYSTORE" --ks-pass "file:$KEYSTORE_PASSWORD_FILE" \
  --out ow-local.apk "$work/aligned.apk"
echo 'Signed APK: openwhispr-mobile/ow-local.apk'

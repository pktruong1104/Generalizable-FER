#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PACKAGE_DIR="$ROOT/kaggle_package"
ZIP_PATH="$ROOT/Generalizable-FER-kaggle.zip"

rm -rf "$PACKAGE_DIR" "$ZIP_PATH"
mkdir -p "$PACKAGE_DIR"

items=(
  "README.md"
  "KAGGLE_README.md"
  "kaggle_train.py"
  "environment.yml"
  "requirements.txt"
  "requirements-torch-cpu.txt"
  "code"
  "data"
  "checkpoints"
  "models"
  "assets"
  "docs"
)

for item in "${items[@]}"; do
  if [[ -e "$ROOT/$item" ]]; then
    cp -al "$ROOT/$item" "$PACKAGE_DIR/"
  fi
done

find "$PACKAGE_DIR" -type d \( -name "__pycache__" -o -name ".ipynb_checkpoints" \) -prune -exec rm -rf {} +
find "$PACKAGE_DIR" -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete

(
  cd "$PACKAGE_DIR"
  zip -r -q "$ZIP_PATH" .
)

zip -T "$ZIP_PATH"
du -h "$ZIP_PATH"

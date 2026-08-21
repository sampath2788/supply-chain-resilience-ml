#!/usr/bin/env bash

set -e

mkdir -p data

FILE="data/DataCoSupplyChainDataset.csv"

URL="https://raw.githubusercontent.com/devkoustavdas/supply-chain-and-sales-analysis/main/DataCoSupplyChainDataset.csv"

echo "Downloading DataCo Supply Chain dataset..."

curl -L --fail --retry 3 --retry-delay 2 \
  -o "$FILE" \
  "$URL"

echo ""
echo "Dataset downloaded successfully:"
ls -lh "$FILE"
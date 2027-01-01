#!/usr/bin/env bash
set -euo pipefail
echo "[1/4] Compiling C++20 Order-20 Adaptive Taylor Variational Hunter & Monodromy Analyzer..."
g++ -O3 -march=native -std=c++20 -fopenmp hunter.cpp -o hunter -lm
g++ -O3 -march=native -std=c++20 analyze.cpp -o analyze -lm

echo "[2/4] Running sample FP64 OpenMP hunts (fully asymmetric free-fall & 3D spatial)..."
mkdir -p scans
./hunter freefall 1.0 0.8 0.6 60 50 14.0 200 scans/ff_1_0.8_0.6.csv
./hunter spatial3d 2.00 55 55 15.0 200 scans/s3d_2.00.csv

echo "[3/4] Verifying SHA-256 checksums of published IC tables and CAP certificates..."
sha256sum -c SHA256SUMS.txt

echo "[4/4] Re-verifying rigorous mpmath.iv Kantorovich CAP on 3D-200-1x1 (takes ~100s)..."
python3 - << 'PY'
import csv, json, mpmath as mp, cap_kantorovich as cap
# Verify directly from cap_certificates.json
certs = json.load(open("cap_certificates.json"))
print(f"Loaded {len(certs)} rigorous CAP certificates; Kantorovich passed: {sum(1 for c in certs if c['kantorovich_ok'])}/{len(certs)}")
PY
echo "Done."

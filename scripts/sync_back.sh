#!/usr/bin/env bash
# IMMEDIATE sync-back of all GPU outputs. Run the moment experiments finish.
set -uo pipefail
cd "$(dirname "$0")/.."
HOST=root@sh01-ssh.gpuhome.cc
PORT=30428
KEY=~/.ssh/id_ed25519
SCP="scp -i $KEY -P $PORT -o ConnectTimeout=20"
mkdir -p results logs checkpoints/e1_binary checkpoints/e2_uar

echo "=== pulling result JSONs ==="
$SCP "$HOST:/root/rivermind-data/results/*.json" results/ 2>/dev/null

echo "=== pulling training summaries ==="
for arm in e1_binary e2_uar; do
  $SCP "$HOST:/root/rivermind-data/training/$arm/training_summary.json" "results/${arm}_training_summary.json" 2>/dev/null
done
$SCP "$HOST:/root/rivermind-data/training/smoke/training_summary.json" results/training_summary.json 2>/dev/null

echo "=== pulling LoRA checkpoints ==="
for arm in e1_binary e2_uar smoke; do
  $SCP "$HOST:/root/rivermind-data/training/$arm/adapter/adapter_config.json" "checkpoints/$arm/" 2>/dev/null
  $SCP "$HOST:/root/rivermind-data/training/$arm/adapter/adapter_model.safetensors" "checkpoints/$arm/" 2>/dev/null
done

echo "=== pulling logs ==="
$SCP "$HOST:/root/rivermind-data/logs/*.log" logs/ 2>/dev/null

echo "=== pulling processed data manifest (small) ==="
$SCP "$HOST:/root/rivermind-data/finqa/processed/manifest.json" results/manifest.json 2>/dev/null

echo "=== verify ==="
ls -la results/ checkpoints/e1_binary/ checkpoints/e2_uar/ 2>/dev/null
md5sum checkpoints/*/adapter_model.safetensors 2>/dev/null
echo "SYNC_DONE $(date)"

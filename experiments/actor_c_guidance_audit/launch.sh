#!/usr/bin/env bash
set -euo pipefail

domain=$1
port=$2
gpu=$3
env_python=$4
actor_python=$5
repo=$6
model=$7
adapter=$8
candidates=$9
output=${10}

cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_NVML_BASED_CUDA_CHECK=0
mkdir -p -- "$output"
exec 9>"$output/launch.lock"
flock -n 9

# Assert the C service has a dedicated loopback port.
python3 -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1",int(sys.argv[1])))' "$port"
env CUDA_VISIBLE_DEVICES= nice -n 15 "$env_python" -m uvicorn "${domain}_server_v2:app" \
    --host 127.0.0.1 --port "$port" --log-level warning >"$output/env.log" 2>&1 &
service_pid=$!
trap 'kill "$service_pid" 2>/dev/null || true; wait "$service_pid" 2>/dev/null || true' EXIT
url="http://127.0.0.1:$port"
for _ in $(seq 1 60); do
    kill -0 "$service_pid"
    if curl --noproxy '*' -fsS "$url/health" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done
curl --noproxy '*' -fsS "$url/health" >/dev/null

if [[ ! -s "$output/preflight/preflight.json" ]]; then
    env CUDA_VISIBLE_DEVICES= nice -n 15 "$actor_python" replay.py "$domain" "$candidates" "$repo" "$url" "$output/preflight"
fi

if [[ $(hostname -I) != *172.18.167.248* || ( $gpu != 2 && $gpu != 3 ) ]]; then
    echo "This launch is configured for audit GPUs 2 or 3 on host 248" >&2
    exit 1
fi
if fuser -s "/dev/nvidia$gpu"; then
    echo "GPU $gpu is occupied. Exiting before loading the Actor." >&2
    exit 1
fi
exec 8>"/tmp/tree-edge-c-actor-248-gpu-$gpu.lock"
flock -n 8
env CUDA_VISIBLE_DEVICES="$gpu" nice -n 10 "$actor_python" run.py "$domain" \
    "$output/preflight/inputs.jsonl" "$repo" "$url" "$model" "$adapter" "$output/results"

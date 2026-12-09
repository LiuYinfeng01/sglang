#!/usr/bin/env bash
# Qwen4-35B-A3B serving benchmark on MI308X: for every model, TP size and MTP mode, start
# the Qwen4 35B launcher and run the concurrency client against it (8000 input / 500
# output tokens, random prompts; the launchers disable the radix cache). Run from the
# sglang checkout inside the serving container, for example:
#   bash evaluation/run_qwen4_35b_a3b_bench.sh
#   MODEL_PATHS=/models/Qwen4-35B-A3B TP_SIZES=2 MTP_MODES=1 CONCURRENCY=1-8 \
#     bash evaluation/run_qwen4_35b_a3b_bench.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATHS="${MODEL_PATHS:-/models/Qwen4-35B-A3B /models/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16}"
TP_SIZES="${TP_SIZES:-1 2 4}"
MTP_MODES="${MTP_MODES:-0 1}"
CONCURRENCY="${CONCURRENCY:-1-2-4-8-12-16-32}"
INPUT_TOKENS="${INPUT_TOKENS:-8000}"
OUTPUT_TOKENS="${OUTPUT_TOKENS:-500}"
PROMPT_PREFIX_RATIO="${PROMPT_PREFIX_RATIO:-0}"
GPUS="${GPUS:-4,5,6,7}"
PORT="${PORT:-30804}"
SERVER_TIMEOUT="${SERVER_TIMEOUT:-1800}"
CLIENT_DIR="${CLIENT_DIR:-/models/benchmark_example-20261013-363695ea/concurrency}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/logs/qwen4_35b_a3b_bench_$(date -u +%Y%m%dT%H%M%SZ)}"

mkdir -p "${OUTPUT_DIR}"
# The client writes its parameter file next to itself.
client="$(mktemp -d)"
cp -r "${CLIENT_DIR}/." "${client}"
server_pid=
stop_server() {
  [[ -n "${server_pid}" ]] || return 0
  kill -TERM -- "-${server_pid}" 2>/dev/null || true
  for _ in {1..60}; do
    kill -0 -- "-${server_pid}" 2>/dev/null || break
    sleep 2
  done
  kill -KILL -- "-${server_pid}" 2>/dev/null || true
  wait "${server_pid}" 2>/dev/null || true
  server_pid=
}
trap 'stop_server; rm -rf "${client}"' EXIT

for model in ${MODEL_PATHS}; do
  run_dir="${OUTPUT_DIR}/$(basename "${model}")"
  mkdir -p "${run_dir}"
  # The checkpoint root needs remote code; tokenizer-compat is the plain HF tokenizer.
  tokenizer="${TOKENIZER_PATH:-${model}/tokenizer-compat}"
  [[ -d "${tokenizer}" ]] || tokenizer="${model}"
  for tp in ${TP_SIZES}; do
    launcher="${SCRIPT_DIR}/launch_qwen4_35b_a3b_fp8_mi308x_tp2_tp4.sh"
    (( tp == 1 )) && launcher="${SCRIPT_DIR}/launch_qwen4_35b_a3b_fp8_mi308x_tp1.sh"
    for mtp in ${MTP_MODES}; do
      name="tp${tp}_mtp${mtp}"
      devices="$(cut -d, -f1-"${tp}" <<< "${GPUS}")"
      echo "[$(date -u +%FT%TZ)] $(basename "${model}") ${name}: starting server on GPUs ${devices}"
      # setsid gives the server its own process group, which stop_server signals.
      QWEN4_GPU_IDS="${devices}" MODEL_PATH="${model}" TP_SIZE="${tp}" MTP="${mtp}" \
        HOST=127.0.0.1 PORT="${PORT}" setsid bash "${launcher}" \
        > "${run_dir}/${name}.server.log" 2>&1 &
      server_pid=$!
      deadline=$((SECONDS + SERVER_TIMEOUT))
      until curl -sf -m 60 -o /dev/null "http://127.0.0.1:${PORT}/health_generate"; do
        if ! kill -0 "${server_pid}" 2>/dev/null || (( SECONDS > deadline )); then
          echo "${name}: server did not become ready; see ${run_dir}/${name}.server.log" >&2
          stop_server
          continue 2
        fi
        sleep 10
      done
      echo "[$(date -u +%FT%TZ)] ${name}: concurrency ${CONCURRENCY}"
      # Timeout limits are raised so every concurrency level is reported.
      (cd "${client}" && env \
        LLM_API_MODEL="${model}" LLM_LOCAL_TOKENIZER_PATH="${tokenizer}" \
        LLM_INFER_FRAMEWORK=sglang LLM_BENCH_BACKEND=sglang \
        LLM_API_URL="http://127.0.0.1:${PORT}/generate" \
        LLM_AUTO_DATASET_CONF="tk_in:${INPUT_TOKENS},tk_out:${OUTPUT_TOKENS},conc:${CONCURRENCY}" \
        LLM_AUTO_SEQ_SIGMA=4 LLM_PROMPT_PREFIX_RATIO="${PROMPT_PREFIX_RATIO}" \
        LLM_IGNORE_EOS=True LLM_PICK_REAL_DS=False LLM_NUM_WORKERS=1 LLM_LOOP_FOREVER=False \
        LLM_DISABLE_REPORT=True LLM_ENABLE_REPORT=False LLM_ENABLE_UPLOAD_PROMPT=False \
        LLM_AVG_FIRST_TOKEN_TIMEOUT=3600000 LLM_AVG_STEP_LATENCY_TIMEOUT=3600000 \
        bash run.sh) > "${run_dir}/${name}.client.log" 2>&1 \
        || echo "${name}: client exited with status $?" >&2
      stop_server
    done
  done
done

python3 - "${OUTPUT_DIR}" <<'PY'
import csv
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
header = ["model", "tp", "mtp", "concurrency", "ttft_ms", "tpot_ms", "e2e_ms", "qps",
          "qps_per_gpu", "output_tok_s", "error_pct", "accept_len"]
rows = []
for log in sorted(out.glob("*/tp*_mtp*.client.log")):
    tp, mtp = map(int, re.match(r"tp(\d+)_mtp(\d+)", log.name).groups())
    server = log.with_name(log.name.replace(".client.", ".server."))
    accept = [float(v) for v in re.findall(r"(?<!block )accept len: ([0-9.]+)",
                                           server.read_text(errors="replace"))]
    blocks = log.read_text(errors="replace").split("> Results <")[1:]
    for block in blocks:
        v = {k: float(x) for k, x in re.findall(r"^([A-Za-z ]+): ([0-9.eE+-]+)", block, re.M)}
        qps = v["QPS"]
        rows.append([log.parent.name, tp, mtp, int(v["Concurrent Nums"]),
                     round(v["First Token Latency"], 2), round(v["Step Latency"], 2),
                     round(v["Request Latency"] * 1000, 1), round(qps, 4), round(qps / tp, 4),
                     round(v["Output Throughputs"], 1), v["Error Requests"],
                     round(sum(accept) / len(accept), 2) if accept else ""])
rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
with open(out / "summary.csv", "w", newline="") as f:
    csv.writer(f).writerows([header] + rows)
lines = []
for model in dict.fromkeys(r[0] for r in rows):
    lines += [f"### {model}", "",
              "| Concurrency | TP | MTP | TTFT(ms) | TPOT(ms) | E2E(ms) | QPS | QPS/GPU | Output tok/s | Errors | Accept len |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r[0] == model:
            lines.append(f"| {r[3]} | {r[1]} | {'on' if r[2] else 'off'} | {r[4]} | {r[5]} | {r[6]} "
                         f"| {r[7]} | {r[8]} | {r[9]} | {r[10]}% | {r[11]} |")
    lines.append("")
(out / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))
print(f"Results: {out}/summary.md, {out}/summary.csv")
PY

#!/bin/bash
# gpu_handoff.sh
# Critical Execution Requirement:
# Must be executed via flock to prevent race conditions:
# flock /tmp/gpu_handoff.lock ./gpu_handoff.sh

GPU_ID=0
DEVICE_NODE="/dev/nvidia${GPU_ID}"
BASE_DIR="${BASE_DIR:-/home/user}"
REQUIRED_FREE_MIB=10000
TIMEOUT_SEC=300

echo "[INFO] Initiating strictly verified GPU handoff on $DEVICE_NODE..." >&2

# 1. Gracefully stop the llama.cpp service (Sends SIGTERM)
sudo systemctl stop llama.service
sudo systemctl stop llama-kash.service 2>/dev/null

# Setup trap to ALWAYS restart llama.service upon exit (success or failure)
trap 'echo "[INFO] Restarting llama services..." >&2; sudo systemctl start llama.service </dev/null >/dev/null 2>&1; sudo systemctl start llama-kash.service </dev/null >/dev/null 2>&1' EXIT

# 2. VERIFICATION PHASE A: Poll Kernel File Descriptors (Zombie Check)
elapsed=0
echo "[INFO] Polling kernel file descriptors via lsof..." >&2
while sudo lsof /dev/nvidia0 2>/dev/null | grep -v 'COMMAND' | grep -v 'Xorg' | grep -q '[0-9]'; do
    if [ $(echo "$elapsed >= $TIMEOUT_SEC" | bc) -eq 1 ]; then
        echo " Timeout waiting for processes to release $DEVICE_NODE." >&2
        echo " Attempting forceful kernel-level cleanup (SIGKILL)..." >&2
        PIDS=$(sudo lsof /dev/nvidia0 2>/dev/null | grep -v 'COMMAND' | grep -v 'Xorg' | awk '{print $2}')
        for pid in $PIDS; do
            echo " Killing stubborn PID: $pid" >&2
            sudo kill -9 "$pid" 2>/dev/null
        done
        sleep 2
        break
    fi
    sleep 0.5
    elapsed=$(echo "$elapsed + 0.5" | bc)
done

# 3. VERIFICATION PHASE B: Poll NVML for Hardware Memory State
elapsed=0
echo "[INFO] Polling NVML for physical memory state..." >&2
while true; do
    FREE_MEM=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU_ID)
    if [ "$FREE_MEM" -ge "$REQUIRED_FREE_MIB" ]; then
        echo " VRAM verified clear. Free memory: ${FREE_MEM} MiB." >&2
        break
    fi
    if [ $(echo "$elapsed >= $TIMEOUT_SEC" | bc) -eq 1 ]; then
        echo " Timeout. VRAM remains occupied ($FREE_MEM MiB free)." >&2
        exit 1
    fi
    sleep 0.5
    elapsed=$(echo "$elapsed + 0.5" | bc)
done

# 4. EXECUTION PHASE: Launch PyTorch with fragmentation mitigation
echo "[INFO] Bootstrapping PyTorch environment..." >&2
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export CUDA_VISIBLE_DEVICES=$GPU_ID

if [ "$TRACE_MODE" == "deep_sketch" ]; then
    echo "[INFO] Running Deep Sketch Vectorization..." >&2
    export PYTHONPATH="${BASE_DIR}"/Deep-Sketch-Vectorization
    cd "${BASE_DIR}"/Deep-Sketch-Vectorization || exit 1
    
    # Deep sketch expects a directory input, so we save stdin to a file
    mkdir -p /tmp/ds_in_dir /tmp/ds_out_dir
    rm -rf /tmp/ds_in_dir/* /tmp/ds_out_dir/*
    cat > /tmp/ds_in_dir/image.png
    
    # Run inference with the light models. Log errors to /tmp/ds.log instead of dev/null
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    "${BASE_DIR}"/vod_venv/bin/python predict_s1.py -i /tmp/ds_in_dir -o /tmp/ds_out_dir --refine --rdp -m1 pretrained/udf_light.pth -m2 pretrained/ndc_light.pth -d cuda --resize_to 4096 > /tmp/ds.log 2>&1
    
    # The SVG should be output to ds_out_dir/svg_full.
    if ls /tmp/ds_out_dir/svg_full/*_final.svg 1> /dev/null 2>&1; then
        cat /tmp/ds_out_dir/svg_full/*_final.svg
        exit 0
    elif ls /tmp/ds_out_dir/svg_full/*_refine.svg 1> /dev/null 2>&1; then
        cat /tmp/ds_out_dir/svg_full/*_refine.svg
        exit 0
    elif ls /tmp/ds_out_dir/svg_full/*.svg 1> /dev/null 2>&1; then
        cat /tmp/ds_out_dir/svg_full/*.svg
        exit 0
    else
        echo "[ERROR] predict_s1.py failed to produce an SVG. Check /tmp/ds.log on the Remote GPU Node." >&2
        exit 1
    fi
elif [ -n "$AI_PREPROCESS_MODE" ] && [ "$AI_PREPROCESS_MODE" != "none" ]; then
    echo "[INFO] Running AI Pre-processing mode: $AI_PREPROCESS_MODE" >&2
    cd "${BASE_DIR}" || exit 1
    "${BASE_DIR}"/venv/bin/python "${BASE_DIR}"/ai_preprocess.py
else
    cd "${BASE_DIR}"/EZ-CorridorKey || exit 1
    "${BASE_DIR}"/venv/bin/python "${BASE_DIR}"/EZ-CorridorKey/run_inference.py
fi

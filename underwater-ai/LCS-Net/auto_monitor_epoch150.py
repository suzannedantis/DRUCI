"""
Auto-Monitor & Evaluation Pipeline for Epoch 150.
1. Monitors training until checkpoints/epoch_0150.pt is created and finalized.
2. Safely halts the training process at Epoch 150.
3. Automatically runs comprehensive evaluation & benchmarking on the validation set.
4. Produces quantitative comparison tables and visual comparison panels.
"""

import os
import sys
import time
import subprocess
from pathlib import Path
import psutil

CHECKPOINTS_DIR = Path(r"d:\Major Project\underwater-ai\LCS-Net\checkpoints")
TARGET_CHECKPOINT = CHECKPOINTS_DIR / "epoch_0150.pt"
VAL_ROOT = r"D:\Major Project\project_root\datasets\processed\lcs_net\uieb\val"
OUTPUT_DIR = Path(r"d:\Major Project\underwater-ai\LCS-Net\results\val_epoch_150")


def get_training_processes():
    train_procs = []
    for p in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if p.info['name'] and 'python' in p.info['name'].lower():
                cmd = " ".join(p.info['cmdline'] or [])
                if 'train.py' in cmd:
                    train_procs.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return train_procs


def stop_training():
    procs = get_training_processes()
    print(f"\n[INFO] Found {len(procs)} training process(es) to stop.")
    for p in procs:
        try:
            print(f"Stopping PID {p.pid} ({p.name()})...")
            p.terminate()
            p.wait(timeout=5)
        except Exception:
            try:
                p.kill()
            except Exception as e:
                print(f"Could not kill PID {p.pid}: {e}")
    print("[INFO] Training stopped successfully at Epoch 150.")


def main():
    print("=" * 65)
    print("   LCS-Net: Epoch 150 Automated Monitor & Evaluation Pipeline")
    print("=" * 65)
    print(f"Target checkpoint: {TARGET_CHECKPOINT}")
    print(f"Polling intervals: Every 15 seconds")
    print("-" * 65)

    start_time = time.time()
    last_reported_epoch = None

    while True:
        # Check latest checkpoint in directory
        pts = sorted(list(CHECKPOINTS_DIR.glob("epoch_*.pt")), key=lambda p: p.stat().st_mtime, reverse=True)
        if pts:
            latest_ckpt = pts[0]
            if latest_ckpt.name != last_reported_epoch:
                last_reported_epoch = latest_ckpt.name
                elapsed = (time.time() - start_time) / 60.0
                print(f"[{time.strftime('%H:%M:%S')}] Latest saved checkpoint: {latest_ckpt.name} (elapsed: {elapsed:.1f}m)")

        # Check if target epoch 150 checkpoint exists
        if TARGET_CHECKPOINT.exists():
            s1 = TARGET_CHECKPOINT.stat().st_size
            time.sleep(3)
            s2 = TARGET_CHECKPOINT.stat().st_size
            if s1 == s2 and s1 > 1_000_000:
                print(f"\n[SUCCESS] Epoch 150 checkpoint detected and verified ({s1:,} bytes)!")
                break

        # Check if training process is still running
        active_procs = get_training_processes()
        if not active_procs:
            print("\n[WARNING] No active training process detected!")
            if TARGET_CHECKPOINT.exists():
                break
            else:
                print("Checking for alternative latest checkpoint...")
                if pts:
                    print(f"Latest available checkpoint is {pts[0].name}")
                break

        time.sleep(15)

    # 1. Stop training process
    stop_training()

    # 2. Run inference & evaluation on epoch 150
    print("\n" + "=" * 65)
    print("           RUNNING INFERENCE & EVALUATION (EPOCH 150)")
    print("=" * 65)

    eval_script = Path(r"d:\Major Project\underwater-ai\LCS-Net\evaluate.py")
    cmd_eval = [
        sys.executable,
        str(eval_script),
        "--checkpoint", str(TARGET_CHECKPOINT),
        "--val_root", VAL_ROOT,
        "--output_dir", str(OUTPUT_DIR),
        "--save_comparisons", "15"
    ]
    subprocess.run(cmd_eval, check=True)

    print("\n[PIPELINE COMPLETE] Epoch 150 evaluated successfully.")


if __name__ == "__main__":
    main()

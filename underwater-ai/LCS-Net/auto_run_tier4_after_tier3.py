"""
Orchestration Script:
Monitors Tier 3 training (YOLO11-P2-CBAM) and automatically launches
Tier 4 Progressive Unfreezing & Live Per-Class AP Tracking as soon as Tier 3 finishes.
"""

import os
import sys
import time
import subprocess
from pathlib import Path

TIER3_DIR = Path(r"D:\Major Project\underwater-ai\LCS-Net\runs\detect\coral_tier3_p2_cbam")
TIER3_CSV = TIER3_DIR / "results.csv"
TIER3_BEST = TIER3_DIR / "weights" / "best.pt"
TIER3_LAST = TIER3_DIR / "weights" / "last.pt"
TIER3_SUMMARY = TIER3_DIR / "tier3_summary.json"

PYTHON_EXE = sys.executable

def check_tier3_done():
    if not TIER3_CSV.exists():
        return False, 0
    with open(TIER3_CSV, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
    # Header is line 0. Epochs are lines 1..50
    epochs_done = max(0, len(lines) - 1)
    is_done = (epochs_done >= 50) and (TIER3_SUMMARY.exists() or TIER3_BEST.exists())
    return is_done, epochs_done

def main():
    print("=" * 70)
    print("     TIER 3 -> TIER 4 AUTOMATED ORCHESTRATION PIPELINE")
    print("=" * 70)
    print(f"Monitoring Tier 3 Output: {TIER3_DIR}")
    print("Will automatically launch Tier 4 Progressive Fine-Tuning upon completion.")
    print("=" * 70)

    while True:
        is_done, epochs = check_tier3_done()
        if is_done:
            print("\n" + "=" * 70)
            print(f"[Orchestrator] Tier 3 training is complete! ({epochs}/50 epochs)")
            selected_weights = TIER3_BEST if TIER3_BEST.exists() else TIER3_LAST
            print(f"[Orchestrator] Handoff Checkpoint: {selected_weights}")
            print("[Orchestrator] Launching Tier 4 Progressive Unfreezing & Live Tracking...")
            print("=" * 70 + "\n")
            
            cmd = [
                PYTHON_EXE, "-u", "train_tier4_progressive.py",
                "--weights", str(selected_weights),
                "--epochs", "50",
                "--batch", "8",
                "--lr0", "0.0003",
                "--name", "coral_tier4_progressive"
            ]
            
            # Execute Tier 4 training directly
            sys.stdout.flush()
            subprocess.run(cmd, cwd=str(Path(r"D:\Major Project\underwater-ai\LCS-Net")))
            break
        else:
            print(f"[Orchestrator] Tier 3 in progress: Epoch {epochs}/50 completed. Waiting for Epoch 50...")
            sys.stdout.flush()
            time.sleep(60)

if __name__ == "__main__":
    main()

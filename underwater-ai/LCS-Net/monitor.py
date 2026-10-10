import time
import os
import sys

LOG_PATH = r"C:\Users\suzan\.gemini\antigravity-ide\brain\8d7a16f7-38f4-45a6-8743-303b31c9ab05\.system_generated\tasks\task-579.log"

def tail_log():
    if not os.path.exists(LOG_PATH):
        print(f"Log file not found at: {LOG_PATH}")
        return

    print("=" * 60)
    print("  LCS-Net Real-Time Training Monitor")
    print("  Streaming live progress (Press Ctrl+C to exit)...")
    print("=" * 60)

    with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
        # Go to near end
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - 2000), os.SEEK_SET)
        sys.stdout.write(f.read())
        sys.stdout.flush()

        while True:
            line = f.readline()
            if line:
                sys.stdout.write(line)
                sys.stdout.flush()
            else:
                time.sleep(0.5)

if __name__ == "__main__":
    try:
        tail_log()
    except KeyboardInterrupt:
        print("\nMonitor stopped. Training is continuing in the background.")

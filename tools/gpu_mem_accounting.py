"""How GPU allocations show up in system memory on this board.

Allocates GPU memory in 256 MiB steps (filled with random bytes so nothing can be shared or left untouched) and
records how much MemFree in /proc/meminfo drops after each step. Writes results/gpu_mem_accounting.json.
Explains why the peak-RAM column under-counts small GPU footprints.
"""
import json
import time
from pathlib import Path

import torch


def meminfo():
    return {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/meminfo")}


def main():
    torch.zeros(1, device="cuda")
    time.sleep(1)
    m0 = meminfo()
    rows, keep = [], []
    for i in range(1, 9):
        keep.append(torch.randint(0, 255, (256 << 20,), dtype=torch.uint8, device="cuda"))
        torch.cuda.synchronize()
        time.sleep(0.5)
        m = meminfo()
        rows.append({"allocated_mib": 256 * i, "memfree_drop_mb": m0["MemFree"] - m["MemFree"],
                     "memavailable_drop_mb": m0["MemAvailable"] - m["MemAvailable"]})
        print(rows[-1])
    out = Path(__file__).resolve().parent.parent / "results" / "gpu_mem_accounting.json"
    out.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": rows}, indent=1))


if __name__ == "__main__":
    main()

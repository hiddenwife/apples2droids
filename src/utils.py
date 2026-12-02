"""
Utility functions: memory management and subprocess helpers.
"""

import os
import subprocess

try:
    import psutil
except Exception:
    psutil = None

DEFAULT_PER_WORKER_MEM_MB = 700
MIN_FREE_MEM_MB = 1000
MIN_MEM_FOR_MODEL = 2000


def get_available_memory_mb() -> int:
    try:
        if psutil is not None:
            vm = psutil.virtual_memory()
            return int(vm.available / 1024 / 1024)
        with open('/proc/meminfo', 'r') as f:
            lines = f.read().splitlines()
        mem = {}
        for line in lines:
            parts = line.split(':')
            if len(parts) < 2:
                continue
            key = parts[0].strip()
            val = parts[1].strip().split()[0]
            mem[key] = int(val)
        if 'MemAvailable' in mem:
            return int(mem['MemAvailable'] / 1024)
    except Exception:
        pass
    return None


def safe_worker_count(max_hint: int, per_worker_mb: int = DEFAULT_PER_WORKER_MEM_MB) -> int:
    env = os.getenv('PER_WORKER_MEM_MB')
    if env:
        try:
            per_worker_mb = max(1, int(env))
        except ValueError:
            pass

    avail = get_available_memory_mb()
    if avail is None:
        return max(1, max_hint)

    usable = max(0, avail - MIN_FREE_MEM_MB)
    if usable <= 0:
        return 1

    by_mem = max(1, usable // per_worker_mb)
    return max(1, min(max_hint, by_mem))


def run_silent(cmd):
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False

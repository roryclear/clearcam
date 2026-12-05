"""Sample the isolated Chrome tree and whole NVIDIA adapter while a command runs."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil


def utc_ms():
    return time.time_ns() // 1_000_000


def snapshot(root):
    times = {}
    rss = 0
    for proc in [root, *root.children(recursive=True)]:
        try:
            cpu = proc.cpu_times()
            resident = proc.memory_info().rss
            times[(proc.pid, proc.create_time())] = cpu.user + cpu.system
            rss += resident
        except psutil.NoSuchProcess:
            continue
    return times, rss


def main(out, pid, command):
    root = psutil.Process(int(pid))
    args = root.cmdline()
    if '--remote-debugging-port=4732' not in args or not any(
            arg.startswith('--user-data-dir=') for arg in args):
        raise SystemExit('Refusing to sample a non-isolated Chrome process tree')
    nvidia = shutil.which('nvidia-smi')
    cpus = psutil.cpu_count()
    data = {
        'intervalTargetMs': 1000, 'cpuLogicalCount': cpus, 'psutilVersion': psutil.__version__,
        'browserCpu': 'Chrome tree user+system delta, percent of all logical CPUs; short-lived CPU may be omitted',
        'browserRss': 'Sum of Chrome process resident working sets; shared pages can be counted more than once',
        'gpu': 'Whole NVIDIA adapter (index 0), includes other apps; not per-browser or integrated GPU',
        'samples': [],
    }
    previous, _ = snapshot(root)
    then_utc = utc_ms()
    then = time.monotonic()
    baseline_until = then + 3
    process = None
    try:
        while process is None or process.poll() is None:
            time.sleep(max(0, then + 1 - time.monotonic()))
            now = time.monotonic()
            now_utc = utc_ms()
            current, rss = snapshot(root)
            # Only processes present at both boundaries; don't invent a start value for newcomers.
            used = sum(max(0, current[k] - previous[k]) for k in current.keys() & previous.keys())
            row = dict(startUtcMs=then_utc, endUtcMs=now_utc, browserCpuPct=100 * used / ((now - then) * cpus),
                       browserRssMiB=rss / (1024 ** 2), processes=len(current),
                       nvidiaGpuPct=None, nvidiaUsedMiB=None, nvidiaReadUtcMs=None)
            if nvidia:
                try:
                    result = subprocess.run([nvidia, '-i', '0', '--query-gpu=utilization.gpu,memory.used',
                                             '--format=csv,noheader,nounits'], capture_output=True,
                                            timeout=0.9, check=True, text=True,
                                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    util, vram = map(int, result.stdout.strip().split(','))
                    row.update(nvidiaGpuPct=util, nvidiaUsedMiB=vram, nvidiaReadUtcMs=utc_ms())
                except (ValueError, OSError, subprocess.SubprocessError):
                    pass
            data['samples'].append(row)
            previous, then, then_utc = current, now, now_utc
            if process is None and now >= baseline_until:
                data['commandStartUtcMs'] = utc_ms()
                process = subprocess.Popen(command)
        data['commandEndUtcMs'] = utc_ms()
        data['commandExit'] = process.returncode
        return process.returncode
    finally:
        if process and process.poll() is None:
            process.terminate()
            process.wait()
        out.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    if len(sys.argv) < 4:
        raise SystemExit('Usage: python sample-host.py OUTPUT_JSON CHROME_ROOT_PID command [args...]')
    sys.exit(main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:]))

<p align="center">
  <img src="assets/banner.svg" alt="gpu-cpu-mutex" width="100%">
</p>

# gpu-cpu-mutex

Flock-based GPU mutex and CPU/RAM guard for shared single-GPU machines.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Shell: bash](https://img.shields.io/badge/shell-bash-4EAA25.svg)

Two shell scripts that let multiple independent processes share one GPU and a bounded CPU/RAM budget without colliding - using nothing but `flock`. No daemon, no scheduler, no root, no software to install beyond standard `util-linux`.

**The problem:** Two long-lived agent loops (or cron jobs, or terminals) on the same box can both fire a GPU job at any moment. Without coordination they load a model into VRAM simultaneously and OOM each other. Or an unthrottled image-postprocessing batch drives CPU load to 46 on 12 cores and swap to 98.7%, freezing the machine. These scripts prevent both.

## Why not just use $EXISTING_THING?

| Option | Why it didn't fit |
|---|---|
| **NVIDIA MPS / MIG** | Designed to co-locate work on a GPU (spatial sharing / partitioning). The goal here is the opposite - strict serialization so only one job touches VRAM at a time. MIG is also not supported on consumer cards. |
| **Slurm `--gres=gpu`** | Works, but standing up `slurmctld`+`slurmd` to serialize two tmux loops on a homelab box is wildly heavy. |
| **`CUDA_VISIBLE_DEVICES` gating** | Picks which GPU, doesn't stop two jobs from grabbing the same one. |
| **`task-spooler` (`ts`), `parallel --sem`** | Closer - but they model a single queue you submit into. These scripts are a transparent wrapper any process can call inline, with reentrancy built in. |

## Install

```bash
git clone https://github.com/zionboggan/gpu-cpu-mutex
chmod +x gpu-cpu-mutex/*.sh
cp gpu-cpu-mutex/*.sh /usr/local/bin/   # or any directory on your PATH
```

No dependencies beyond `bash`, `flock` (util-linux), and optionally `ionice`.

## Usage

### `gpu_run.sh` - GPU mutex

Serializes every GPU job through one exclusive `flock`. The second caller blocks until the first finishes and releases the lock.

```bash
gpu_run.sh python gen_image.py "a knight" out.png
gpu_run.sh bash gen_music.sh "lo-fi" track.wav
```

Every process that touches the GPU must go through `gpu_run.sh`. CPU-only work (builds, file uploads, post-processing) does not need it and should not be wrapped - it runs immediately.

**Config (env):**

| Variable | Default | Description |
|---|---|---|
| `GPU_LOCK_PATH` | `/tmp/gpu.lock` | Path to the shared lock file |

**Reentrancy.** If a wrapped command internally dispatches more GPU work (e.g. `gpu_run.sh bash gen.sh` where `gen.sh` also calls `gpu_run.sh`), a naive implementation would self-deadlock. When the lock is acquired, `GPU_LOCK_HELD=1` is exported; any nested call sees it and skips re-locking. The lock is held for the entire call tree and released once at the top.

### `cpu_run.sh` - CPU/RAM guard

A counting semaphore (N flock slots) plus thread caps. Heavy jobs queue N-at-a-time instead of all-at-once, and no single job can fan out to every core.

```bash
cpu_run.sh python postproc.py raw.png out/
CPU_RUN_SLOTS=2 CPU_RUN_THREADS=4 cpu_run.sh python train.py
```

**Config (env):**

| Variable | Default | Description |
|---|---|---|
| `CPU_RUN_SLOTS` | `3` | Max concurrent jobs across all callers |
| `CPU_RUN_THREADS` | `3` | BLAS/OpenMP thread cap per job |
| `CPU_RUN_MAXWAIT` | `3600` | Seconds before running un-slotted (safety valve) |
| `CPU_RUN_SLOT_DIR` | `/tmp/cpu_run_slots` | Directory for slot lock files |

3 slots x 3 threads = ~9 cores max, leaving headroom for the rest of the system. Jobs run under `nice -n 15` and `ionice -c3` so interactive work stays responsive even at saturation. If all slots are busy, callers spin in a non-blocking retry loop until one frees. After `CPU_RUN_MAXWAIT` seconds a job runs anyway - still capped and niced, never indefinitely stalled.

## How it works

`flock(2)` provides a kernel advisory lock tied to an open file descriptor. The kernel releases it automatically when the fd closes - including when the process exits, crashes, or is killed with `kill -9`. No stale locks, no PID files, no cleanup step.

- **Mutex** (`gpu_run.sh`): one exclusive lock on one file. `flock 9` blocks until it can acquire; exits drop the lock automatically.
- **Counting semaphore** (`cpu_run.sh`): N lock files in a directory; `flock -n` (non-blocking) tries each in turn; if all N are held, wait and retry.

The scripts are ~120 lines total. `flock` does the hard part.

## examples/remote_dispatch.py

If GPU jobs are fired from a long-running Python dispatcher rather than a shell wrapper, `examples/remote_dispatch.py` shows how to hold the same flock in-process via `fcntl.flock`. Honors the same `GPU_LOCK_HELD` reentrancy convention so shell and Python callers share one lock correctly. A `GPU_SKIP_LOCK` flag lets non-GPU dispatches (builds, uploads) skip the lock entirely.

```bash
python examples/remote_dispatch.py python gen_image.py "a knight" out.png
```

Or imported as a library:

```python
from examples.remote_dispatch import gpu_dispatch
rc = gpu_dispatch(["python", "gen_image.py", "prompt", "out.png"])
```

## License

MIT - see [LICENSE](LICENSE).

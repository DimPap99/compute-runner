# SSH machines

A machine you can log in to over SSH runs jobs like a Kaggle account: the same commands, responses, run folders and failover. Its account ID is `ssh:NAME`, where you choose the name:

```bash
compute-runner account add ssh lab --host 10.0.0.5 --login alice --key ~/.ssh/id_ed25519 --trust-new-host
compute-runner account add ssh lab-cpu --host lab.example.org --port 2222 --login alice --enter-password
compute-runner account add ssh lab --gpu-limit 2        # the machine has two GPUs jobs may use
compute-runner doctor                                   # Python version, GPUs, scopes and runs on each machine
```

The key or password goes to the [credentials file](accounts.md#credentials); without either, the login uses ssh-agent and the default keys in `~/.ssh`. The machine's host key must be known: `--trust-new-host` reads it without logging in, accepts a host that is not in `known_hosts` yet and prints its fingerprint, and a host key that changes later is refused until you remove the old one. Compare the printed fingerprint with the one the machine shows (`ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`). `~/.ssh/config` is not read, so give the host, port and login on the account.

Each job runs as your login, in its own folder under the work directory on the machine (`~/.compute-runner`, or `--workdir`: a folder below your home folder, without `..`), started by a supervisor that keeps running when the connection or the worker stops. The supervisor enforces `timeout_seconds` and records how the run ended. A timeout or `cancel` stops every process the run started, including a notebook's kernel, with SIGTERM and then SIGKILL 20 seconds later; so does a workload that exits and leaves processes behind. A cancel that arrives while the supervisor is still starting stops the run before its workload starts. A GPU is handed to the next job only once they are gone. Source and input bundles are uploaded once, verified, and kept read-only for later runs. A `requirements` file installs into a virtual environment of that run, which can still use packages installed on the machine. Notebooks run with `nbconvert` from the machine's Python, and the executed notebook is downloaded with the outputs.

What differs from Kaggle:

| | SSH machine |
| --- | --- |
| Network | Cannot be blocked, so SSH jobs must set `internet: true`; jobs without it are refused and never fail over to an SSH machine |
| GPUs | `gpu: true` only, no accelerator IDs. GPU slots are the account's `--gpu-limit` (0 unless set), each GPU job gets its own device through `CUDA_VISIBLE_DEVICES`, and CPU jobs see no GPU. There is no GPU time quota |
| Data on the machine | `inputs: {data: "ssh:/data/imagenet"}` attaches a folder already on the machine where it is, without uploading it. A single file arrives as a folder holding it, as a copy does. Submission records the machine, as `ssh:lab:/data/imagenet`, so the reference keeps meaning that machine: on another account, including another SSH machine with the same path, the folder is used only as a copy (see [Datasets across accounts](accounts.md#datasets-across-accounts)), which is made again when its files change. A job on a Kaggle account names the machine itself: `ssh:lab:/data/imagenet` |
| Kaggle datasets | Copied through a connected Kaggle account when copies are allowed |
| Capacity | `--cpu-limit` and `--gpu-limit` count only this runner's jobs, not other work on the machine |
| Cleanup | The runner writes only inside its work directory and never deletes run folders, bundles or your data. To reclaim the space when no jobs use it, remove the work directory yourself; bundles are read-only, so `chmod -R u+w ~/.compute-runner && rm -rf ~/.compute-runner` |

## Measurement

The supervisor measures each run on the machine and keeps `kgr/usage.json` in the run's working folder up to date, every 30 seconds and when the run ends; the worker downloads it with the outputs. It records how long each phase took on the machine's own clock (`install`: the virtual environment and requirements, `restore`: the project and inputs, `workload`, and `start` before them), CPU seconds with the mean and peak cores, the peak memory, each GPU's peak memory and mean utilisation, and what the run could use: CPU model, cores, memory, GPUs and Python version. `method` says how CPU time was counted:

| | `cgroup`: the run has a [scope](#limits) | `proc`: it has none |
| --- | --- | --- |
| CPU seconds | Exact: the kernel's count for every process of the run, short-lived ones included, less the supervisor's own | Approximate: what each process was last seen using (every 5 seconds), or what finished processes used if that is more. A process that ends between two samples and is not waited for by its parent is missed |
| OOM kills | `oom_kills`, from the kernel | Unknown (`null`); a killed run ends with cause `workload` |
| Charged memory | `charged_peak_bytes`: the scope's peak, which also counts the page cache of files the run read, and the supervisor | `null` |

Peak memory is always sampled: the processes' summed proportional set size (Pss, so shared pages count once), every 5 seconds, so a shorter peak can be missed. GPU memory is what the run's own processes use on its device, sampled every 15 seconds; utilisation is the device's, so on a GPU others use too it includes their work. A run that crashes is still measured, since the supervisor measures it from outside.

## Limits

Runs on SSH machines get a scope of their own where the machine allows it, with or without limits, so that they are measured exactly. When a job sets `memory_limit` or `core_limit`, or the account gives defaults for jobs that set none (`account add ssh NAME --memory-limit 16GiB --core-limit 8`), the machine enforces them through that scope:

- Each run starts in a transient systemd scope of its own (`systemd-run --user --scope`), with its supervisor inside it for as long as the run lasts. This needs your systemd manager on the machine to keep running after you log out: run `loginctl enable-linger` there once (some systems ask an administrator for it). Before each run starts, the runner checks that lingering is on and that a scope with the run's settings can be made; if not, the run starts without a scope, as before.
- `memory_limit` caps the memory of everything in the scope, swap included: a run that goes over is killed by the kernel and ends with cause `out_of_memory`. The supervisor (one Python interpreter) counts inside the limit, so leave it some room.
- `core_limit` caps the CPU time of all the run's processes together, in cores; a run that wants more is slowed, not stopped.
- The scope keeps running when the kernel kills one of its processes, so the supervisor still records how the run ended (`OOMPolicy=continue`; systemd 253 and newer, older versions are tried without it).

Without a scope no limit applies: the run's usage says `limits.enforced: false`, its `state.json` says `"scope": false`, and `compute-runner doctor` warns that runs on that machine are measured approximately and their limits are not enforced. `account add ssh NAME --no-scope` stops an account from using scopes.

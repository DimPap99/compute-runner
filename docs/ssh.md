# SSH machines

A machine you can log in to over SSH runs jobs like a Kaggle account: the same commands, responses, run folders and failover. Its account ID is `ssh:NAME`, where you choose the name:

```bash
compute-runner account add ssh lab --host 10.0.0.5 --login alice --key ~/.ssh/id_ed25519 --trust-new-host
compute-runner account add ssh lab-cpu --host lab.example.org --port 2222 --login alice --enter-password
compute-runner account add ssh lab --gpu-limit 2        # the machine has two GPUs jobs may use
compute-runner account add ssh lab --gpus 0,2           # only GPUs 0 and 2, by nvidia-smi index
compute-runner account add ssh lab --jump alice@bastion.example.org   # reach it through a jump host
compute-runner doctor                                   # Python version, GPUs, scopes and runs on each machine
```

The key or password goes to the [credentials file](accounts.md#credentials); without either, the login uses ssh-agent and the default keys in `~/.ssh`. The machine's host key must be known: `--trust-new-host` reads it without logging in, accepts a host that is not in `known_hosts` yet and prints its fingerprint, and a host key that changes later is refused until you remove the old one. Compare the printed fingerprint with the one the machine shows (`ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`). `~/.ssh/config` is not read, so give the host, port, login and any [jump host](#jump-host) on the account.

Each job runs as your login, in its own folder under the work directory on the machine (`~/.compute-runner`, or `--workdir`: a folder below your home folder, without `..`), started by a supervisor that keeps running when the connection or the worker stops. The supervisor enforces `timeout_seconds` and records how the run ended. A timeout or `cancel` stops every process the run started, including a notebook's kernel, with SIGTERM and then SIGKILL 20 seconds later; so does a workload that exits and leaves processes behind. A cancel that arrives while the supervisor is still starting stops the run before its workload starts. A GPU is handed to the next job only once they are gone. Source and input bundles are uploaded once, verified, and kept read-only for later runs; an upload cut off [resumes](#uploads-and-downloads) where it stopped. A `requirements` file installs into a virtual [environment](#environments) that runs with the same requirements share, which can still use packages installed on the machine. Notebooks run with `nbconvert` from the machine's Python, and the executed notebook is downloaded with the outputs.

What differs from Kaggle:

| | SSH machine |
| --- | --- |
| Network | Cannot be blocked, so SSH jobs must set `internet: true`; jobs without it are refused and never fail over to an SSH machine |
| GPUs | `gpu: true` only, no accelerator IDs. GPU slots are the account's `--gpu-limit` (0 unless set), and `--gpus 0,2` says which GPUs jobs may use, by `nvidia-smi` index (default: the first `--gpu-limit`; `--gpu-limit` becomes their number unless given; `--gpus none` removes the list). Each GPU job gets its own device through `CUDA_VISIBLE_DEVICES`, one that no other process uses (see [Shared machines](#shared-machines)), and CPU jobs see no GPU. There is no GPU time quota |
| Data on the machine | `inputs: {data: "ssh:/data/imagenet"}` attaches a folder already on the machine where it is, without uploading it. A single file arrives as a folder holding it, as a copy does. Submission records the machine, as `ssh:lab:/data/imagenet`, so the reference keeps meaning that machine: on another account, including another SSH machine with the same path, the folder is used only as a copy (see [Datasets across accounts](accounts.md#datasets-across-accounts)), which is made again when its files change. A job on a Kaggle account names the machine itself: `ssh:lab:/data/imagenet` |
| Kaggle datasets | Copied through a connected Kaggle account when copies are allowed |
| Capacity | `--cpu-limit` and `--gpu-limit` count this runner's jobs, and GPUs that other processes use count as taken. A job whose earlier runs give an estimate also waits for the memory it needs. See [Shared machines](#shared-machines) |
| Cleanup | The runner writes only inside its work directory and never touches your data. `compute-runner cleanup` lists the run folders, bundles and [environments](#environments) there, and deletes the ones that may go when asked (see [Storage on the machine](#storage-on-the-machine)). To reclaim all of it when no jobs use the machine, remove the work directory yourself; bundles and environments are read-only, so `chmod -R u+w ~/.compute-runner && rm -rf ~/.compute-runner` |

## Kinds of machines

The SSH side serves three kinds of machine (design log D-1). A cluster behind a batch scheduler such as SLURM is not one of them.

- **Your own workstation.** Give the account the slots the machine has room for (`--cpu-limit`, `--gpu-limit`). Your own programs that use a GPU outside the runner count as other processes there, as on a shared machine, so a GPU job is not given that GPU where `nvidia-smi` lists the GPUs' processes.
- **A shared lab server.** `--gpus 0,2` keeps jobs to the GPUs you may use. GPUs that other people's processes use count as taken, and a job whose earlier runs give an estimate waits until the machine has the memory it needs (see [Shared machines](#shared-machines)). Where runs can have a scope of their own (your systemd manager there lingers), a job's `memory_limit` and `core_limit` are enforced (see [Limits](#limits)). Jobs run as your login and their network cannot be blocked; consider a login of its own for the runner, so that jobs run apart from your usual login and its files. A server reached through a bastion takes a [jump host](#jump-host).
- **A cloud VM.** A run on a VM that restarts, or is stopped and started again, is lost; the worker launches it again only when its workload provably never started (see [Lost runs](operations.md#lost-runs)). A VM created again has a new host key, which every connection refuses until you remove the old key from `known_hosts` (the runner's, beside its configuration, or `~/.ssh/known_hosts`) and trust the new one with `account add ssh NAME --trust-new-host`. Its work directory starts empty: a run that was on the old VM is not found, and its job needs attention; the helper and each job's bundles are uploaded again as jobs need them. A VM without a public address takes a [jump host](#jump-host).

## Jump host

A machine behind a bastion is reached through one jump host, `--jump USER@HOST[:PORT]` (port 22 unless given; `--jump none` connects directly again). The runner logs in to the jump host as USER, with the account's key or password, opens a forwarded channel (`direct-tcpip`) from it to the machine, and logs in to the machine inside that channel, so the jump host only passes on encrypted traffic. The jump host must allow TCP forwarding (sshd's `AllowTcpForwarding`). Both hosts' keys are checked against `known_hosts` on every connection, and the machine keeps its own name there (`HOST` or `[HOST]:PORT`). `--trust-new-host` accepts the jump host's key first, read without logging in, then logs in to the jump host and reads the machine's key through it without logging in to the machine; it prints both fingerprints, `jump_host_key` and `host_key`: compare both. When either connection drops, both are made again. Only one hop is supported.

## Uploads and downloads

A bundle goes to `bundles/DIGEST/payload.zip.part` in pieces of 1 MiB and becomes `payload.zip` once all of it has arrived. When the connection drops, the job waits with `Upload retry pending`, and the next try continues from the part's size, provided the part's SHA-256 shows it is the beginning of the same archive; a part of another archive, or one longer than it, is replaced. Once the machine has unpacked the bundle and verified every file, it deletes the archive: runs read only the unpacked files.

Downloads first list the run's files with their size and modification time. Only the files the job keeps are read, for example not the copies of its own project; each is hashed on this computer as it arrives and checked on the machine again before it replaces a saved copy. A file whose size or modification time changed meanwhile is fetched again later. SFTP gives modification times in whole seconds, so a change within the same second that keeps the size goes unnoticed.

## Storage on the machine

| In the work directory | What it holds |
| --- | --- |
| `lib/kgr_helper_VERSION.py` | The runner's helper. After uploading a new version, the runner deletes the older ones that no process of yours runs |
| `bundles/DIGEST/files/` | An unpacked, verified, read-only bundle |
| `envs/KEY/` | A shared [environment](#environments); `envs/KEY.used` records its last use |
| `runs/REF/` | One attempt: its launcher, `run.json`, `run.log`, `state.json`, and the `working/` folder its outputs are downloaded from |

`compute-runner cleanup` lists run folders and bundles with the jobs that used them, and environments (kind `environment`) with their size and last use. An environment may go once it was last used before `--older-than` and no job of this queue is active on the machine; the machine also refuses to delete one that a running job uses.

### Environments

Runs whose requirements files have the same bytes, on the same Python version and interpreter, share one virtual environment, `envs/KEY`, where KEY is the start of a SHA-256 over those three. The first run that needs it builds it in place (`python -m venv --system-site-packages`, then `pip install -r`, with pip's output in its `run.log`) under a lock: a run that arrives meanwhile waits for the build and then uses it. Building or waiting is a process of the run like its workload: it counts against the run's `timeout_seconds`, is measured, and `cancel` or the timeout stops it; a build stopped halfway leaves no ready mark, so the next run builds again. A finished environment is read-only, so a workload cannot install into it or change it for other runs; put what a job needs in its requirements file. A build that fails is removed, the run ends with cause `setup`, and the next run builds it again; so does a build that stopped halfway. Each run names its environment in its `state.json`. A changed requirements file, Python version or `--python` gives a new environment, and the old one waits for cleanup.

## Shared machines

On a machine that other people, or your own work outside the runner, also use, the worker looks at the machine before it starts a job there, not only at its own runs (design log D-8). Each discovery reads the runner's runs, the memory available to new work (`MemAvailable` in `/proc/meminfo`) and, through `nvidia-smi`, each GPU's free memory and compute processes, in one command.

- **GPUs.** A GPU that some process outside this runner's runs uses (another user's, your own work, or that of a run whose supervisor died) counts as a taken slot, and GPU jobs wait with a reason such as `Waiting for a GPU on ssh:lab: 1 of its 2 GPUs runs other processes`. When `--gpus` names more GPUs than `--gpu-limit` has slots, GPUs that others use take slots only once the spare GPUs are used up. When a job starts, the runner reads the GPUs again and gives the job one that no run of this runner holds and no other process uses: the one with the most free memory.
- **Memory.** A job whose earlier runs give an estimate (see [Placement](operations.md#placement)) waits while the machine's available memory is below 1.2 times its estimated peak, with a reason such as `Waiting for memory on ssh:lab: 3.2 GiB available, below 1.2 times the job's estimated peak of 4.0 GiB`. This queue's runs that started after the machine was read count with their estimated peaks. A GPU job whose estimate has a peak of GPU memory also waits until a free GPU has that much free memory.
- **Order.** Later jobs of the same account and pool wait behind such a job (`Queued behind a job waiting for memory on ACCOUNT`), so smaller jobs do not keep passing a large one. Failover may move any of them, but only to an account that admits it, and [placement](operations.md#placement) does not send a job to a machine short of memory for it.
- **Without an estimate**, only the slots decide, so a GPU job needs a GPU that no other process uses.
- **Best effort.** Another user can start work between the reading and the start. The reading can be up to `discovery_seconds` old (300 seconds by default), and a start reads the GPUs again but not the memory. A run of this queue counts with its estimated peak only until the next reading: one that has not reached its peak by then, still loading its data for example, counts only with what it used at that moment.
- **Where processes cannot be read.** Where `nvidia-smi` does not list the GPUs' processes, GPUs count only this runner's runs, as before, and `compute-runner doctor` says so. It also warns when `nvidia-smi` does not list a GPU that jobs may use.

## Measurement

The supervisor measures each run on the machine and keeps `kgr/usage.json` in the run's working folder up to date, every 30 seconds and when the run ends; the worker downloads it with the outputs. It records how long each phase took on the machine's own clock (`install`: building the run's [environment](#environments), or waiting for another run's build, `restore`: the project and inputs, `workload`, and `start` before them), CPU seconds with the mean and peak cores, the peak memory, each GPU's peak memory and mean utilisation, and what the run could use: CPU model, cores, memory, GPUs and Python version. `method` says how CPU time was counted:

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

## Real-SSH tests

`tests/test_real_ssh.py` runs the SSH side against real OpenSSH servers: a job and its outputs, a job through a [jump host](#jump-host), an upload cut off and resumed, two runs sharing one [environment](#environments), and a run whose supervisor is killed. They need a container engine the user can reach: Docker (the user in the `docker` group) or rootless Podman. Without one they skip and say why. They run with the rest of the suite, or alone:

```bash
pytest tests/test_real_ssh.py -rs          # only these; -m "not real_ssh" leaves them out
```

The first run builds the image `compute-runner-test-sshd:1` from `tests/containers/sshd/Dockerfile`, which needs network access and a few minutes; later runs reuse it (`docker image rm compute-runner-test-sshd:1` removes it). Each session starts two containers, the machine and a jump host, on a network of their own, publishes them on 127.0.0.1 only, logs in with a key made for the session, and removes containers and network at the end. Trusted host keys go to each test's own configuration folder, never to your `known_hosts`. The containers run no systemd user manager, so scopes and limits stay covered only by the local tests.

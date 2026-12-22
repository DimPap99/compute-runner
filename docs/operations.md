# Operations

## Commands and settings

`compute-runner account add` connects an account and its local scheduling limits; see [Accounts and failover](accounts.md). `compute-runner init` saves worker-wide settings: the failover policy, [placement](#placement), polling interval, results folder, dataset copies, [retention](#retention) and [strict mode](#strict-mode). Rerunning either command changes only the options you pass. The configuration file holds only settings that were set, so a setting never set follows the current default, also after an upgrade; restoring a default (such as `init --retention-days 0`) removes the setting. `compute-runner doctor` checks the local configuration, where each account's login comes from and, for each account, remote quota information and active runs. Use `compute-runner doctor --offline` for local checks only.

The worker runs as a `systemd --user` service, or in a terminal without systemd; local process locking uses `fcntl`. The service must be able to authenticate without an interactive shell, so keep credentials in the [credentials file](accounts.md#credentials) or Kaggle's standard locations. Credentials supplied only through temporary shell variables are not copied into the generated service unit.

Submission writes to the local queue; a running worker is required to upload and launch jobs. CLI job IDs may be unambiguous prefixes; batch IDs must be complete. The standard CLI prints full records as JSON with the global `--json` option (`compute-runner --json status JOB_ID`); use `compute-runner agent` for bounded responses intended for automation.

## Looking across jobs and accounts

```bash
compute-runner list gpu --account kaggle:alice --active   # filter jobs: resource, account, state
compute-runner list --state failed --limit 20             # the newest 20 failed jobs
compute-runner running                                    # runs holding CPU and GPU slots on every account
compute-runner running gpu --watch                        # redraw every polling interval until Ctrl-C
compute-runner gpus                                       # GPU slots, GPU time left and when it resets
compute-runner account list                               # CPU and GPU slots of every account, with totals
compute-runner logs JOB_ID --tail 50                      # the end of a run's log
```

`running` lists this queue's submitted jobs with their notebook or run folder, type, state and time since launch, followed by runs started outside this queue (such as a notebook run on Kaggle's website), marked `(external)`. A run whose type discovery could not tell holds both CPU and GPU slots, so both filters show it. `gpus` shows, for each account, the GPU slots in use, how many a new job could take now (none once the account's GPU time is spent), the GPU time left, when Kaggle restores it, the GPU models of SSH machines, and when the worker last checked. `account list` shows the same for CPU and GPU slots. Totals read `>=` while an account is unknown. These views count free slots as the worker does before a launch: each account's limit, less the runs holding its slots (this queue's, those discovered there, and on an SSH machine GPUs that other processes use), and no GPU slot once its GPU time is spent. A job can still wait while a slot is free: on a [shared machine](ssh.md#shared-machines) for memory or GPU memory, and with [placement](#placement) `estimate` for a slot where it should finish sooner. They read the worker's last [discovery](#worker-configuration), which it refreshes only while it has jobs to place, and say when that is old or failed. `--live` asks every provider now instead; on Kaggle this costs a request per notebook run in the last 24 hours, so `running --watch --live` redraws at most once a minute.

## Acting on several jobs

```bash
compute-runner cancel JOB_ID JOB_ID                       # several jobs
compute-runner cancel --batch BATCH_ID                    # a batch's unfinished jobs
compute-runner cancel --account kaggle:alice --state queued
compute-runner retry --batch BATCH_ID --state failed      # rerun a batch's failures together
```

Cancelling more than one job asks for confirmation (`--yes` skips it) and lists the jobs that could not be cancelled. A retry of several jobs queues all of them as one batch, or none when one of them cannot be rerun.

## Cleanup

Nothing is removed automatically unless [retention](#retention) is on. `compute-runner cleanup` reports what the runner left behind: launch notebooks and bundle datasets on Kaggle, run folders, bundles and shared environments on SSH machines, the state directory's snapshots, staging folders, upload folders and log copies, and the queue's job records. Results folders are never touched.

```bash
compute-runner cleanup                       # report, with sizes and why each item stays or may go
compute-runner cleanup --no-remote           # the state directory only, without remote calls
compute-runner cleanup --older-than 30 --delete
```

An item may go once every job using it has finished, more than `--older-than` days ago (default 7), with its outputs downloaded or not wanted. A bundle shared with an unfinished job stays. Remote items this queue did not create are reported as unknown and never deleted, and a run still running on an SSH machine is refused. An SSH machine's shared [environment](ssh.md#environments) (kind `environment`), which no single job owns, may go once it was last used more than `--older-than` days ago while no job of this queue is active on that machine; the machine refuses to delete one that a running job uses. Local snapshots stay unless `--include-snapshots` is given, because `retry` and `continue` need them. `--delete` asks for confirmation (`--yes` skips it) and deletes only the items reported as reclaimable.

A job's record (kind `record`) goes last, with its launch notebook or run folder and the bundle datasets it used, and only in a cleanup that checked every account: once no record names them, remote items could not be recognized as this queue's again. A record that stays says why, such as `records go only in a cleanup that checks every account`. Removing records also removes their events and download receipts, and gives the space back to the file system. The job then no longer appears in `list` or `status`, and cannot be retried or continued. Its run folder, `job.json` and row in `runs.md` stay, and its run number is never given again. Replaying its request key is refused with `The jobs of request KEY were removed by cleanup; use a new key`.

A file with several hard links is counted once, under the first item that holds it: a Kaggle upload folder's archive is a hard link to its snapshot's, so it adds nothing to the snapshot's size.

Versions before 0.6 kept an unpacked copy of every snapshot beside its archive. Cleanup reports those copies (kind `unpacked`) as reclaimable at any age.

### Retention

```bash
compute-runner init --retention-days 30
compute-runner service restart
```

With retention on, the worker does once a day what `compute-runner cleanup --older-than 30 --delete` would do in the state directory: it deletes the local leftovers of jobs that finished more than 30 days ago with their outputs downloaded, and their records. It never deletes remote items, so the record of a job whose notebook or run folder is still on its account stays until `compute-runner cleanup --delete` removes them. Snapshots go once no remaining job uses them. `--retention-days 0` turns retention off, which is the default.

## Worker configuration

`compute-runner service install` enables and starts `compute-runner.service` as a systemd user service. It starts on login and restarts after a process failure. Installation does not enable user lingering, so processing may stop after logout. The host must remain running and connected to submit jobs and collect results. Submitted jobs continue remotely and are reconciled when the worker resumes.

```bash
compute-runner service status
compute-runner service restart
compute-runner service stop
compute-runner service start
compute-runner worker status
journalctl --user -u compute-runner.service -f
```

Use `compute-runner worker run` to run in the foreground, or `compute-runner worker run --once` for one dispatch cycle. Only one worker may hold the lock for a state directory.

| Setting | Default |
| --- | --- |
| Managed CPU concurrency per account | 5 |
| Managed GPU concurrency per account | 1 on Kaggle, 0 on SSH machines |
| Failover policy | `ask` |
| Placement of jobs not pinned to an account | `preference` |
| Status polling interval | 30 seconds |
| Account discovery interval | 300 seconds |
| Workload visibility | Private |
| Strict mode | Off |
| Results folder | `results/` beside each workload's code |
| Dataset copies between accounts | Off |
| Retention | Off |
| Automatic continuation of lost runs | Off |
| Per-job memory and CPU limits | None |

Set an account's resource limits through `compute-runner account add`, and failover, placement, polling, strict mode, the results folder, dataset copies, retention and automatic continuation through `compute-runner init`, then restart the worker. Omitted options keep their saved values:

```bash
compute-runner account add kaggle YOUR_KAGGLE_USERNAME --cpu-limit 5 --gpu-limit 1
compute-runner init --failover ask --poll-seconds 30
compute-runner init --results-dir ~/experiments --transfer
compute-runner service restart
```

The results folder applies to jobs submitted after the change; existing jobs keep their run folders.

A job can cap its memory and CPU cores with `--memory-limit 8GiB` and `--core-limit 4` on `submit` (or `memory_limit` and `core_limit` in a workload YAML). An SSH account can give defaults for jobs that set none, `account add ssh NAME --memory-limit 16GiB --core-limit 8`, and `--no-scope` stops it from running jobs in systemd scopes. Limits apply only on SSH machines that run jobs in a scope; elsewhere, Kaggle included, nothing enforces them and the run's usage says `enforced: false`. See [SSH machines](ssh.md#limits).

A resource limit of zero pauses launches for that account's pool. CPU and GPU queues are independent, and each account has its own. The worker writes each account's last discovery to `accounts.json` in the state directory. Each discovery also reads the account's GPU quota, and the worker accounts for discovered external runs and quota before admission. On Kaggle, discovery checks only notebooks run within the last 24 hours, which keeps it within Kaggle's rate limits, and reads each active run's own settings once, because Kaggle's notebook listing reports every notebook as CPU. On an SSH machine, it lists the runner's own runs in the work directory, the memory available to new work, and the GPUs that other processes use, which then count as taken; jobs with an estimate wait for the memory they need (see [Shared machines](ssh.md#shared-machines)). Discovery can be stale, so Kaggle's capacity and quota responses remain authoritative. Local limits do not guarantee available resources or an unlimited CPU allowance.

Dataset preparation, uploads and dataset copies run in the dispatcher and can extend a polling cycle. A copy needs local disk space for about twice the dataset: the download and its snapshot. Output downloads run separately.

### Placement

```bash
compute-runner init --placement estimate      # --placement preference restores the default
compute-runner service restart
```

By default (`preference`), a job runs on its account, and the [failover policy](accounts.md) decides whether it may move when that account cannot start it. With `estimate`, the worker places each queued job that is not pinned to an account where earlier runs say it should finish soonest (design log D-5 and D-6).

- **Which jobs.** A job is pinned when its request names an account: `--account` on `submit`, `retry` or `continue`, or `move`. A retry or continuation without `--account` keeps its parent's pin. Pinned jobs, jobs that have started preparing (uploading), jobs backing off after a rejected launch, and jobs that no earlier run can estimate take the `preference` path, failover included.
- **How.** At every cycle (`poll_seconds`), the worker estimates each such job on every account it may use: the upload of what the account lacks, the setup before the workload starts, and the run, from earlier runs of similar jobs (`compute-runner agent estimate` shows the figures). It works out when each slot should free: this queue's runs when their estimates say, and runs started elsewhere, or without an estimate, at an unknown time; jobs preparing there take the next slots. It then maps the jobs with Min-min (Maheswaran et al. 1999): the job that can finish earliest takes the slot where it finishes earliest, then the next job, and so on. A job's priority grows with the cycles it has waited, so long jobs are not passed over forever.
- **Where a job may go.** An account whose provider accepts the job, whose runs the worker could check, and that has not rejected or lost one of its runs; that can read its datasets, or may receive copies (`init --transfer`, or `move --transfer` for the job); with GPU time left for the estimate's upper bound, for a GPU job; whose machine, as earlier runs measured it, has memory for the estimated peak; and, on a [shared machine](ssh.md#shared-machines), whose available memory and free GPUs admit the job now.
- **Starting or waiting.** A job whose slot is free now moves there, with the reason `Moved from ACCOUNT: expected to finish at TIME on ACCOUNT, estimated from N earlier runs`, and starts. A job that would finish sooner on a slot that is still busy waits on its account, with the reason `Waiting for a CPU slot on ACCOUNT, where it should finish soonest; expected free at TIME` (to the minute, or `no estimate says when one frees`), and is placed again at the next cycle.
- **Permission.** Choosing `estimate` lets the worker move these jobs whatever the failover policy says; pinned jobs still follow it.

Estimates err widely: even good history-based predictions are off by 41–65% of the mean run time (Smith et al. 1998), so expected times are rough. The worker reads the setting when it starts; restart it after a change.

### Strict mode

Strict mode is off by default, so ordinary workload output and network setups work unchanged. Turn it on when logs or downloads must be locked down, then restart the worker:

```bash
compute-runner init --strict      # --no-strict turns it off again
compute-runner service restart
```

| Behavior | Default | Strict |
| --- | --- | --- |
| Log redaction | Known credential formats and passwords in URLs | Also URL query strings, words after `Bearer`/`Basic`, and values of fields named like tokens, keys, secrets, or passwords. This can hide ordinary text such as `num_tokens=512` |
| Output downloads | Environment proxy, certificate, and `.netrc` settings apply; redirects are followed | Environment settings are ignored; every URL and redirect must be HTTPS on port 443 to a public address |

Error messages saved with jobs always receive the strict redaction, because they can contain signed download URLs. Logs saved before a change, private copies and the `run.log` of downloaded runs, keep their previous redaction; `compute-runner agent logs JOB_ID --refresh` reads a log again with the current one. Source credential screening and the nonsecret `env` checks apply in both modes.

## Failure handling

| Condition | Behavior |
| --- | --- |
| Capacity or quota rejection | Back off and retry with a fresh remote reference; the failover policy can move the job to another account |
| Shared machine short of memory or GPU memory for the job's estimate | Keep the job queued with a reason naming the memory available and the estimated peak, and keep later jobs of that account's pool behind it; the failover policy can move them to an account that admits them. See [Shared machines](ssh.md#shared-machines) |
| Uncertain submission | Query the recorded remote reference before attempting another submission |
| Status check failure | Keep the run's slot reserved, save the error, and check again next cycle; other jobs are unaffected |
| Unresolved remote execution | Set `needs_attention` and continue reserving capacity |
| Workload failure | Set `failed` and collect available outputs without rerunning the computation |
| Run lost before its workload started | Launch it again, at most twice; see [Lost runs](#lost-runs) |
| Run lost after its workload started | Set `failed` with cause `lost` and collect available outputs; with `auto_continue`, continue a resumable job. See [Lost runs](#lost-runs) |
| Transient upload error | Keep the job preparing on its account; completed uploads are kept and the rest retried |
| Nonretryable upload or authentication error | Set `blocked` and retain the diagnostic message |
| Dataset the job's account cannot read | Copy it when allowed; otherwise set `blocked` and name an account that can read it. See [Datasets across accounts](accounts.md#datasets-across-accounts) |
| Dataset no connected account can find | Set `blocked` before launching; nothing runs without its data |
| Job's account unknown to the running worker | Keep the job queued with that reason; restart the worker after adding the account, or move the job |
| Download failure | Preserve execution status and retry output collection independently after 1, 2, 4, … minutes, then hourly |

Each attempt records its remote reference (a Kaggle notebook slug, or a run folder on an SSH machine) before the remote request. The worker creates a new reference for each attempt and never overwrites an earlier one.

Each attempt also records when the worker saw it accepted, running and finished, and, for a run that did not succeed, its `cause`: `workload` (the workload exited with an error), `setup` (restoring files or installing requirements failed before the workload began), `out_of_memory` (its memory limit killed it), `timeout`, `cancelled`, or `lost` (it ended without recording a result). Kaggle reports no cause, so a failed Kaggle run is `workload` until its usage record arrives with its outputs and shows otherwise. Agent summaries carry the latest attempt's cause; `job.json` lists each attempt's.

### Lost runs

A run is lost when it ends without recording a result: its machine restarted, a cloud VM disappeared, or its supervisor was killed. Each run marks its phases in `kgr/phases` in its working folder (install, restore, workload), so the machine can tell whether its workload had started.

- Lost before its workload started: nothing of the workload ran, so the worker launches the job again by itself, as after a passing rejection. The job shows `queued` with the reason `Run lost on ACCOUNT before its workload started; launching again (1 of 2)`, and its uploads are checked again on the machine. With failover, it can move to another account, though never back to one that lost one of its runs. This happens at most twice; a third loss fails the job with cause `lost`.
- Lost after its workload started, or when the machine cannot tell: the workload may have written results or spent quota, so repeating it is the user's decision. The job fails with cause `lost`, and whatever outputs remain are collected.

`compute-runner init --auto-continue` turns on automatic continuation (off by default; restart the worker after changing it). Then, once a job that failed with cause `lost` has its outputs downloaded, the worker continues it as `compute-runner continue` would, from its verified checkpoint, as the next run of its experiment. It does so only for resumable jobs (a downloaded `checkpoints/latest.json` that verifies), and, for a job that was itself a continuation, only from a checkpoint other than the one it was resumed from, so runs lost before saving a new checkpoint are not continued in a loop. The continuation uses the request key `auto-continue:JOB_ID`, so it is made once, also across worker restarts. A job that cannot be continued stays `failed`, and the worker logs why.

`retry` accepts a terminal or blocked job when no execution remains outstanding. It uses saved snapshots. Submit a new workload to change the code or settings.

For an unresolved submission, or a run the provider no longer knows (for example, a deleted notebook), inspect its URL first. If no remote execution exists, record that confirmation before retrying:

```bash
compute-runner resolve JOB_ID --not-submitted
compute-runner agent retry JOB_ID --request-key resolved-retry-v1
```

`resolve` records an operator assertion and does not launch a job. It must not be used to bypass an active or uncertain execution.

`compute-runner logs JOB_ID --follow` waits while the job is queued, preparing or being submitted, keeps waiting while a running session prints nothing, and gives up only after repeated connection failures.

`compute-runner cancel JOB_ID` and `compute-runner agent cancel JOB_ID` cancel pending work locally. For a running job on an SSH machine, the run's supervisor stops it (see [SSH machines](ssh.md)). On Kaggle, they ask Kaggle to stop the session. The job shows the reason `Cancellation requested on ACCOUNT` until the worker sees the run end, usually within a minute. It then becomes `cancelled`, and its partial outputs and log are collected. Kaggle's public API does not return session IDs, so the runtime prints its own session ID at startup and cancellation reads it from the live log. A job still queued on Kaggle has no session yet: cancellation deletes that attempt's launch notebook instead, which removes the run from Kaggle's queue, and the job becomes `cancelled` at once with the reason `Cancelled before it started on ACCOUNT`. A job that is starting but has not printed its session ID yet, or was submitted by an older version of the runner, cannot be cancelled; try again shortly or stop it on its Kaggle page. A submission whose outcome is uncertain is never cancelled automatically.

## State and outputs

Default locations:

| Path | Contents |
| --- | --- |
| `~/.config/compute-runner/config.json` | Account and worker configuration, without secrets |
| `~/.config/compute-runner/credentials.json` | Every account's keys, tokens and passwords; see [Credentials](accounts.md#credentials) |
| `~/.config/compute-runner/known_hosts` | SSH host keys accepted with `--trust-new-host` or `account import` |
| `~/.config/compute-runner/keys/` | SSH private keys saved by `account import`; see [Moving accounts to another computer](accounts.md#moving-accounts-to-another-computer) |
| `~/.local/share/compute-runner/queue.sqlite3` | Jobs, batches, request receipts, each job's latest event, run numbers, downloaded-file receipts, dataset copies, each downloaded run's measured usage with its machine's profile, and each account's timed bundle uploads |
| `~/.local/share/compute-runner/bundles/DIGEST/payload.zip` | Immutable source, input, and dataset-copy snapshots, each one archive. A bundle made from another job's downloaded outputs (a `job:` input, or `resume`) is a second copy of files in that job's run folder: the worker's daily pass deletes its archive and keeps its file list (`manifest.json`) once every job using it has finished and downloaded, the archive is a day old, and the run folder still holds those files unchanged. `retry` and `continue` make it again from there. An archive whose run folder no longer holds its files stays, as the only copy, and the worker log says how many it kept |
| `~/.local/share/compute-runner/uploads/DIGEST/` | Kaggle bundle datasets: the files uploaded (`dataset/`) and each account's creation receipts |
| `~/.local/share/compute-runner/logs/JOB_ID.log` | Logs fetched from providers, and live snapshots reused for the polling interval; once a job's download saves its `run.log`, that is read instead and the copy is deleted |
| `~/.local/share/compute-runner/accounts.json` | Each account's last run discovery and GPU quota, written by the worker |
| `~/.local/share/compute-runner/jobs/JOB_ID/` | Staged launch packages and the job's download lock |
| `~/.local/share/compute-runner/results/JOB_ID/` | Results of jobs saved before run folders |

Global `--config-dir` and `--state-dir` options select alternate CLI locations. Python callers can use `Client(config=Config(...))` or a `state_dir` override. One state directory can hold jobs for several accounts.

Configurations and job records saved by single-account versions are read as the account `kaggle:OWNER`; their URLs and request keys keep working. `COMPUTE_RUNNER_CONFIG_DIR` and `COMPUTE_RUNNER_STATE_DIR` select alternate default directories; the older `KGR_CONFIG_DIR` and `KGR_STATE_DIR` variables remain supported. Existing installations are discovered automatically when the new default locations contain no configuration or queue. Installation of the renamed service disables the previous managed service so only one worker owns the queue. Workload-facing `KGR_*` variables, bundle formats, and remote artifact IDs remain stable for saved jobs and training scripts.

Results go to run folders outside the state directory; see [Results](results.md). The queue database is the source of truth for them: it records each run's number and folder, and the size and SHA-256 of every file downloaded, so an interrupted download resumes without fetching verified files again. `run.log` is present when the provider exposes a log. `usage.json` is what the run measured about itself (`kgr/usage.json` in its working folder): it is always downloaded, whatever the output filters say, while the runtime's other `kgr/` files are not. Its figures, without the samples over time, are also kept in the queue's `usage` table, which outlives job records, because estimates of later runs need the history; `compute-runner status JOB_ID` and `compute-runner agent runtime JOB_ID` show them.

Output filters match remote relative paths such as `outputs/*.json`. Logs are collected independently of those filters. Files the provider no longer has after a failure or timeout cannot be recovered.

Execution and download states are separate. `succeeded` means the provider reported completion. `download_state=complete`, shown as `downloads: complete` by the agent interface, means output collection completed. Downloads can be pending or failed after a successful computation.

Nothing removes notebooks, datasets, SSH run folders or results automatically, nor snapshots, logs or job records unless [retention](#retention) is on; `compute-runner cleanup` reports what may go and deletes it on request (see [Cleanup](#cleanup)). Stop the worker before backing up or moving the complete state directory.

### Database upgrades

Version 0.2 upgrades schema version 1 to version 2 by adding batch and request records. Version 0.3 upgrades it to version 3, whose job records name their account. Version 0.4 upgrades it to version 4, adding run numbers, download receipts, and dataset copies. Existing job IDs, events, and snapshots are preserved. Older application versions cannot open the upgraded database.

Version 0.6 keeps schema version 4 and compacts the queue once, when it is first opened: job records keep each input's digest and size rather than its file list, which the snapshot holds, and only each job's latest event is kept. On a large queue that first open takes a few seconds. Older versions can still open the result.

Version 0.7 upgrades any earlier schema to version 7. Schema 5 drops source file lists from job records and the path from download receipts. Schema 6 adds the `usage` and `machines` tables, and attempts that may be `lost`, which earlier versions cannot read. Schema 7 adds the `uploads` table (how long each bundle upload to an account took) and each run's start delay (from the provider accepting it to running it), which estimates use. Older application versions cannot open the upgraded database.

Back up the database before upgrading. To restore an older application version, stop the worker and restore a compatible backup. Preserve any jobs and artifacts created after that backup separately.

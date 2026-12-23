# Contributing

## Development

```bash
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

Ruff enforces PEP 8 (pycodestyle), bugbear checks, import order and a McCabe complexity of at most 10 per function; split a function rather than raising the limit.

### Code layout

| Where | What |
| --- | --- |
| `models.py` | Job specifications and records, and job lifecycle rules (`JobRecord.outstanding`, `movable`, `settled()`, `pool`) |
| `store.py`, `schema.py` | The queue database: transactions, filters, each job's latest event, and removing finished jobs' records; and its schema (every table, the usage history's too), migrations and the one-time compaction of records |
| `files.py`, `paths.py` | Writing the runner's own files safely (atomic replacement, durable renames, locks, JSON), and where its folders and configuration file are |
| `history.py`, `estimates.py` | The usage history in the same database (`UsageHistory`: what runs measured, machine profiles, upload times), and the estimates made from it |
| `client.py`, `reruns.py`, `agent.py` | The Python API, its retries and continuations (`Reruns`), and its bounded JSON form for agents |
| `credentials.py`, `account_export.py` | The credentials file, and the passphrase-encrypted account exports that move accounts between computers |
| `views.py`, `logcache.py`, `cleanup.py` | Read views across accounts (capacity and estimates), the log cache, and cleanup planning |
| `worker/` | The scheduler, one class per responsibility: `capacity` (the admission rule, shared with the views), `datasets`, `preparation`, `submission`, `polling`, `dispatch`, `downloads`, `retention` (the daily cleanup when `retention_days` is set), `state_files` (`WorkerFiles`: the worker's lock, heartbeat and health, and the claims on downloads), and `loop` (the `Worker`) |
| `providers/` | `base.Provider` and the adapters: `kaggle/` (client, bundles, notebooks, provider) and `ssh.py` (`SshProvider`, and `RemoteHelper`: the work directory, the calls to its helper `ssh_remote.py` and uploads into it), over `ssh_connection.py` (`SshConnection`: logins, jump host, host keys, commands and SFTP) |
| `cli/` | The command line by topic, the agent commands (`cli/agent.py`), and shared options and output |
| `runtime.py` | The standard-library bootstrap copied into every launch package, with the usage sampler and the readers of `/proc` and `nvidia-smi` that the SSH helper shares |
| `tools/measure/` | The benchmark scripts behind the figures in `docs/measurements.md` |

Tests use a Kaggle adapter with simulated network calls and local execution of generated launchers, and run the SSH adapter with its commands and SFTP served locally (`tests/fake_ssh.py`). With a container engine the user can reach, `tests/test_real_ssh.py` (marker `real_ssh`) also runs jobs against real OpenSSH servers in throwaway containers; without one those tests skip ([SSH machines: Real-SSH tests](docs/ssh.md#real-ssh-tests)). They cover scheduling, restart recovery, submission ambiguity, batch transactions, idempotency, cursor pagination, packaging, downloads, and CLI behavior. Automated tests do not create remote resources.

### Adding a provider

The queue talks to providers only through the abstract `Provider` class in `src/compute_runner/providers/base.py`, one instance per account. An adapter subclasses it and gets one entry in `ADAPTERS` in `providers/__init__.py`, which `adapter()` and `connect()` look up by `Account.provider`, and its name in `models.ProviderName`. Its class attributes say what the front ends show for its accounts, read without connecting: `title`, `secret_fields` (its entry in the credentials file), `reference_form` (its dataset references), `gpu_time_limited` and `default_login`. Its own settings and command-line options are declared in `models` and `cli/accounts.py`. The base class supplies launch naming (`launch_name`), attempt folders (`attempt_folder`), the inputs that travel as bundles (`bundled_inputs`) and those attached directly (`attached_inputs`), and `logs` and `live_log`, which redact what the adapter reads. An adapter implements:

| Method | Contract |
| --- | --- |
| `check(spec)` | Raise `ValueError` for a specification the provider cannot run, including its dataset references |
| `ensure_bundle(bundle)` | Reuse a content-addressed bundle the account already holds, or upload it; `None` while it is still processing |
| `resolve_dataset(ref)` | Pin a dataset the account can read; `None` if it cannot, or if the dataset or pinned version does not exist. Every call checks access |
| `fetch_dataset(ref, destination)` | Download a readable dataset as plain files, so it can be copied to another account |
| `stage(job, number)` | Build the attempt's launch package locally and return its deterministic remote reference. It must expose every input as `KGR_INPUT_<ALIAS>` |
| `submit(job)` | Launch the staged attempt; raise `RemoteError` with `definitive=True` only when nothing was launched |
| `status(ref)` | Return a state of `queued`, `running`, `cancelling`, `succeeded`, `failed`, or `cancelled` (or `None`), the raw provider state, and an error |
| `download(ref, sink)` | Give the run's log and files to an output sink, which decides what to fetch and where it goes |
| `url`, `cancel`, `active_runs`, `quota`, `_logs`, `_live_log` | Links, cancellation, capacity discovery, quota (GPU `available_seconds: None` means no time limit), and logs as the provider holds them |

Hooks with defaults, which an adapter overrides where its provider can do more:

| Hook | Default |
| --- | --- |
| `bundles_for(job)` | Upload local inputs, and the source of a project (Kaggle embeds small projects instead) |
| `inventory()` | Runs and GPU time from `active_runs()` and `quota()` (SSH adds GPU models) |
| `diagnose()` | Quota and active runs, for `doctor` (SSH adds machine checks) |
| `runtime(ref)`, `input_status(job)` | Not available (Kaggle reports saved accelerator settings and dataset states) |
| `artifacts()`, `delete_artifact(artifact)` | Nothing to clean up (Kaggle and SSH list and remove only what the runner made) |

`providers/launch.py` builds the runtime configuration and launcher that every adapter ships; `providers/ssh.py` is the second adapter and a compact example. The reference returned by `stage` is saved before `submit` runs, so an interrupted submission is reconciled through `status` rather than launched twice. Workloads read the provider-neutral `KGR_*` runtime variables; `providers/downloads.py` verifies outputs exposed as signed HTTPS URLs.

The Kaggle adapter pins `kaggle==2.2.4` and `kagglesdk==0.1.37`. SDK transport retries are disabled. The worker determines whether a remote operation can be retried. The Kaggle client is imported when a remote operation is required.

Example workloads are under [examples](examples). The GPU smoke test requires `--gpu --internet`. Running examples on Kaggle creates private resources and uses the corresponding compute allocation.

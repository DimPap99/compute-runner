# Design log

Decisions on Compute Runner's design, newest last. Each entry is the record of its decision: the sources it rests on carry their pages here, and the check names the test that proves it. Sources are cited as in `.claude/research-refs.md`. "Own knowledge" marks a statement not checked against a source in the session that wrote it.

Session of 2026-12-22: distributing work over SSH safely and reliably, per-job resource statistics, run-time estimates and placement, and an interface an LLM can drive without writing code. The owner answered the scope question and asked to "go with your recommended options as long as they make sense and are not shortcuts". Each entry below says so under *Chosen*. Nothing is built until the owner approves the summary table.

Inputs to the session: the existing SSH provider (`providers/ssh.py`, `providers/ssh_remote.py`, commits 15dfed9 and 6deb322) and agent interface (`cli/agent.py`, `skills/compute-runner/SKILL.md`), and an audit of stored data that measured a copy of the owner's queue (494 jobs, 9 Kaggle accounts, 10.2 GB state directory). Audit figures below come from that measurement.

## D-1: Machines in scope: workstations, shared lab servers, cloud VMs; no batch scheduler (2026-12-22)
- Question: which kinds of machines the SSH side must serve. It decides whether machines are shared with other people, whether links are slow or long, whether a scheduler such as SLURM sits in front of the machine, and so D-5, D-8 to D-11.
- Options: A own workstations only; B add shared lab servers and cloud VMs; C add HPC clusters behind a batch scheduler.
- Sources: none in scope; the owner's answer.
- Chosen: B. The owner uses their own workstations and possibly shared lab servers and cloud VMs, and named no cluster.
- Consequences: other users' load is real (D-8); uploads may cross slow or unstable links (D-11); a VM may disappear mid-run (D-10). A SLURM provider is out of scope; the provider contract leaves room for one later.
- Check: the shared-machine and lost-machine behaviour is tested (see D-8, D-10); `docs/ssh.md` names the three kinds of machine.

## D-2: Which gaps to close in this round (2026-12-22)
- Question: which of the gaps found in the SSH provider and agent interface to close now.
- Options: the gaps found in the code, G1 to G10: G1 no jump host (`docs/ssh.md:12`); G2 slots and GPUs count only this runner's jobs (`docs/ssh.md:24`, `ssh.py:478`); G3 no batch scheduler; G4 no per-job CPU or memory limit (`ssh_remote.py:212`); G5 jobs run as the login, network cannot be blocked, no containers (`docs/ssh.md:20`, `README.md:87`); G6 a lost machine fails the job and nothing recovers it (`SKILL.md:125`); G7 uploads restart from zero (`ssh.py:384`); G8 a new virtual environment per run (`ssh_remote.py:216`); G9 the LLM composes shell lines, no typed tools, no machine view (`cli/agent.py`); G10 the real-SSH test is opt-in (`tests/test_ssh.py:720`). Plus the owner's new request (statistics, estimates, placement) and the audit's findings.
- Sources: none in scope; the code as cited.
- Chosen (recommended, owner's standing instruction): close G1, G2, G4, G6, G7, G8, G9, G10, add statistics, estimates and placement, and the audit's findings (D-13). Defer G3 (out of scope by D-1) and G5: containers and network isolation are large, and on Linux distributions that restrict unprivileged user namespaces, network isolation without root is unreliable (own knowledge). `docs/ssh.md` recommends a dedicated login on shared machines instead.
- Consequences: D-3 to D-14.
- Check: each closed gap has the test its own entry names.

## D-3: Measure each run's resources on the machine that runs it, with one sampler for both providers (2026-12-22)
- Question: what to measure per run, where, and how, so that later runs can be estimated and placed.
- Options: A provider-reported numbers only (Kaggle reports none; SSH has none); B a sampler in `runtime.py`, which every launch package already carries, run by the SSH supervisor over the run's processes and by the runtime itself on Kaggle; C B plus exact kernel accounting (cgroup v2) where the machine offers it.
- Sources:
  - getrusage(2) (man page, opened in this session): for `RUSAGE_CHILDREN`, `ru_maxrss` is "the resident set size of the largest child, not the maximum resident set size of the process tree". So the peak memory of a run with several processes cannot come from rusage.
  - proc_pid_smaps(5) (man page, opened in this session): `Pss` is "the process's proportional share" of a mapping. Summing Pss over a run's processes does not count pages they share twice, as summing Rss does.
  - Own knowledge, to verify in the real-SSH test (D-14): cgroup v2 `memory.peak` and `cpu.stat` give exact peak memory and CPU time for everything in the group, short-lived children included; `systemd-run --user --scope` places a process in its own group without root; and the user manager stops such scopes when the last session ends unless the user lingers.
- Chosen (recommended): C. One `Usage` sampler in `runtime.py`. On SSH the supervisor samples the run's processes, which it already finds by marker (`ssh_remote.py:69`), so the sampler covers venv creation, installs, notebook kernels and a crashed workload. When `loginctl` reports `Linger=yes` the workload starts inside a transient `systemd-run --user --scope`, and its cgroup files give exact totals. On Kaggle the runtime samples in a daemon thread and reads the container's cgroup files when it can. Each run records:
  - CPU seconds, mean and peak cores;
  - peak memory (Pss sum, or cgroup `memory.peak`);
  - per GPU: peak memory and mean utilisation;
  - durations of the phases restore, install and workload, measured on the machine's monotonic clock;
  - the machine's profile: CPU model, cores, memory, GPU models, Python;
  - the measurement method, so estimates know how exact each figure is.
  Samples: processes every 5 s, GPUs every 15 s. The summary file `.kgr/usage.json` in the working folder is rewritten every 30 s and at exit, and the worker downloads it with the outputs.
- Consequences: D-4 stores the summary; D-5 and D-6 use it; D-9's limits come with the same scope. Durations are never computed across two machines' clocks (own knowledge: clocks of different machines drift).
- Check: a workload that allocates a known amount in a child process and burns CPU in two processes reports a peak at least that large and CPU seconds within tolerance, and its phases add up to its run time, with and without a scope (`test_d3_usage_counts_every_process_of_the_run`, `test_d3_usage_survives_a_workload_that_crashes`, `test_d3_a_failure_to_measure_never_stops_a_run_or_loses_its_result`; the sampler's parts in `tests/test_usage.py`, `test_d3_*`). Parameters: `docs/measurements.md`, "Measurement checks in the test suite".

## D-4: Data model: usage history, machine profiles and bundle manifests in their own tables (schema 5) (2026-12-22)
- Question: where statistics live, and how the audit's storage findings change the store.
- Options: A statistics inside each job record; B a `usage` table per attempt that outlives job-record cleanup, with the template fields copied in, plus `machines` and `bundles` tables; C statistics only as files in run folders.
- Sources: the audit, measured. Source file lists are 6.69 MB of the 7.59 MB of record bytes (88%), while the 494 jobs share 56 source digests (0.49 MB once each); the worker scans every record's JSON each cycle (5.9 ms now; 99 ms at about 9,900 jobs); `last_polled_at` and `Attempt.version` are written and never read (checked again in this session); `provenance.json` (9.76 MB here) is never read. Smith98, PDF p. 4: history enters a category only when a job completes, and a maximum history bounds both what is used and what is stored.
- Chosen (recommended): B.
  - `usage`: one row per attempt that ran, about 300 bytes. It is kept when retention removes the job record, because estimates need the history.
  - `machines`: one row per account and hardware profile.
  - `bundles`: digest, manifest, and the version of the secret screen that checked it.
  - Expression indexes on `json_extract` for download state and account.
  - Attempts gain the times the worker saw them submitted, running and finished, and a failure `cause` (D-10).
  - The unread fields and files go. Saved records load with unknown or retired keys dropped, so a newer queue does not break an older reader, while user input keeps `extra="forbid"`.
  - The config file saves only the settings the user set.
  - The full sample series goes to the run folder as `usage.json`, downsampled to at most 720 points, not into the database.
- Consequences: a migration from schema 4 moves file lists into `bundles`; older versions refuse schema 5, as they refuse any newer schema (`store.py:158`).
- Check: a schema-4 queue opens as schema 5 with its jobs intact, without file lists or receipt paths, and with the worker's index in use; records with retired or unknown fields load while code changes stay strict; config saves only what was set; usage rows survive the cleanup of their job records (phase 2). Tests: `test_d4_opening_a_schema_4_queue_takes_file_lists_and_receipt_paths_out`, `test_d4_records_with_retired_or_unknown_fields_still_load`, `test_d4_config_saves_only_settings_the_user_set`, `test_d4_usage_rows_survive_job_record_cleanup`, `test_d4_a_schema_5_queue_gains_the_usage_tables_and_a_newer_one_is_refused`.

## D-5: Estimating a job's run time and peak memory from similar earlier runs (2026-12-22)
- Question: how to turn the usage history into an expected run time and peak memory for a job on each account.
- Options: A no estimates; B the user states a run time; C history by categories of similar jobs (Smith98), with the narrowest confidence interval choosing among categories; D a learned regression model over all features.
- Sources:
  - Smith98, PDF pp. 2–3: a template, a tuple of job characteristics, partitions past jobs into categories, and a job belongs to several.
  - Smith98, PDF p. 3: of a job's categories, the prediction with "the smallest confidence interval" is chosen.
  - Smith98, PDF p. 6: the mean predicts better than linear regression, "between 2 and 33 percent".
  - Smith98, PDF p. 11: user and application name are the most useful characteristics.
  - Smith98, PDF p. 13: a minimum sample of 2, because a small sample in a category with many characteristics was more accurate than a large one in a category with few. The interval for the mean comes from Chebyshev's theorem over the sample standard deviation.
  - Smith98, PDF p. 13 (appendix) and PDF p. 3 (§2.2), opened again while building phase 3: the interval is "centered on the run-time prediction within which the actual run time is expected to appear some specified percentage of the time"; for the mean predictor it is the mean ± k sample standard deviations, with "1 − 1/k² = X/100". So it bounds a single new run, not the mean: no division by √n, and k = √10 for 90%. Chebyshev's bound holds for any distribution of the population; with the sample's standard deviation and few runs it is approximate (own knowledge).
  - Smith98, PDF p. 4: a small maximum history uses only recent events. The paper never reports which history length works (Smith98 note, Limits).
  - Smith98, PDF p. 1: even its best predictions err by 41–65% of mean run time.
  - The paper is silent on memory and on carrying a prediction from one machine to another (its traces are one machine each).
  - Tsafrir, Etsion and Feitelson 2007 (recent jobs predict best, and a prediction is raised once a job outlives it) could not be obtained; those ideas here are own knowledge.
- Chosen (recommended): C.
  - Categories, from specific to general: (name, params, source digest, account); (name, params, account); (name, account); (name, params) on any account; (name) on any account. A category's runs on other accounts are scaled by per-(account, resource) speed ratios, learned from categories that ran on several accounts.
  - The mean of the 20 most recent runs, a 90% Chebyshev interval, at least 2 runs, and the narrowest interval wins.
  - Peak memory is the maximum of the recent runs, not the mean, because running out of memory ends a run while an overestimate only delays it (own reasoning).
  - A running job's remaining time is its estimate minus its elapsed time; once it outlives the estimate, the estimate is raised.
  - No category with 2 runs means no estimate, and placement then falls back as D-6 says. D is rejected for now: the history per user is small, and a model would hide why it estimated what it did.
- Consequences: every estimate carries its category, sample count and interval, and responses show them (D-12). Error rates like Smith98's mean placement must tolerate large errors (D-6).
- Check: `test_d5_the_interval_is_k_sample_deviations_around_the_mean`, `test_d5_estimate_prefers_the_narrowest_category`, `test_d5_no_history_gives_no_estimate`, `test_d5_speed_ratio_moves_an_estimate_between_accounts`, `test_d5_each_group_of_accounts_without_a_common_workload_is_taken_as_average_speed`, `test_d5_peak_memory_is_the_recent_maximum`, `test_d5_setup_is_the_recent_mean_of_setup_phases_and_start_delays`, `test_d5_upload_counts_only_the_bundles_an_account_lacks`, `test_d5_a_previews_bundles_all_count_as_uploads_though_they_have_no_digest`, `test_d5_the_preparer_records_how_long_each_bundle_took_to_upload`, `test_d5_a_job_not_yet_running_has_its_setup_and_run_ahead`, `test_d5_a_running_jobs_remaining_time_is_raised_once_it_outlives_its_estimate`, `test_d5_a_schema_6_queue_opens_as_7_with_upload_times_and_start_delays` (all in `tests/test_estimates.py`).

## D-6: Placement: batch-mode Min-min with aging at every dispatch cycle, for jobs not pinned to an account (2026-12-22)
- Question: how the worker chooses where pending jobs run, to minimise waiting.
- Options: A keep today's rule: the submitted or default account, and failover only when it cannot start (`worker/dispatch.py:_fail_over`); B immediate mode, MCT: each job, once, to the account with the earliest expected completion; C batch mode: all pending jobs remapped at each mapping event with Min-min; D as C with Sufferage.
- Sources:
  - Maheswaran99, printed p. 108 (PDF p. 2): batch heuristics "consider a task for mapping at each mapping event until the task begins execution".
  - printed p. 116 (PDF p. 10): Min-min gives each task its earliest-completion machine and maps first the task whose completion is earliest. Because each assignment changes machine ready times least, more tasks get their fastest machine.
  - printed p. 119 (PDF p. 13): batch mapping can starve tasks; aging multiplies a task's completion time by 1/ζ, with ζ = 1 + age/σ and σ = 10.
  - printed p. 124 (PDF p. 18): Sufferage beats Min-min on makespan, "only slightly".
  - printed p. 128 (PDF p. 22): batch mode wins for large task sets and high arrival rates; for smaller sets and lower rates the gain is "nominal"; a resource manager should hold a set of heuristics.
  - Limits of the paper (note): makespan is the only metric reported, the machines are dedicated, simulated estimate errors are small, and moving a mapped task is free.
  - Smith98, PDF p. 1: real estimates err by 41–65%.
- Chosen (recommended): C.
  - A mapping event is each dispatch cycle, which the worker already runs every `poll_seconds`.
  - Each free or soon-free slot of each account is a machine. A job's expected time on it is upload plus setup plus run estimate (D-5), and its ready time comes from the remaining estimates of the jobs on it.
  - Constraints keep a job off a machine:
    - the provider's `check`;
    - datasets it cannot read, unless copies are allowed;
    - Kaggle GPU quota below the upper estimate;
    - peak memory above the machine's memory, or above its free memory on a shared machine (D-8).
  - A job starts when its mapped slot is free now. Otherwise it waits, with a reason that names the faster slot and when it is expected to free, and is remapped at the next event.
  - Aging uses σ = 10 events.
  - Jobs without an estimate go to the earliest free slot in preference order, which is today's behaviour when speeds are unknown.
  - Only jobs submitted without `--account` are placed. Pinned jobs keep today's failover policies.
  - A new setting, `placement: preference | estimate`, defaults to `preference`; the owner enables it with `compute-runner init --placement estimate`.
- Why not D: the paper's lead for Sufferage is small and was measured with estimate errors far below the 41–65% that history gives. Min-min maps shortest completions first, which also serves results that are read as they arrive, a quantity the paper never measured (own reasoning). The strategy is one function, so Sufferage can be added behind it after a replay on the owner's history shows it helps. That replay is an experiment and will come with its parameters first.
- Why not B: jobs arrive in bursts (batches of a sweep), where the paper finds batch mode better.
- Consequences: the paper assumes remapping is free. Here a job that has started preparing (uploading) is no longer remapped, as today.
- Check: `test_d6_min_min_gives_short_jobs_their_fastest_slot_first`, `test_d6_aging_lets_a_long_waiting_job_go_before_a_shorter_one`, `test_d6_aging_weighs_the_time_until_completion_not_the_clock`, `test_d6_a_job_waits_for_a_busy_slot_only_when_it_would_finish_sooner_there`, `test_d6_aging_starts_a_job_remapped_many_times`, `test_d6_pinned_jobs_are_never_placed`, `test_d6_naming_an_account_pins_a_job_and_its_reruns`, `test_d6_jobs_without_estimates_take_the_earliest_free_slot`, `test_d6_placement_keeps_a_job_off_an_account_short_of_memory_or_gpu_time`, `test_d6_machine_memory_is_the_most_any_run_on_the_account_could_use`, `test_d6_estimate_placement_moves_a_job_to_the_account_its_history_says_is_faster` (in `tests/test_placement.py`), `test_d6_machine_memory_is_the_most_any_run_on_the_account_could_use`, `test_d6_machine_memory_is_that_of_the_machine_the_account_reaches_now` (in `tests/test_estimates.py`).

## D-7: Estimates visible to people and agents (2026-12-22)
- Question: how estimates and placement reasons surface.
- Options: A nowhere, internal only; B in status and wait reasons; C B plus an `estimate` command for a workload or job, per account.
- Sources: Berryman, PDF p. 391: outputs should let the model anticipate what it gets, without "just-in-case-it's-helpful" content.
- Chosen (recommended): C. Job summaries gain a compact `estimate` (expected finish, or expected start for waiting jobs, with sample count). `agent estimate WORKLOAD|JOB_ID` returns per eligible account: run, setup, upload, expected start and finish, interval, category and sample count. `submit --dry-run` includes the same.
- Consequences: D-12 exposes `estimate` as a read-only tool.
- Check: `test_d7_estimate_lists_every_eligible_account_with_its_category`, `test_d7_a_dry_run_and_a_queued_job_get_the_same_estimates`, `test_d7_summaries_show_the_expected_run_and_a_launched_jobs_finish`, `test_d7_a_dry_run_scans_each_workload_once`.

## D-8: Admission on shared machines: look at the machine, not only at our own runs (2026-12-22)
- Question: how to avoid handing out a GPU or memory that another user is using (G2).
- Options: A count only this runner's runs (today); B before each start, query the machine: GPUs via `nvidia-smi` (compute processes and free memory), memory via `/proc/meminfo`; C cooperative lock files per GPU (helps only between runner users).
- Sources: Maheswaran99, printed pp. 108, 112 (PDF pp. 2, 6): the mapper controls all jobs on a dedicated suite. A shared machine breaks that assumption, so ready times and free resources must be observed. The `nvidia-smi` query fields were own knowledge when built; they were checked against recorded help output of drivers 470 to 621 on 2026-12-23 (see "Verified after the merge").
- Chosen (recommended): B.
  - An SSH account may restrict which GPUs it may use, with `--gpus 0,2` (default: the first `gpu_limit`).
  - A GPU is free when it runs no compute process outside this run and its free memory covers the job's estimated peak GPU memory. With no estimate, the GPU must be unused.
  - A job waits, with a reason, while the machine's available memory is below 1.2 times its estimated peak.
  - This is best effort: another user can start between the check and the start. `docs/ssh.md` says so.
- Consequences: discovery records each machine's free memory and GPU use. `agent machines` shows them (D-12).
- Check: `test_d8_a_gpu_busy_with_another_users_process_is_not_handed_out`, `test_d8_a_job_waits_while_free_memory_is_below_the_margin_times_its_peak` (tests/test_admission.py, with the other `test_d8_*` tests there: reservation since the reading, failover, placement, GPU memory, unreadable GPU processes, and `test_d8_a_dispatch_cycle_reads_the_active_jobs_once_however_many_jobs_it_admits`).

## D-9: Per-job limits through the same systemd scope, off unless set (2026-12-22)
- Question: whether and how to cap a job's memory and CPU (G4).
- Options: A none; B `setrlimit`; C cgroup limits through the D-3 scope; D containers.
- Sources: own knowledge. `RLIMIT_AS` caps virtual address space, which CUDA programs reserve in large amounts, so it breaks GPU jobs. `RLIMIT_RSS` is not enforced on Linux. cgroup v2 `MemoryMax` and `CPUQuota` are enforced and report OOM kills in `memory.events`.
- Chosen (recommended): C. Optional `memory_limit` and `cpu_limit` per job, and per-account defaults for SSH machines. They are enforced only where the scope exists (D-3); elsewhere `doctor` and the job's summary say that no limit applies. A kill by the memory limit ends the run with cause `out_of_memory` (D-10). No limit is derived from estimates by default, since estimates err widely (Smith98, PDF p. 1). D is deferred with G5.
- Consequences: a lingering user manager becomes a recommended setup step on SSH machines; `doctor` checks it.
- Check: `test_d9_a_job_over_its_memory_limit_ends_out_of_memory`, which needs systemd and is skipped with a reason elsewhere.

## D-10: Failure causes, and automatic recovery only when the workload provably never started (2026-12-22)
- Question: what to do when a machine restarts, a VM disappears, or a supervisor dies (G6).
- Options: A report `failed` (today, `ssh_remote.py:299`); B retry any lost run automatically; C retry automatically only when the workload never started, and otherwise report the cause; D C plus automatic continuation of resumable jobs when the user enables it.
- Sources: DDIA, printed p. 134 (PDF p. 156): after a timeout "you simply don't know what happened", and retrying can perform an action several times unless the protocol deduplicates. A run whose workload began may have written results or spent quota, so repeating it is the user's call. `SKILL.md:125` and the resumability rules make continuing a stopped run the user's decision.
- Chosen (recommended): D, with continuation off by default.
  - Each attempt records a `cause`: `workload` (non-zero exit), `timeout`, `cancelled`, `out_of_memory`, `setup` (install or restore failed), or `lost` (the run ended without a result).
  - A `lost` run whose phase marker shows the workload never started gets a new attempt automatically, at most twice, and placement may choose another account.
  - A `lost` run whose workload started fails with that cause. With the new setting `auto_continue: true` it is continued from its verified checkpoint instead, when the job is resumable.
- Consequences: the phase markers of D-3 are the evidence. Agents see `cause` in summaries.
- Check: `test_d10_a_run_lost_before_its_workload_started_is_launched_again` (fake provider; a third loss fails), `test_d10_a_run_lost_before_its_workload_started_is_launched_again_on_the_machine` (the SSH helper and worker), `test_d10_a_relaunched_job_does_not_return_to_an_account_that_lost_its_run`, `test_d10_a_run_lost_after_its_workload_started_fails_with_cause_lost`, `test_d10_a_lost_run_whose_processes_still_run_is_not_known_to_be_unstarted`, `test_d10_auto_continue_resumes_only_resumable_jobs`, `test_d10_a_failed_runs_cause_comes_from_its_usage_where_the_provider_gives_none`, `test_d10_failure_causes_follow_one_rule`.

## D-11: SSH transfers and remote storage: resumable uploads, shared environments, a jump host (2026-12-22)
- Question: how uploads survive unstable links (G7), how runs share installs (G8), how to reach machines behind a bastion (G1), and the audit's remote findings.
- Options for uploads: A as today; B resumable SFTP (a part file named after the digest, resumed from its size); C the system's `rsync`/`scp`.
- Sources: own knowledge and the code. Integrity is already checked at unpack, where every file is verified against the manifest digest (`ssh_remote.py:_unpack_once`). The audit: `payload.zip` is kept after unpacking but never reused (`ssh.py:373-387`), about 1.55 times the needed storage; download listings hash project copies that are then skipped.
- Chosen (recommended):
  - Uploads: B. It keeps one SSH stack with strict host keys (`ssh.py:224`) instead of depending on the local OpenSSH configuration.
  - The archive is deleted once the bundle is marked ready.
  - The download listing skips files the client already holds, compared by size and mtime.
  - Virtual environments are cached by SHA-256 of the requirements file plus the Python version. Each is built once under a lock, kept read-only, and shared by runs.
  - Helper versions that no run uses are removed.
  - A single-hop `--jump USER@HOST[:PORT]`, with strict host keys on both hops.
  - `~/.ssh/config` stays unread.
- Consequences: `agent cleanup` lists cached environments too.
- Check: `test_d11_an_upload_cut_halfway_resumes_from_its_offset`, `test_d11_the_archive_is_removed_once_the_bundle_is_ready`, `test_d11_runs_with_the_same_requirements_share_one_environment` (tests/test_transfers.py, with the other `test_d11_*` tests there: environments under cancel and timeout, helper pruning, cleanup, the jump connection with fakes); `test_d5_an_upload_cut_off_and_resumed_counts_the_time_of_both_calls`; `test_d11_a_job_reaches_its_machine_through_a_jump_host` (real SSH, D-14).

## D-12: LLM interface: an MCP server over the same agent methods, with approval enforced by the client (2026-12-22)
- Question: how an LLM drives the runner by calling predetermined operations, without composing commands or code (G9).
- Options: A CLI and skill only (today); B an MCP server only; C an MCP server for agents that speak MCP, with the CLI and skill kept for the rest.
- Sources:
  - Berryman, PDF p. 388: limit the number of tools; tools should partition the domain without overlap; "Do not copy your web API into the prompt!"
  - PDF p. 391: leave "just-in-case" content out of outputs.
  - PDF p. 392: phrase errors in the terms of the tool's definition, not as internal error text.
  - PDF pp. 392–393: an instruction such as "double-check with the user" in a tool description is not enough, because "Models are inherently undependable". The application layer must intercept dangerous calls and get sign-off.
  - Berryman ch. 9, PDF pp. 442–443: a system message is "basically a strong suggestion and nothing more"; fixed workflow steps beat a free agent.
  - Today the approval rules live only in `SKILL.md` text, which these pages call insufficient.
  - MCP tool annotations (read-only, destructive, idempotent hints) and per-tool permission rules in clients such as Claude Code are own knowledge, to be checked against the MCP specification before building.
- Chosen (recommended): C. `compute-runner mcp` serves stdio MCP through the official Python SDK, as an optional extra.
  - Read tools are marked read-only: `overview`, `status`, `changes`, `logs`, `outputs`, `accounts`, `running`, `machines`, `estimate`, `wait`, `cleanup_report`.
  - Action tools are marked as changing state: `submit`, `retry`, `continue_run`, `move`, `cancel`. The client asks before each call unless the user allows it.
  - Account, credential, service, `resolve` and `cleanup --delete` operations are not exposed at all.
  - The CLI adds `agent machines`, `agent estimate` and `agent logs --batch` (short tails of several jobs).
  - Status gets slimmer: parameters shared across an experiment's jobs once per experiment, the redundant `outputs_ready` dropped, and the batch ID once per response. In the audit, parameters are 44% of a 100-job status response.
  - `SKILL.md` and `docs/agent.md` describe both doors.
- Consequences: CLI responses change shape (`schema_version` 2 for status), and the skill moves with them.
- Check: `test_d12_mcp_lists_the_agent_tools_with_their_annotations`, `test_d12_mcp_exposes_no_account_or_credential_operation` (tests/test_mcp.py, with the other `test_d12_*` tests there; they skip without the `mcp` extra), `test_d12_the_mcp_workload_takes_the_options_of_the_submit_commands`, `test_d12_the_mcp_workload_passes_params_and_inputs_as_mappings` (tests/test_cli_commands.py; they run without the extra), `test_d12_status_lists_shared_params_once_per_experiment` (tests/test_agent.py).

## D-13: Local storage and speed findings of the audit (2026-12-22)
- Question: which of the audit's local findings to fix, and how.
- Options: per finding, as the audit listed them; the recommendations are taken below.
- Sources: the audit, measured on a copy of the owner's queue and on synthetic data:
  - An unchanged 200 MiB project is screened and zipped again in 18.3 s, 16.9 s of it the secret screen; 438 of 494 jobs reused a source digest.
  - Five `resume` bundles hold 9.67 GB of the 10.24 GB in `bundles/`.
  - Hard-linked archives are counted twice by cleanup.
  - The worker rewrites `worker.json` and `accounts.json` every cycle even when nothing changed.
  - 132 of 147 cached logs duplicate `run.log`.
  - Kaggle bundle readiness is checked per job: 624 calls for 293 account and dataset pairs.
  - `config.json` and `credentials.json` are written without a lock.
  - `atomic_write` does not sync the folder.
  - An existing `payload.zip` is trusted without a check.
- Chosen (recommended):
  - Hash the files first and skip screening and zipping when the bundle exists and was screened by the current screen version. Then speed the screen up with one combined pattern and by skipping binary files.
  - Delete `resume` and `job:` bundles once the job that used them has finished and downloaded; a retry rebuilds them from the run folder and refuses with a clear message when those files changed.
  - Count each (device, inode) once, and remove the `dataset/` hard link once Kaggle has accepted the dataset.
  - Write state files only on change, and keep one SQLite connection per thread.
  - Delete a cached log once `run.log` is downloaded.
  - Remember Kaggle readiness per (account, digest) in the worker's memory.
  - Lock config and credentials writes.
  - fsync the parent folder after an atomic rename.
  - Verify an existing archive's digest before trusting it.
  - Reuse a running job's live log snapshot for `poll_seconds`.
  - Fix `SKILL.md:117`.
- Consequences: none on the interface.
- Check: tests in `tests/`:
  - bundles: `test_d13_an_unchanged_project_is_not_screened_or_zipped_again`, `test_d13_a_saved_archive_that_does_not_match_its_digest_is_rebuilt`, `test_d13_a_file_that_changes_between_hashing_and_archiving_is_refused`, `test_d13_a_resume_bundle_is_released_after_its_job_and_rebuilt_on_retry`, `test_d13_a_job_input_bundle_is_released_only_while_every_job_takes_it_as_a_job_input`, `test_d13_an_archive_stays_while_a_rebuild_from_its_run_folder_would_be_refused`;
  - secret screen: `test_d13_the_combined_screen_detects_what_each_pattern_detects`, `test_d13_each_kind_matches_where_its_original_pattern_did`;
  - cleanup and Kaggle: `test_d13_cleanup_counts_a_hard_linked_archive_once`, `test_d13_the_dataset_link_is_removed_once_kaggle_accepts_it`, `test_d13_kaggle_bundle_readiness_is_checked_once_per_account`, `test_d13_a_kaggle_attempt_folder_holds_only_what_the_push_reads`;
  - worker, logs and store: `test_d13_an_idle_worker_cycle_writes_only_its_heartbeat`, `test_d13_a_cached_log_is_dropped_once_run_log_is_downloaded`, `test_d13_a_live_log_snapshot_is_reused_within_poll_seconds`, `test_d13_a_store_call_inside_another_joins_its_transaction`, `test_d13_an_error_inside_a_nested_store_call_undoes_only_its_own_changes`, `test_d13_a_write_inside_a_read_transaction_is_refused`, `test_d13_an_atomic_write_syncs_its_folder_after_the_rename`;
  - locks: `test_d13_concurrent_account_adds_keep_both_accounts`.

## D-14: Real SSH in the routine tests, through throwaway OpenSSH containers (2026-12-22)
- Question: how to test against real SSH routinely (G10).
- Options: A keep the opt-in test; B a pytest fixture that starts an OpenSSH server in a container on localhost with a generated key, plus a second container as jump host, skipped with a reason when no container engine is usable; C an in-process paramiko server.
- Sources: own knowledge. C would need a hand-written shell and SFTP server, so it tests a fake rather than OpenSSH.
- Chosen (recommended): B. On this machine `docker` is installed, but the user cannot reach its socket (checked 2026-12-22). Joining the `docker` group or installing rootless `podman` is the owner's decision; until then these tests skip, and say why. The requirements-environment test likewise skips when `ensurepip` is missing, as it is on this machine (audit).
- Consequences: D-3's systemd assumption, D-11's resume and jump host, and D-10's lost-run handling get a real-OpenSSH test.
- Check: the fixture (tests/real_ssh.py) runs `test_real_ssh_server` and `test_d11_a_job_reaches_its_machine_through_a_jump_host`, with `test_d11_an_upload_cut_off_over_real_sftp_resumes`, `test_d11_runs_with_the_same_requirements_share_one_environment_on_a_real_machine` and `test_d10_a_run_whose_supervisor_is_killed_is_reported_lost` (tests/test_real_ssh.py). Not yet run: see phase 6 below.

## Small points decided in the session (2026-12-22)
- Tests that prove a decision are named `test_d<n>_<what it proves>`, in the project's sentence style.
- Sampling: processes every 5 s, GPUs every 15 s; the usage file is rewritten every 30 s; the run folder's series is capped at 720 points.
- Estimates: the 20 most recent runs per category, a 90% Chebyshev interval (k = √10), at least 2 runs.
- Placement: aging σ = 10 events; memory admission margin 1.2; `placement` defaults to `preference`.
- Lost-before-start retries: at most 2 per job.

## Changes made while building phase 1 (2026-12-22)
- **D-4, where manifests live.**
  - Planned: a `bundles` table in the database.
  - Built: no table. A bundle's file list stays once, inside its own `payload.zip`, and `bundle.bundle_manifest` reads it from there. Beside the archive sit two small files: `screened` (the screen version that checked it) and, once the archive is released, `manifest.json`.
  - Why: the table would have been a second copy of every manifest. Providers, which have no database, read the list at launch. A source bundle can only be deleted by `cleanup --include-snapshots`, which never takes one that an uncollected job uses.
  - Consequence: in that manual case, a later re-download fetches the project copies too, rather than losing the list.
  - The schema still becomes 5: records lose file lists, and output receipts lose their derivable `path`, so older versions must refuse the queue.
- **D-13, screen speed.**
  - "Skip binary files" was dropped, because it would stop finding credentials inside binary files.
  - Instead, hashing first means files that are already saved are not screened again, and the patterns run as one combined expression.
- **D-13, released archives.** Bundles made from another job's downloaded outputs (`job:` inputs, `resume`) lose their archive in the worker's daily pass, which now runs whatever `retention_days` says. Three conditions apply:
  - every job using the bundle is collected;
  - each of those jobs uses it only as such an input;
  - the archive is at least a day old.

  `retry` and `continue` rebuild it from the run folder. A rebuild that does not match the kept manifest is refused.
- **D-13, worker writes.** The check `test_d13_an_idle_worker_writes_no_state_files` became `test_d13_an_idle_worker_cycle_writes_only_its_heartbeat`, because `worker.json` carries the heartbeat that `health` and `wait` read.

## Changes made while building phase 2 (2026-12-22)
Facts checked on the build machine (Ubuntu, systemd 259, cgroup v2, the owner's user manager lingers), which turn parts of D-3's own knowledge into observations: `systemd-run --user --scope` makes a scope without root; its cgroup holds `memory.peak`, `memory.events`, `memory.stat`, `cpu.stat` and the limits asked for (`memory.max`, `cpu.max`); a process over `MemoryMax` with `MemorySwapMax=0` is killed; with `--collect` the scope and its files are gone as soon as its last process exits; `systemd-run` executes the command in its own process, so the PID stays. Not observed: a real non-interactive SSH login using the scope (D-14 will run it), systemd older than 253, and real Kaggle and real GPUs.

- **D-3, where the scope sits.**
  - Planned: the workload in a scope.
  - Built: the supervisor starts inside the scope and the workload is its child.
  - Why: a scope disappears with its last process, so a supervisor outside it could not read the final counts.
  - Consequences: the supervisor (tens of MB) counts inside the run's memory limit, and its own CPU time is subtracted from the scope's.
  - The scope gets `OOMPolicy=continue`: without it, this machine's default policy (`DefaultOOMPolicy=stop`) stopped the whole scope after a kill, and the run was recorded as `cancelled`.
  - `start` probes the scope with the run's own options first. When the probe fails, the run starts without a scope and its record says no limit was enforced.
- **D-3, what peak memory means.**
  - Planned: the Pss sum, or cgroup `memory.peak`.
  - Built: always the sampled Pss sum of the run's processes. `memory.peak` is kept apart as `charged_peak_bytes`.
  - Why: `memory.peak` also charges the page cache of files the run read (Linux cgroup-v2 documentation; own knowledge, not tested here), which a machine can reclaim.
  - Consequence: one meaning on every machine and method, at the cost of missing peaks shorter than the 5-second sampling.
- **D-3, files.** The run records `kgr/phases` and `kgr/usage.json`, not `.kgr/`. Nothing shows whether Kaggle keeps hidden folders among outputs; in the owner's history no Kaggle output was ever a hidden file. The run folder gets `usage.json`.
- **D-3, phases.** The phases are `start` (before the first mark: interpreter or notebook kernel), `install` (venv creation by the supervisor, requirements by the runtime), `restore` and `workload`.
- **D-3, machine profile.** The profile is the run's view of the machine: cores and memory within its cgroup's limits, and the GPUs it can see. One machine can therefore have several `machines` rows, for example a CPU job's and a GPU job's, or a job with a `core_limit`. Phase 3 groups by account and CPU model where it needs the machine itself.
- **D-3, robustness.** A failure to measure never stops supervising or loses the result: the run's log notes it and the run goes unmeasured.
- **D-3, Kaggle.** The runtime measures the whole container from a daemon thread and saves its final record at interpreter exit. A notebook killed by Kaggle keeps its last periodic save (at most 30 s old, `final: false`).
- **D-9, names.**
  - Planned: `memory_limit` and `cpu_limit`.
  - Built: `memory_limit` (bytes, or a size such as `8GiB`, parsed by pydantic's `ByteSize`) and `core_limit` (cores). `cpu_limit` already means an account's number of CPU job slots.
  - A memory limit also sets `MemorySwapMax=0`, so a job over its limit is stopped rather than swapping on a shared machine.
  - `CPUQuota` is `core_limit × 100 %`.
  - New account setting `scope` (default on, `account add ssh --no-scope`) to keep a machine's runs out of scopes.
- **D-10, lost runs.**
  - A lost-before-start attempt gets the new attempt state `lost`, which ends it as `rejected` does (`models.ENDED`). The job then queues again on the worker's existing path for a retryable rejection, with its uploads checked again on the machine. Failover never takes it back to an account that lost one of its runs.
  - These attempt states are what makes the queue schema 6: version 5 cannot load them.
  - The test name says "launched again" rather than "retried once elsewhere": choosing another machine is placement's work (D-6, phase 3).
  - "Provably never started" also requires that no process of the run is left. A supervisor that died alone leaves its run going, unwatched, and it could still start the workload. Then the evidence counts as unknown, and the job fails with cause `lost` instead of launching a second copy.
- **D-10, causes on Kaggle.** Kaggle reports no cause. A failed Kaggle run is `workload` until its usage record arrives with its outputs; then `runtime.failure_cause` (the rule the SSH supervisor uses) makes it `setup` or `out_of_memory` where the record shows that.
- **D-10, auto_continue.**
  - It continues a lost job once its outputs are downloaded, under the request key `auto-continue:JOB`, so a repeat replays the first continuation.
  - A job that was itself continued is continued only from a checkpoint whose SHA-256 differs from the one it got.
  - Known gap: if the worker stops between saving such a job's outputs and continuing it, the job is not continued automatically; `continue` still works by hand.
- **D-4, usage reaches the queue with the outputs.** The sink always fetches `kgr/usage.json`, whatever `output_patterns` say. A job with `auto_download: false` gets its usage row when its outputs are downloaded.

## Changes made while building phase 3 (2026-12-22)
- **Workflow.** From phase 3 on, the build happens on the branch `phase-3-estimates` in the worktree `/home/dimpap/compute-runner-dev`, merged into main when finished (owner's decision). The installed copy no longer runs half-built code. The branch's first commit (`acb9a30`) is phase 2.
- **D-5, the interval.** Smith98 was opened again (see D-5's sources): the interval bounds one new run, mean ± √10·s, with no division by √n. `estimates.K` and the first D-5 test follow it.
- **D-5, which runs count.** Only succeeded runs with a final usage record count. Failed, cut-off and unmeasured runs predict nothing about a successful run's length. Pools (CPU, GPU) are estimated apart. Each category's rows must share the job's pool, which D-5 did not name.
- **D-5, speed factors.** They are least squares over the log ratios of each pair of accounts that ran the same workload (name, params, source), solved by Gauss–Seidel. Each group of accounts linked that way is normalised on its own. An account outside every group, or a group never compared with another, counts as average speed (f = 1). All own reasoning: Smith98's traces are one machine each.
- **D-5, setup and upload.**
  - Setup for an account is the mean of its recent runs' setup phases plus the provider's start delay, the time from acceptance to running on the worker's clock.
  - Upload is the bytes the account lacks divided by its measured rate. Every bundle upload, dataset copies included, is timed. A call under 1 s only found the bundle there and times nothing.
  - Kaggle's processing time after an upload is not included.
  - The queue becomes schema 7: the `uploads` table and `usage.start_delay`.
- **D-5, remaining time.** It is the estimate minus the time taken so far, counting setup until the run is reported running; past the mean, the interval's top; past that, as long again as it took. The last rule is own knowledge: run times are heavy-tailed, and the Tsafrir paper behind "raise an outlived estimate" could not be obtained. A job overdue in the provider's queue follows the same rule, so its slot is never taken as free.
- **D-6, aging.**
  - Maheswaran99 divides the wall-clock completion time c_ij = b_i + e_ij by ζ (printed pp. 110–111, 119) and does not say where its clock starts.
  - Divided on Unix time, one event of age would outweigh any difference in run time. So the time from the mapping event to the completion is divided instead (own reasoning).
  - A job's age is its waiting time divided by `poll_seconds`, the number of dispatch cycles it waited, so jobs are not written every cycle. The paper counts remappings from the first mapping (printed p. 119). Here the count starts at the job's creation and includes cycles the worker was stopped.
- **D-6, admission.**
  - A placed job starts only when its slot is free in the model and the account also admits it now, counting jobs preparing there. Otherwise it waits with a reason naming the account and the expected free time, to the minute.
  - Under `placement: estimate`, unpinned jobs with an estimate move whatever `failover` says; pinned jobs keep the failover policies. Failover and placement share one rule (`Placement.reach`) for which accounts a job can reach.
  - The memory check compares the estimate's peak with the most memory any run on the account could use (the largest `memory_bytes` among its machine profiles), because a profile is a run's view, which a job's limit can shrink.
- **D-6, pinned.** A job is pinned when its request names an account: submit, retry, continue, move. A retry or continuation without one inherits the parent's flag. `move` pins and places in one write.
- **D-7.**
  - Summaries carry `estimate` with `run` and `runs`, plus `finish` for a launched job, on the job's current account.
  - `agent estimate` takes a workload (as `agent submit` does) or job IDs; `submit --dry-run` includes the same list.
  - A dry run's bundles have sizes but no digests yet, so all of them count as uploads, and the category that needs the source digest cannot match.
- **Not measured.** The cost of a dispatch cycle under `estimate`: Min-min is O(n²·m) for n waiting jobs and m slots. No benchmark or replay ran in this phase. The replay that would compare Min-min with Sufferage, or `estimate` with `preference`, on the owner's history is an experiment that comes with its parameters first.

## Changes made while building phase 4 (2026-12-22)
- **Settings.** SSH accounts gain `gpus` (`--gpus 0,2`; without `--gpu-limit` it sets the limit to their number; `--gpus none` removes the list) and `jump` (`--jump USER@HOST[:PORT]`; `--jump none`). `gpu_limit` may not exceed the GPUs `gpus` names.
- **D-8, one reading per discovery.** The helper's `inventory` returns the runs, `MemAvailable` and each GPU's free memory and compute processes in one call. It replaces two calls (`runs`, and `info`, which also probed systemd scopes each time). `info` takes GPU names from the same parser. Saved discoveries gain `memory_available` and `gpus`.
- **D-8, whose GPU processes.** Planned: a process without the runner's marker is another user's. Built: a process that carries none of the markers of this work directory's live runs. Otherwise the leftover processes of a run whose supervisor died, or another queue's runs, would hold a GPU unseen and it would be handed out again.
- **D-8, nvidia-smi.** The query fields (`index,uuid,name,memory.total,memory.free`; `gpu_uuid,pid` of `--query-compute-apps`) are own knowledge. NVIDIA's documentation confirms `--query-gpu=uuid` and `--query-compute-apps` but does not list the compute-apps fields, and the build machine has no nvidia-smi. Rows that do not parse are skipped. A failed process query means "unknown", which blocks nothing, and `doctor` says so.
- **D-8, admission.** One rule, `Capacity.admission`, checked on the job's own account, on failover targets, at placement's chosen slot, in placement's candidates, and again after uploads:
  - Memory: wait while the available memory, less the estimated peaks of this queue's runs on the account accepted after the reading (not in it yet), is below 1.2 × the job's estimated peak.
  - GPU memory: some free GPU must have the job's estimated GPU peak free, after the runs started since the reading take the GPUs with the most free memory, as submit hands them out (own reasoning).
  - Without an estimate or a reading, only the slots decide (today's behaviour).
  - A refused job holds the later jobs of its account and pool for the cycle, so a large job is not starved by small ones behind it (own reasoning). They wait with "Queued behind a job waiting for memory on ACCOUNT".
  - GPUs other processes use take GPU slots, beyond any GPUs `gpus` names in excess of `gpu_limit`.
  - One Estimator per dispatch cycle now serves placement and admission.
- **D-8, submit.** The GPU comes from a fresh reading at the start: allowed, not held by this runner, no other process, the most free memory; ties go to the lowest index.
- **D-8, limitation.** A run of this queue accepted before the reading but not yet at its peak counts only with what it used then. Reserving peak minus current use, from the run's usage file, would close that; not built.
- **D-11, uploads.** The part file is `bundles/DIGEST/payload.zip.part`. One helper call gives its size and SHA-256. It is continued only when it is no longer than the archive and the archive's first bytes hash the same, since an archive built again may compress differently (own reasoning). It is opened `r+b` and sought to its end, not with SFTP's append flag, which some servers ignore (own knowledge), and renamed only at full size. The upload time recorded for D-5 now includes calls that failed partway, because the call that resumes sends only the rest.
- **D-11, the archive** is deleted once the bundle is marked ready, with any part, and only inside the bundle's own folder. Bundles made ready by earlier versions keep theirs until cleanup.
- **D-11, downloads.** Planned: skip files the client holds, by size and mtime. Built: the listing gives name, size and mtime and no hash; the sink chooses by name before anything is read; the adapter hashes while streaming and checks size and mtime again before keeping a file. SFTP gives whole seconds, so a rewrite of the same size within the second it was listed in goes unseen.
- **D-11, environments.**
  - The key also includes the interpreter's real path, since system site packages tie an environment to its interpreter (own reasoning).
  - `envs/KEY` is built under `envs/KEY.lock`, marked ready, then made read-only. `KEY.used` records the last use. `state.json` names the environment. The lock file outlives a removed environment.
  - The build runs as a step of the run, under its deadline and cancel and measured like the workload, before the workload starts. The launch config's `requirements_installed` stops the runtime from installing again.
- **D-11, helper versions** are pruned after a new one is uploaded, unless a process of the user runs the file. A call whose helper another runner pruned fails transiently and uploads it again.
- **D-11, jump host.** A single hop through a direct-tcpip channel; both connections are made again when either drops. `--trust-new-host` trusts and prints both keys, the jump host's first, then the machine's, read through a login to the jump host. Exports carry `jump_host_keys`. Imports now read an export as a saved record, so settings a newer version added are dropped rather than refused. Tested with fakes; the real test belongs to D-14.
- **D-11, cleanup.** An environment may go once last used before the cutoff while no job of this queue is active on its account. The machine refuses while a live supervisor names it.
- **Known risk.** Two queues uploading the same bundle to one machine at once share one part file. A mixed result fails verification at unpack, as a definitive error that blocks the job until it is retried.

## Changes made while building phase 5 (2026-12-22)
- **Sources checked before building.**
  - MCP specification, schema 2026-07-28, `ToolAnnotations`: four hints with their defaults (readOnlyHint false; destructiveHint true and idempotentHint false, both meaningful only when readOnlyHint is false; openWorldHint true). "All properties in ToolAnnotations are hints", and "Clients should never make tool use decisions based on ToolAnnotations received from untrusted servers."
  - Claude Code's MCP documentation, "Require approval for a specific tool": a tool whose `tools/list` entry has `_meta["anthropic/requiresUserInteraction"]: true` prompts on every call, in every permission mode, and allow rules do not skip it. Registration: `claude mcp add --transport stdio NAME -- COMMAND`.
  - The Python SDK is mcp 2.4, where FastMCP became `MCPServer`.
- **D-12, the server.** `compute-runner mcp`, behind the optional `mcp` extra, serves 16 tools from one table. Each call uses a fresh AgentClient, so settings changed during a session apply. The agent's errors come back as error results whose text is the message alone (Berryman PDF p. 392). The submit and estimate workload is built by the CLI's own code (`workloads.workload_specs`).
- **D-12, the hints.** Read tools are read-only; the ones that may ask a provider now (`logs`, `accounts`, `running`, `machines`, `cleanup_report`) are open-world. `submit`, `retry`, `continue_run` and `move` are additive and idempotent: a request key replays. `cancel` is destructive and idempotent.
- **D-12, approval: a choice beyond the decision.** D-12 had the client ask before each action "unless the user allows it". Because hints are untrusted, `move` (it may copy a private dataset to another account) and `cancel` (it stops work) also carry `anthropic/requiresUserInteraction`, so Claude Code asks before every call even in bypass mode. SKILL.md already made both conditional on the user's approval, and Berryman PDF pp. 392–393 puts that sign-off in the application layer. A `-p` run cannot call them; the CLI still can. `submit`, `retry` and `continue_run` follow the client's normal rules.
- **D-12, left out as tools.** `runtime`, `inputs` and `health` (D-12 does not list them; every answer carries `worker`), as well as accounts, credentials, service, init, resolve and deleting cleanup.
- **D-12, status schema 2.**
  - Parameters that every job of one workload name on a page shares are listed once under `experiments`; each job keeps what differs. This applies to two or more jobs, and values compare as JSON.
  - `outputs_ready` is dropped; `downloads` says the same.
  - A batch's ID appears once in a batch's response, and its jobs carry `batch_index`. Jobs outside any batch carry no batch key.
  - `changes`, `overview` and `outputs` moved to version 2 with it.
- **D-12, `agent machines`.** Each SSH account's last reading (D-8), or a live one: available memory; the allowed GPUs with `other_processes` and `ours`; and the measured profile. The profile takes the newest run's CPU model and Python, with the most cores and memory seen on that model, since a job's limits shrink what its run records.
- **D-12, `agent logs --batch`.** The ends of a batch's logs, filterable by state and paged. One `max_bytes` covers the whole page and is split evenly among its jobs, so by default a page is no larger than one log (own reasoning; Berryman PDF p. 391). A page takes no live snapshot of a running job unless `refresh`, because a snapshot takes up to 20 s on Kaggle. It shows the copy an earlier read saved, with `cached_at`, or `log: null`.
- **Not verified.** A real stdio session with Claude Code, and its treatment of the hints and `_meta`, rest on its documentation. `requirements.lock` lists no MCP packages, and regenerating it is the owner's call.

## Changes made while building phase 6 (2026-12-22)
- **D-14, built but not run.** No container engine is usable on the build machine: the user cannot reach Docker's socket, Podman is not installed, and there is no OpenSSH server. The five tests skip, and the skip names the remedy, which is the owner's decision. Every Docker flag was checked against the client's own `--help` output; their behaviour, the image build and the sshd options are unverified until the tests first run.
- **D-14, the fixture.**
  - It uses the first engine that answers `info` (Docker, then Podman) and builds and keeps the image `compute-runner-test-sshd:1` (python:3.12-slim with openssh-server, so environments really build).
  - Each session gets a login key (ed25519, made with `cryptography`) and a network with two containers, `machine` and `jump`, published on 127.0.0.1 only. `machine` resolves only inside the network, so a connection to it must go through the jump host.
  - Each test gets its own HOME, configuration and state folders, and trusts host keys through the product's `trust_host()`, never the owner's `known_hosts`.
- **D-14, coverage.** A job and its outputs (measured from /proc), the jump host, an upload cut off and resumed over a real SFTP server, two runs sharing one environment, and a run whose supervisor is killed (lost). The containers run no systemd user manager, so D-3 and D-9 scopes stay covered only by the local tests.
- **D-14, the opt-in test.** The `KGR_TEST_SSH` test is replaced by the fixture. The marker `real_ssh` selects or leaves out the new tests.
- **The first run is a check that takes minutes.** It pulls the base image and installs packages over the network, so its parameters go to the owner before it runs.

## Changes made after the review of phases 1–6 (2026-12-22)
An independent review of the whole build (`a83f0a4..33a5cdf`) checked it against the owner's coding style and the entries above. It found nothing important, 9 moderate findings (R-1 to R-9) and 6 nits (R-10 to R-15). All were fixed, apart from the two noted at the end. No decision above changed.
- **Speed (R-1).** A dispatch pass reads the queue's active jobs once: its `Cycle` holds one `Capacity`, as it holds one `Estimator`. Each run the pass launches is added to it (`Capacity.track`), so D-8 admission still counts runs started since the machine's reading. Before, every admission check read every active job again, also for Kaggle-only queues.
- **Store transactions (R-2, D-13).** `Store.transaction(write=)` owns every transaction: the outer block begins it (IMMEDIATE to write), and a nested block joins through a savepoint. Before, a nested write call would have failed, although the docstring said it joins. A write inside a read transaction is refused, because SQLite's upgrade of a read can fail in WAL mode (own knowledge). `Store.connection()` is the plain connection in autocommit mode.
- **One implementation per concept (R-3, R-5, R-6).**
  - The remote side's readers of nvidia-smi, `/proc/PID/stat`, a process's environment, `/proc/meminfo` and the process list are in `runtime.py` once, used by the D-3 sampler and the D-8 inventory alike. One behaviour changed: a GPU whose name holds commas was dropped from D-3 measurement and is now measured.
  - `JobRecord.bundles()` names the bundles a job uses, for uploads, cleanup and estimates.
  - `views.EstimateView` estimates a workload for the CLI dry run and the agent alike, and `agent submit --dry-run` scans each project once.
- **Behaviour on the class that owns the data (R-4, R-15).** A GPU's use is a `GpuUse` (free, busy, most free first); the memory and GPU-memory checks of D-8 are methods of `Discovery`. `JobRecord.lost_attempts` counts D-10's lost attempts.
- **Compact classes (R-7).**
  - `UsageHistory` (`history.py`) owns the usage, machines and uploads tables that were in `Store`. Their schema stays in `Store`'s one migration.
  - `SshConnection` holds the logins, jump-host tunnel, host-key trust, commands and SFTP that were in `SshProvider`.
  - The available memory placement uses (D-6) now comes from the machine the account reaches now, the newest CPU model, as the profiles already did. Before, a smaller replacement machine kept its predecessor's memory.
- **Tests (R-8, R-9).**
  - Shared helpers live in `tests/conftest.py` (`record_run`, `workload_job`, `Machine`) and `tests/fake_ssh.py` (the SSH fakes, beside `tests/real_ssh.py`); no test module imports another.
  - Tests that proved less than their names were strengthened: the schema-4 migration, the archive digest, the preview's source, the dry run's figures, the upper estimate against quota, preference among free slots, more runs than the recent limit, the 1.2 margin to the byte, and failures to measure in every part of the sampler.
  - Tests were added for nested store calls, D-13's folder fsync and the release of `job:` input bundles.
  - Two tests were renamed to say what they test: `test_d5_each_group_of_accounts_…` and `test_d8_…_below_the_margin_times_its_peak`.
  - D-1's check was false: `docs/ssh.md` now has "Kinds of machines", which also gives D-2's advice of a separate login on shared servers.
- **Nits (R-10 to R-15).**
  - Names in the uploaded helper have one meaning each. Its environment command is `prepare_environment`; only the supervisor calls it, with its own copy.
  - `Placement.copies` returns a `Copies` value instead of `False`, `True` or `None`.
  - `Provider.submit` returns nothing.
  - The MCP workload passes `inputs` as a mapping, like `params`, and a test keeps its options equal to the submit commands'.
  - A pruned helper is recognised by an exit status of the command line (`HELPER_GONE_EXIT`, after `test -f`), not by Python's error text. A helper pruned in the instant between that check and Python opening it now gives a definitive error instead of a passing one.
  - The sampler period and the nvidia-smi timeout are named constants.
- **Docs.**
  - The "free slot" texts say what `free()` counts, and that memory admission or placement can still hold a job back.
  - SKILL.md states what differs between the tools and the commands.
  - The benchmark scripts behind `docs/measurements.md` are in `tools/measure/`, with their paths as arguments.
  - The package version is 0.7.0, since 0.6.0 cannot open a schema-7 queue.
  - `requirements.lock` lists the `mcp` extra's packages, at the versions the test run used. This settles the open point in phase 5.
- **Left as they are.**
  - `agent estimate WORKLOAD|JOB_ID` keeps its one argument, as D-7 decided.
  - Settings that exist for tests (`usage_intervals`, the environment's build steps) follow the existing `stop_grace_seconds` pattern.
  - The phase notes above keep the names of their time (`Placement.reach`, the `Store` readers).

## Found after the merge: released archives that were the only copies (2026-12-22)
- **What happened.**
  - The first worker on the merged code ran the D-13 release pass for the first time; the old worker predated phase 1.
  - It released 9,669,961,487 bytes in 28 archives of `job:` and `resume` bundles.
  - For 3 of them, the run folders they came from had been deleted earlier, outside the runner: `laya-el-finetune` runs 016, 018 and 019, one checkpoint of about 3.86 GB plus `latest.json` each. Those archives were the last local copies, and they are gone.
  - The other 25 archives' run folders hold their files at the recorded sizes (checked read-only after the pass; sizes only, not hashes).
  - The jobs that used the 3 bundles had all succeeded. The source jobs' outputs may still be on Kaggle; downloading them again is the owner's decision.
- **The flaw.** The rule assumed the run folder still held the files and did not check. Neither the D-13 tests nor the review covered a run folder deleted by hand.
- **The fix.** An archive is released only when every run folder it came from still holds its files unchanged, by the check a rebuild makes (`results.derived_root`, used by `Client._rebuild` and `Retention._remakeable`). One that fails the check stays as the only copy, and the worker log counts it. `JobRecord.derived_inputs` maps each such bundle to its `job:` reference. Each candidate's files are hashed once before release; a missing or resized file fails before any hashing.
- **Backup.** The queue as it was before the merge is at `~/.local/share/compute-runner/queue.schema6-before-0.7.sqlite3`. It holds no bundle archives.
- Check: `test_d13_an_archive_stays_while_a_rebuild_from_its_run_folder_would_be_refused` (tests/test_results.py). It fails when the check is skipped (verified).

## Verified after the merge (2026-12-23)
- **D-12 with a real Claude Code session.** This was not verified in phase 5. Claude Code 2.1.356 in headless mode (`claude -p`, model Haiku 5.5) called the server, registered with `--strict-mcp-config` as the only MCP server. Built-in tools were off (`--tools ""`), no session was saved, and user settings were not loaded (`--setting-sources project`, from an empty folder). The server was `compute-runner --state-dir T/state --config-dir T/config mcp` on a new, empty queue with no accounts. Each run allowed at most 4 turns and $0.50. Four runs, all chosen by the lead:
  1. `status` allowed: it ran and returned `schema_version` 2, and all 16 tools were listed.
  2. `cancel` (job `nope`) with an allow rule: denied, "MCPTool requires permission.", and listed in `permission_denials`.
  3. `cancel` (job `nope`) in `bypassPermissions`, without an allow rule: denied the same way.
  4. `retry` (job `nope`) with an allow rule, as a control: it ran, and the agent's error came back as a tool error in its own words, "Expected one matching job for nope; found 0".

  So `anthropic/requiresUserInteraction` denies the tool that carries it in a run that cannot ask, whatever the allow rules and the permission mode, while the other action tools follow the normal rules. `cancel` was tried; `move` carries the same flag and was not tried. The interactive prompt itself was not exercised. Total cost: about $0.004.
- **D-3 and D-8, the `nvidia-smi` fields and format.** They were own knowledge before; the build machine has no GPU. A helper checked them against sources on 2026-12-23.
  - NVIDIA's manual (docs.nvidia.com/deploy/nvidia-smi, the v620 text) names the options, `csv,noheader,nounits` and "Return code 2 - A supplied argument or flag is invalid", but does not list the query fields.
  - The fields come from NVIDIA's own `--help-query-gpu` and `--help-query-compute-apps` text, recorded verbatim on real machines with drivers 470.256.02 to 621.24 (github.com/utkuozdemir/nvidia_gpu_exporter, `internal/captures`). That is a third-party reproduction, backed by NVIDIA's own code using the same fields (DCGM, dcgm-exporter, NVFlare).
  - Verified:
    - every field the code queries exists (`index`, `uuid`, `name`, `memory.total`, `memory.free`, `memory.used`, `utilization.gpu`; `gpu_uuid`, `pid`, `used_memory`);
    - fields are separated by ", " and memory is in MiB;
    - an unavailable value is a bracketed token such as `[N/A]` without a comma, and the code reads it as unknown;
    - `--query-compute-apps` with no process prints nothing and exits 0, which the code reads as no processes;
    - an unknown field exits 2, which the code reads as a failure.
  - In MIG mode, on H100 and H200 with driver 590.48.01 run as root, a compute app's `gpu_uuid` is the parent GPU's, which the code matches. As a non-root user this is unverified: NVML returns the whole GPU's processes only to callers with "appropriate privileges".
  - Known limitation, left as is: in the dedicated mode (Kaggle), a GPU whose `memory.used` reads `[N/A]` (seen on GB10) is recorded with 0 GPU memory instead of unknown. Admission treats both alike.
  - Tests from the recorded output: `test_d8_gpu_use_reads_nvidia_smi_as_real_drivers_print_it`, `test_d3_a_run_on_a_gpu_in_mig_mode_is_measured_through_the_parent_gpu`. The fake `nvidia-smi` now fails like the real one on an unknown field (exit 2).

## Second review of the whole code (2026-12-23)
An independent review of the whole code at `aeddeef`, for modularity, DRY, SOLID, compact classes and readability, found 1 important, 11 moderate and 13 minor findings (Q-1 to Q-25).
- **Q-1, fixed at once.** Whether a released archive could be rebuilt was decided twice: in `Client` (`_job_output`, `_rebuild`) and again in `Retention._remakeable`. The two disagreed: the release did not require the source job's downloads to be complete, while a rebuild does. `results.derived_source` is now the one rule for where a `job:` input's files are; new inputs, rebuilds and the release all use it. The D-13 test was extended and renamed `test_d13_an_archive_stays_while_a_rebuild_from_its_run_folder_would_be_refused`; it fails under the old rule (verified).
- **The other 24, fixed at the owner's word ("fix everything").** Behaviour is unchanged except where noted.
  - **Modules (Q-3, Q-4, Q-5, Q-7).**
    - `files.py` holds the state directory's file primitives (atomic writes, durable renames, locks, JSON), so the adapters no longer import the queue module. `paths.config_path` names the configuration file, and `Config.read()` loads it.
    - `schema.py` holds the queue's schema and migrations, `Store` keeps connections, transactions and the queue's tables (608 → 464 lines), and `worker/state_files.WorkerFiles` owns the worker's lock, heartbeat and download claims, including the health reading `Client` did itself.
    - `providers/ssh_connection.py` holds host keys and `SshConnection`. `RemoteHelper` in `ssh.py` owns the work directory, helper calls and uploads. `SshProvider` keeps the contract (438 → 321 lines).
  - **Compact `Client` (Q-6).** Retries and continuations are `reruns.Reruns` (`Client` 530 → 394 lines). One `Client._queue` does the fingerprint, replay and commit for submissions and reruns alike. `JobRecord.new` builds a job record. `retry_batch` and `continue_batch` are removed (API change); `retry_jobs` and its continue counterpart remain. Request-key fingerprints are unchanged, so earlier keys still replay.
  - **Open/closed (Q-2).** Each adapter class declares what the front ends show: `title`, `secret_fields`, `reference_form`, `gpu_time_limited`, `default_login` (declared on `Provider`, read through `providers.adapter()` without loading paramiko or the Kaggle SDK). `PROVIDERS` comes from the `Literal`.
  - **One rule each (Q-8 to Q-11, Q-18, Q-21, Q-25).**
    - `Provider.logs()`/`live_log()` redact once in the base class.
    - `Discovery` extends `Inventory`.
    - `results.py` owns the run-folder layout (`JobRecord.legacy_folder`, `run_dir`, `record_provenance`).
    - `credentials` has one ordered login source. An old config naming both a key and a password file now shows the password file in `doctor` and export, which is what the login uses; a new test covers it.
    - One `runtime.read_json`.
    - `Provider.accepts(spec)`.
    - One `results.local_time` for times shown.
    - `ERRORS` beside `safe_message`.
    - `Provider.attached_inputs` beside `bundled_inputs`, with no callback seam.
    - The `client` ↔ `agent` import cycle is gone: `AgentClient()` without a client is removed, and `Client.agent()` remains.
  - **Readability (Q-16, Q-17, Q-19, Q-20, Q-22 to Q-24).** Named constants replace the magic numbers (timeouts, MiB, a day, back-off, name length, Kaggle's inline limits). Literals that restated `MOVABLE`, `COLLECTED`, `HALTED`, `PENDING` and `POOLS` are replaced, and `bundles_dir()` names the bundle folder. The Kaggle adapter has one paginating generator each for notebooks and datasets. The `AgentClient` helpers and the CLI options are each declared once. Two agent error texts now read "must be an integer of at least 0".
  - **Tests (Q-12 to Q-15).** One `cli` fixture and an autouse configuration-folder fixture replace the per-file scaffolding. `finish` and `finished_long_ago` live once in `conftest.py`, and the Kaggle bundle tests share three helpers. Two tests were added (`test_logs_leave_every_provider_redacted`, the login-source case), and none were renamed or removed.
  - **Left.**
    - Reading a Kaggle adapter attribute imports `requests` (not the Kaggle SDK); making it lazy in `providers/kaggle/` was outside the findings.
    - The `tools/measure/` scripts name the commit they measured; `measure1.py` and `measure2.py` no longer run on today's code, as their docstrings say.
    - Older records above keep the names of their time.

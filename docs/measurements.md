# Measurements

Every timing or size figure used in a design decision, with the setup it came from. Parameters are read from the scripts that ran; a parameter that was not recorded says so. Figures are cited from `docs/design-log.md`.

## Common setup (all runs of 2026-12-22)

| Parameter | Value |
| --- | --- |
| Machine | the owner's workstation: AMD Ryzen 9 9950X, 16 cores / 32 threads, 29 GiB RAM, Linux |
| Python | 3.12.3, the project's `.venv`, SQLite 3.46.1 |
| Working folder | `/tmp/claude-1000/s/788150525001/scratchpad`, on tmpfs. Timings therefore leave out disk cost (no real fsync or disk reads) |
| Code measured | the working tree at HEAD `a83f0a4` before the phase 1 changes, unless a row says otherwise |
| Background load | the owner's worker service was running (pid 202617), and other agents worked in parallel. Not controlled |
| Repetitions | best of N per figure, N given per row; no seeds unless given |

Scripts, in `tools/measure/`:
- Audit: `bench.py`, `bench2.py`, `bench3.py`, `measure1.py`–`measure5.py` and `hl.py`.
- Screen benchmark: `bench_screen.py`, `equivalence.py`, `equivalence2.py`, and `security_before.py` (a copy of `security.py` at HEAD `a83f0a4`).

They were copied from the scratchpad folder after the runs. Since then, the paths they had written in (the scratchpad's `state`, `s2` and `bench/` folders, `db/q.sqlite3`, and the two `security.py` files `equivalence.py` compares) are command-line arguments, each script's docstring says which, and the code is formatted to the project's lint rules; what they measure is unchanged. The copies have not been run.

## Data audit (D-4, D-13)

Source: a read-only copy of the owner's queue database, made on 2026-12-22 from `~/.local/share/compute-runner/queue.sqlite3` (9.9 MB): 494 jobs on 9 Kaggle accounts. Folder sizes were read with `du` on the live state directory (`~/.local/share/compute-runner`, about 10.2 GB), which was not changed.

| Figure | Setup | Result |
| --- | --- | --- |
| Re-snapshot of unchanged data | `bench.py`: 10 files of 20 MiB, each MiB made of 200 KiB `os.urandom` and 824 KiB of a repeated 16-byte pattern (no seed); `snapshot_bundle` with screening on, `ZIP_DEFLATED` at zlib's default level 6; 2 runs, the second with the bundle already saved; 1 repetition each | second run 18.3 s for 200 MiB, same digest; SHA-256 alone over the same files 0.12 s |
| Secret screen share | `bench2.py`: one 1 MiB chunk as above, screened 200 times (200 MiB); 1 repetition | 16.9 s |
| Slowest patterns | `bench3.py`: each pattern alone on a 1 MiB chunk as above and on 1 MiB of repeated log text; mean of 5 | "assigned credential" slowest, about 20 ms/MiB; all 14 about 85 ms/MiB |
| Source file lists in records | `measure2.py` on the copied queue; parse timings best of 5 | 6.69 MB of 7.59 MB of record bytes; 56 distinct source digests, 0.49 MB if each list were stored once; parsing all 494 records 51 ms with the lists, 18 ms without |
| Worker selection cost | `measure5.py`: the copied queue's 494 records replicated 20 times (9,880 jobs) in an in-memory SQLite database; best of 3 | `uncollected()` 99 ms with full records, 20 ms with slim records, 0.03 ms with a column and a partial index. On the real copy (`measure1.py`, best of 5): 5.9 ms |
| Agent status size | `measure4.py`: `agent status --limit 100` on the copied queue | 83 KB, roughly 21k tokens at 4 bytes per token (an estimate, not a tokenizer count); parameters 44% of the bytes |
| Hard-link double count | `hl.py`: one 1 MiB random bundle archive with a hard link in `uploads/`, cleanup report with `older_than_days=0` | reported 2 MiB reclaimable for 1 MiB on disk |
| Bundle folder sizes | `du` on the live state directory | 5 `resume` bundles 9.67 GB of 10.24 GB in `bundles/` |
| Call counts and redundant files | counted in the copied queue and the live state directory's file tree | 624 readiness calls for 293 account/dataset pairs; 132 of 147 cached logs duplicate `run.log`; `provenance.json` 9.76 MB over 478 attempts |
| Test suite | `pytest -q --ignore=tests/test_live_kaggle.py` at HEAD | 319 passed, 1 skipped; the venv test fails on this machine only (no `ensurepip`) |

## Secret screen benchmark (D-13)

Code: `security_before.py` (HEAD) against the phase 1 `security.py`.

| Parameter | Value |
| --- | --- |
| Corpus | 20 MiB: 10 MiB of seeded synthetic text, plus 10 MiB of `random.Random(13).randbytes` |
| Synthetic text | built with `random.Random(13)`; 5% of lines are near-misses (for example `password = os.environ['PW']`, `KAGGLE_KEY=<set me>`, `sk-short`); the other lines are 3–14 words drawn from a code and ML vocabulary |
| Chunking | 1 MiB chunks, each screened with the previous chunk's 512-byte tail, as `bundle.py` streams files |
| Repetitions | best of 3 per corpus part |
| Result | before 106 ms/MiB (9.4 MiB/s); after 27 ms/MiB (37 MiB/s); no secret detected in the corpus, by either version |

Equivalence, the check that both versions find exactly the same secrets (`tests/test_security.py` keeps a smaller corpus):

| Parameter | Value |
| --- | --- |
| Fuzzed samples | 300,000 from `random.Random(7)` (`equivalence.py`): 1–8 fragments each, from secret prefixes, keywords, separators, alphanumeric runs of 1–40 characters and hex runs of 31–40 characters |
| Targeted samples | 200,000 from `random.Random(11)` (`equivalence2.py`): JWT, AWS and `KAGGLE_KEY` shapes at their length boundaries, with edge characters around them |
| Compared | the match spans of every kind, the first kind found, and `redact_secrets` output in normal and strict mode |
| Result | identical on all 500,000 samples and on the 20 MiB corpus |

## Measurement checks in the test suite (D-3, D-9; phase 2)

These are pass/fail checks, not experiments: they assert that the sampler sees what a known workload does. They run in every `pytest` run, on the machine that runs the suite; on 2026-12-22 that was the machine in "Common setup", with cgroup v2, systemd 259 and a lingering user manager, so the scope cases ran. Values are the named constants at the top of the D-3 section of `tests/test_ssh.py`; all were chosen by the assistant (no paper).

| Parameter | Value | Why |
| --- | --- | --- |
| Sampling (`USAGE_INTERVALS`) | processes 0.2 s, GPUs 60 s, save 1 s | The supervisor ticks every 0.5 s, so processes are sampled at every tick; no GPU on the machine. Production: 5 s, 15 s, 30 s (`runtime.INTERVALS`) |
| Memory held (`ALLOCATED_BYTES`) | 200 MiB, by a child that starts a session of its own | Far above an idle interpreter (about 10 MB); only the run's marker finds such a child |
| Hold time (`HOLD_SECONDS`) | 2.0 s | At least three ticks, so samples see it |
| CPU burned (`BURN_SECONDS`) | 1.0 s in each of two processes | Two processes, so CPU time must be summed over the run |
| CPU tolerance (`CPU_TOLERANCE`) | measured within [2.0, 2.6] s | 0.6 s for three interpreter starts, the runtime and the allocation |
| Phase tolerance (`PHASE_TOLERANCE`) | 0.01 s | Phases add up to the run time by construction, up to rounding |
| Memory limit (`MEMORY_LIMIT`, D-9) | 150 MiB | Room for the supervisor, the runtime and the workload's interpreter |
| Over-limit attempt (`OVER_LIMIT_BYTES`) | 600 MiB (4 × the limit) | Certain to pass the limit |
| Core limit (`CORE_LIMIT`, D-9) | 1.5 cores | Fewer than the machine has, so the profile shows the cap |
| Runs | one per test case; `test_d3_usage_counts_every_process_of_the_run` runs twice, with and without a scope | |

Result on 2026-12-22 (full suite, 366 passed, 2 skipped: the opt-in real-SSH and live-Kaggle tests; 1 deselected: the requirements test, which needs `ensurepip`): every D-3 and D-9 check passed, in both the `cgroup` and the `proc` method.

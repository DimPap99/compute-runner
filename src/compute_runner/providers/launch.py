"""Launch packages every provider shares: the runtime's configuration and the code that starts it."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

import nbformat

from .. import runtime
from ..bundle import bundle_files, bundle_manifest
from ..models import JobRecord

# A script project travels inside its Kaggle notebook when its files hold at most INLINE_SOURCE_BYTES
# and their embedded form takes at most INLINE_JSON_CHARS, a margin below Kaggle's 1 MB source limit.
INLINE_SOURCE_BYTES = 2_000_000
INLINE_JSON_CHARS = 700_000


def _embedded(state_dir: Path, digest: str, *, compress: bool) -> tuple[list, dict[str, str]]:
    """A source bundle's manifest records, and its files as base64 text, gzip-compressed first when
    compress."""
    files = bundle_manifest(state_dir, digest)
    saved = bundle_files(state_dir, digest, files)
    encoded = {
        name: base64.b64encode(gzip.compress(data, mtime=0) if compress else data).decode()
        for name, data in saved.items()
    }
    return files, encoded


def inline_project(snapshot: dict, state_dir: Path) -> tuple[list, dict[str, str]] | None:
    """Embed a small script project within Kaggle's source-size limit: its manifest records and its
    compressed files (see _embedded), or None when it does not fit.

    Keep every snapshotted file and its hash. Large projects retain dataset
    transport; code-only projects need no asynchronous dataset creation.
    """
    source = snapshot["source"]
    if (
        snapshot.get("single_file")
        or snapshot.get("kind") != "script"
        or source["bytes"] > INLINE_SOURCE_BYTES
    ):
        return None
    files, embedded = _embedded(state_dir, source["digest"], compress=True)
    if len(json.dumps({"inline_gzip": embedded, "source_files": files})) > INLINE_JSON_CHARS:
        return None
    return files, embedded


def launch_config(job: JobRecord, state_dir: Path, inputs: dict, **location) -> dict:
    """The runtime configuration for one attempt.

    inputs maps each alias to where the runtime finds it (see runtime.bootstrap); location says
    where the run and its source bundle are, such as source_ref on Kaggle, supervised=True when a
    supervisor measures the run, so the runtime need not, and requirements_installed=True when it
    also installed the requirements. A single-file source is embedded.
    """
    snapshot = job.snapshot
    source = snapshot["source"]
    config = dict(
        job_id=job.id,
        source_digest=source["digest"],
        inline=None,
        inputs=inputs,
        module=snapshot["module"],
        entrypoint=snapshot["entrypoint"],
        args=job.spec.command_args(),
        params=job.spec.params,
        env=job.spec.env,
        requirements=job.spec.requirements,
        **location,
    )
    if snapshot["single_file"]:
        # Directory bundles carry their own manifest; only embedded files need their checksums here.
        # Notebook cells are also in the launcher. Compress the preserved original so that embedding
        # it does not double the kernel source past Kaggle's 1 MB limit. The runtime still verifies
        # its bytes.
        notebook = snapshot["kind"] == "notebook"
        config["source_files"], encoded = _embedded(state_dir, source["digest"], compress=notebook)
        config["inline_gzip" if notebook else "inline"] = encoded
    elif (inlined := inline_project(snapshot, state_dir)) is not None:
        config["source_files"], config["inline_gzip"] = inlined
    return config


def write_launcher(job: JobRecord, config: dict, folder: Path, state_dir: Path) -> str:
    """Write the runtime and its configuration into folder; return the file to run.

    A notebook gets the runtime as its first cell; anything else becomes workload.py.
    """
    bootstrap = Path(runtime.__file__).read_text() + "\n_KGR_CONFIG = " + repr(config) + "\n"
    if job.snapshot["kind"] == "notebook":
        entrypoint = job.snapshot["entrypoint"]
        saved = bundle_files(state_dir, job.snapshot["source"]["digest"], [entrypoint])[entrypoint]
        notebook = nbformat.reads(saved.decode(), as_version=4)
        notebook.cells.insert(0, nbformat.v4.new_code_cell(bootstrap + "bootstrap(_KGR_CONFIG)\n"))
        nbformat.write(notebook, folder / "workload.ipynb")
        return "workload.ipynb"
    (folder / "workload.py").write_text(bootstrap + "run_script(_KGR_CONFIG)\n")
    return "workload.py"

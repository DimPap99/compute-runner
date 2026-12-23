"""The SSH provider against real OpenSSH servers in throwaway containers (D-14; see real_ssh.py).

They skip, saying why, where no container engine is usable; `-m "not real_ssh"` leaves them out.
The systemd scope path (D-3, D-9) is not covered here: the containers run no user systemd manager,
so runs there are measured from /proc. Scopes stay covered only by the local tests in test_ssh.py.
"""

import json
import os
import time
from pathlib import Path

import pytest
import real_ssh
from fake_ssh import running, settle

from compute_runner import JobSpec
from compute_runner.bundle import bundle_payload, snapshot_bundle
from compute_runner.providers import RemoteError, ssh, ssh_connection
from compute_runner.providers.ssh import CHUNK

pytestmark = pytest.mark.real_ssh
machines = real_ssh.machines  # The session's fixture, found by pytest under this name.

JOB_SECONDS = 180  # Until a job's outputs are back: an upload, a run, a download; environments build.
PAYLOAD_BYTES = 8 * CHUNK  # Incompressible: several upload chunks, so a cut leaves part of them.
CUT_AFTER_READS = 2  # Chunks read before the connection is cut: the first has been sent by then.
WORKLOAD_SECONDS = 120  # How long the workload whose supervisor is killed would run: longer than the test.


def project(tmp_path, code, **files) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "main.py").write_text(code)
    for name, text in files.items():
        (folder / name).write_text(text)
    return folder


WRITES_OK = (
    "import os\nfrom pathlib import Path\nPath(os.environ['KGR_OUTPUT_DIR'], 'ok.txt').write_text('ok')\n"
)


def test_real_ssh_server(machines, tmp_path, monkeypatch):
    client = machines.client(tmp_path, monkeypatch)
    spec = JobSpec(source=project(tmp_path, WRITES_OK), entrypoint="main.py", internet=True)
    [job] = settle(client, client.submit(spec).id, seconds=JOB_SECONDS)
    assert job.state == "succeeded" and (job.result_dir / "outputs/ok.txt").read_text() == "ok", job.error
    # No user systemd manager in the container, so no scope: the run is measured from /proc.
    assert json.loads((job.result_dir / "usage.json").read_text())["method"] == "proc"


def test_d11_a_job_reaches_its_machine_through_a_jump_host(machines, tmp_path, monkeypatch):
    client = machines.client(tmp_path, monkeypatch, jump=True)  # Trusts both hosts' keys.
    names = set(ssh_connection.paramiko.HostKeys(str(ssh_connection.known_hosts_path())).keys())
    assert names == {f"[127.0.0.1]:{machines.ports['jump']}", "machine"}
    spec = JobSpec(source=project(tmp_path, WRITES_OK), entrypoint="main.py", internet=True)
    [job] = settle(client, client.submit(spec).id, seconds=JOB_SECONDS)
    # `machine` resolves only inside the containers' network: the job reached it through the jump host.
    assert job.state == "succeeded" and (job.result_dir / "outputs/ok.txt").read_text() == "ok", job.error


class Reads:
    """A local file's reads, counted from its last seek; after cut_after reads the SSH connection is
    closed, as a dropped link would close it."""

    def __init__(self, stream, cut):
        self.stream, self.cut, self.reads, self.read_bytes, self.seeks = stream, cut, 0, 0, []

    def read(self, size=-1):
        if self.cut is not None and self.reads == CUT_AFTER_READS:
            self.cut()
        self.reads += 1
        data = self.stream.read(size)
        self.read_bytes += len(data)
        return data

    def seek(self, offset, *whence):
        self.seeks.append(offset)
        self.read_bytes = 0
        return self.stream.seek(offset, *whence)

    def __getattr__(self, name):  # tell, close, and the rest.
        return getattr(self.stream, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stream.close()


def test_d11_an_upload_cut_off_over_real_sftp_resumes(machines, tmp_path, monkeypatch):
    client = machines.client(tmp_path, monkeypatch)
    provider = client.provider("ssh:real")
    (tmp_path / "data").mkdir()
    (tmp_path / "data/weights.bin").write_bytes(os.urandom(PAYLOAD_BYTES))
    bundle = snapshot_bundle(
        tmp_path / "data", ["weights.bin"], client.config.state_dir / "bundles", screen=False
    )
    local = bundle_payload(client.config.state_dir, bundle["digest"])
    opened, dropping = [], [True]

    class Watched(type(local)):
        def open(self, mode="r", *arguments, **options):
            reads = Reads(super().open(mode, *arguments, **options), cut)
            opened.append(reads)
            return reads

    def cut():
        if dropping[0]:
            provider.connection.client().get_transport().close()

    monkeypatch.setattr(ssh, "bundle_payload", lambda state_dir, digest: Watched(local))
    with pytest.raises(RemoteError):
        provider.ensure_bundle({"digest": bundle["digest"]})
    archive = f"{provider.helper.workdir}/bundles/{bundle['digest']}/payload.zip"
    left = provider.helper.call("part", path=archive + ".part")["bytes"]
    assert 0 < left < local.stat().st_size

    dropping[0], opened[:] = False, []
    assert provider.ensure_bundle({"digest": bundle["digest"]}) == bundle["digest"]
    # The archive's first bytes were hashed to check the part, then only the rest was read and sent.
    [upload] = [reads for reads in opened if reads.seeks]
    assert upload.seeks == [left] and upload.read_bytes == local.stat().st_size - left
    assert provider.helper.call("bundle_ready", target=archive.removesuffix("payload.zip") + "files")["ready"]


def test_d11_runs_with_the_same_requirements_share_one_environment_on_a_real_machine(
    machines, tmp_path, monkeypatch
):
    client = machines.client(tmp_path, monkeypatch)
    code = (
        "import os, sys\nfrom pathlib import Path\n"
        "Path(os.environ['KGR_OUTPUT_DIR'], 'prefix.txt').write_text(sys.prefix)\n"
    )
    # Only a comment: pip installs nothing and needs no network.
    source = project(tmp_path, code, **{"requirements.txt": "# nothing to install\n"})
    specs = [
        JobSpec(
            source=source, entrypoint="main.py", internet=True, requirements="requirements.txt", name=name
        )
        for name in ("first", "second")
    ]
    jobs = settle(client, *(client.submit(spec).id for spec in specs), seconds=JOB_SECONDS)
    assert [job.state for job in jobs] == ["succeeded", "succeeded"], [job.error for job in jobs]
    prefixes = {(job.result_dir / "outputs/prefix.txt").read_text() for job in jobs}
    [environment] = [item for item in client.provider("ssh:real").artifacts() if item.kind == "environment"]
    assert prefixes == {f"{client.provider('ssh:real').helper.workdir}/envs/{environment.name}"}


def test_d10_a_run_whose_supervisor_is_killed_is_reported_lost(machines, tmp_path, monkeypatch):
    client = machines.client(tmp_path, monkeypatch)
    code = (
        "import os, time\nfrom pathlib import Path\n"
        f"Path(os.environ['KGR_OUTPUT_DIR'], 'started').write_text('')\ntime.sleep({WORKLOAD_SECONDS})\n"
    )
    job = client.submit(JobSpec(source=project(tmp_path, code), entrypoint="main.py", internet=True))
    running(client, job.id, seconds=JOB_SECONDS)
    run = f"{client.provider('ssh:real').helper.workdir}/runs/{client.get(job.id).remote_ref}"
    deadline = time.monotonic() + JOB_SECONDS
    while (
        not inside(machines, f"test -e {run}/working/outputs/started && echo yes")
        and time.monotonic() < deadline
    ):
        time.sleep(1)
    supervisor = json.loads(inside(machines, f"cat {run}/state.json"))["pid"]
    inside(machines, f"kill -9 {supervisor}")  # The shell's kill: the image may have no kill program.
    found = client.provider("ssh:real").status(Path(run).name)
    assert (found["state"], found["cause"], found["workload_started"]) == ("failed", "lost", True)
    [job] = settle(client, job.id, seconds=JOB_SECONDS)
    assert job.state == "failed" and job.attempts[-1].cause == "lost"


def inside(machines, line) -> str:
    """What a shell line prints in the machine's container; it never fails, so a test can poll."""
    return machines.exec("machine", "sh", "-c", f"{line} || true").strip()

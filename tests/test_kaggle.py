import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest
import requests

from compute_runner import Account
from compute_runner import store as store_module
from compute_runner.providers import RemoteError, remote_error, safe_message
from compute_runner.providers.downloads import download_outputs
from compute_runner.providers.kaggle import KaggleProvider, render_log
from compute_runner.results import OutputSink
from compute_runner.security import redact_secrets
from compute_runner.store import atomic_write


class Response:
    def __init__(self, data=b"hello", fail=False, status_code=200, location=None):
        self.data, self.fail = data, fail
        self.status_code = status_code
        self.headers = {"Content-Length": str(len(data))}
        if location:
            self.headers["Location"] = location

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def close(self):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, **kwargs):
        yield self.data[:2]
        if self.fail:
            raise requests.ConnectionError("interrupted")
        yield self.data[2:]


def page(*names, log="log content"):
    return Obj(files=[Obj(file_name=n, url="https://example.test/" + n) for n in names], log=log)


def test_download_pages_filters_and_verified_reuse(tmp_path):
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        return Response()

    pages = [page("one.txt", "skip.png"), page("nested/two.txt")]
    sink = OutputSink(tmp_path, patterns=["*.txt"])
    receipts = download_outputs(pages, sink, get=get)
    assert set(receipts) == {"one.txt", "nested/two.txt"}
    assert (tmp_path / "working/one.txt").is_file() and set(receipts["one.txt"]) == {"bytes", "sha256"}
    assert (tmp_path / "run.log").read_text() == "log content"
    assert len(calls) == 2
    download_outputs(pages, sink, get=get)
    assert len(calls) == 2


def test_interrupted_download_never_replaces_existing_output(tmp_path):
    root = tmp_path / "working"
    root.mkdir()
    (root / "one.txt").write_text("old version")
    with pytest.raises(requests.ConnectionError):
        download_outputs([page("one.txt")], OutputSink(tmp_path), get=lambda *a, **k: Response(fail=True))
    assert (root / "one.txt").read_text() == "old version"
    assert not list(root.glob(".*.tmp"))


@pytest.mark.parametrize("name", ["../escape", "/tmp/escape", "path/../../escape", "bad\\escape"])
def test_download_rejects_unsafe_paths(tmp_path, name):
    with pytest.raises(ValueError):
        download_outputs([page(name)], OutputSink(tmp_path), get=lambda *a, **k: Response())


def test_download_rejects_symlink_escape(tmp_path):
    root = tmp_path / "result/working"
    root.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        download_outputs([page("link/file")], OutputSink(tmp_path / "result"), get=lambda *a, **k: Response())


@pytest.mark.parametrize(
    "url",
    [
        "http://storage.googleapis.com/file",
        "https://127.0.0.1/file",
        "https://169.254.169.254/latest/meta-data",
        "https://user:" + "pass" + "word@example.test/file",
        "https://example.test:8443/file",
    ],
)
def test_download_rejects_unsafe_urls_before_connecting(tmp_path, url):
    calls = []
    pages = [Obj(files=[Obj(file_name="one.txt", url=url)], log=None)]
    with pytest.raises(ValueError):
        download_outputs(
            pages, OutputSink(tmp_path), get=lambda *a, **k: calls.append(a) or Response(), strict=True
        )
    assert calls == []


def test_default_download_leaves_url_handling_to_requests(tmp_path):
    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    pages = [Obj(files=[Obj(file_name="one.txt", url="http://mirror.internal:8080/one")], log=None)]
    assert set(download_outputs(pages, OutputSink(tmp_path), get=get)) == {"one.txt"}
    assert "allow_redirects" not in calls[0][1]


def test_download_validates_redirect_destination(tmp_path):
    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return Response(status_code=302, location="https://127.0.0.1/private")

    with pytest.raises(ValueError, match="non-public"):
        download_outputs([page("one.txt")], OutputSink(tmp_path), get=get, strict=True)
    assert len(calls) == 1
    assert calls[0][1]["allow_redirects"] is False


def test_safe_message_preserves_nested_api_validation_error():
    response = requests.Response()
    response.status_code = 400
    response._content = (
        b'{"error": {"code": 400, "message": "The kernel source must be less than 1 megabytes in size."}}'
    )
    message = safe_message(requests.HTTPError("Bad Request", response=response))
    assert "kernel source must be less than 1 megabytes" in message


def test_safe_message_redacts_credentials():
    key = "a" * 32
    message = safe_message(
        "failed https://name:" + f"pass{'word'}@example.test/file?signature=value KAGGLE_KEY={key}"
    )
    assert "password" not in message and key not in message and "signature" not in message


def test_log_redaction_keeps_ordinary_text_unless_strict():
    key_block = "-----BEGIN PRIVATE KEY-----\nMIIsecretbody\n-----END PRIVATE KEY-----"
    text = f"Running basic sanity checks; num_tokens=524288; KGAT_{'a' * 24}\n{key_block}"
    relaxed = redact_secrets(text)
    assert "basic sanity checks" in relaxed and "num_tokens=524288" in relaxed
    assert "KGAT_" not in relaxed and "MIIsecretbody" not in relaxed
    assert "num_tokens=[redacted]" in redact_secrets(text, strict=True)


def test_downloaded_log_redacts_credentials(tmp_path):
    token = "KGAT_" + "a" * 24
    download_outputs([page(log=f"failed with {token}")], OutputSink(tmp_path), get=lambda *a, **k: Response())
    saved = (tmp_path / "run.log").read_text()
    assert token not in saved and "[redacted]" in saved


def test_low_disk_warning_is_emitted_once_per_filesystem(tmp_path, monkeypatch, caplog):
    gib = 1024**3
    free = 64 * 1024**2
    monkeypatch.setattr(
        store_module.shutil,
        "disk_usage",
        lambda path: Obj(total=gib, used=gib - free, free=free),
    )
    store_module._LOW_DISK_DEVICES.clear()
    caplog.set_level("WARNING", logger="compute_runner.store")
    try:
        atomic_write(tmp_path / "one", b"one", check_space=True, expected_bytes=3)
        atomic_write(tmp_path / "two", b"two", check_space=True, expected_bytes=3)
        warnings = [record for record in caplog.records if "Low disk space" in record.message]
        assert len(warnings) == 1 and "6.2% free" in warnings[0].message
    finally:
        store_module._LOW_DISK_DEVICES.clear()


def test_known_download_that_cannot_fit_is_rejected_before_writing(tmp_path, monkeypatch):
    headroom = store_module.DISK_WRITE_HEADROOM
    monkeypatch.setattr(
        store_module.shutil,
        "disk_usage",
        lambda path: Obj(total=1024**3, used=1024**3 - headroom, free=headroom),
    )
    pages = [page("one.txt", log=None)]
    with pytest.raises(OSError, match="Insufficient disk space"):
        download_outputs(pages, OutputSink(tmp_path), get=lambda *a, **k: Response())
    assert not (tmp_path / "working/one.txt").exists()


def test_unknown_download_size_is_checked_while_streaming(tmp_path, monkeypatch):
    free = store_module.DISK_WRITE_HEADROOM + 2
    monkeypatch.setattr(
        store_module.shutil,
        "disk_usage",
        lambda path: Obj(total=1024**3, used=1024**3 - free, free=free),
    )

    def get(*args, **kwargs):
        response = Response()
        response.headers = {}
        return response

    with pytest.raises(OSError, match="Insufficient disk space"):
        download_outputs([page("one.txt", log=None)], OutputSink(tmp_path), get=get)
    assert not (tmp_path / "working/one.txt").exists()


def test_push_error_body_is_not_success(tmp_path):
    backend = KaggleProvider(Account(user="tester"), tmp_path)
    backend._api = Obj(
        kernels_push=lambda *a, **k: Obj(error="Maximum batch CPU session count of 5 reached", kernel_id=0)
    )
    with pytest.raises(RemoteError) as error:
        backend.push(tmp_path, timeout_seconds=60)
    assert error.value.definitive and error.value.kind == "capacity"


def test_server_failure_is_uncertain_for_mutations():
    response = requests.Response()
    response.status_code = 503
    response._content = b"{}"
    error = remote_error(requests.HTTPError("unavailable", response=response), mutation=True)
    assert error.kind == "uncertain" and not error.definitive


def test_quota_accounts_for_reservations(tmp_path):
    from datetime import datetime, timedelta, timezone

    backend = KaggleProvider(Account(user="tester"), tmp_path)
    backend._api = Obj(
        quota_view=lambda: Obj(
            quota_refresh_time=datetime(2026, 1, 1),  # The SDK returns naive UTC.
            tpu_quota=None,
            gpu_quota=Obj(
                time_used=timedelta(hours=2),
                time_reserved=timedelta(hours=3),
                total_time_allowed=timedelta(hours=10),
            ),
        )
    )
    quota = backend.quota()
    assert quota["gpu"]["available_seconds"] == 5 * 3600
    assert quota["refresh_at"] == datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()


def test_push_normalizes_versioned_reference(tmp_path):
    backend = KaggleProvider(Account(user="tester"), tmp_path)
    backend._api = Obj(
        kernels_push=lambda *a, **k: Obj(
            error=None,
            kernel_id=1,
            ref="tester/job/3",
            version_number=3,
            url="https://www.kaggle.com/code/tester/job",
        ),
        parse_kernel_string=lambda ref: ("tester", "job", "3"),
    )
    assert backend.push(tmp_path, timeout_seconds=60) == {"ref": "tester/job", "version": 3}


def test_dataset_missing_403_reconciles_owned_inventory(tmp_path):
    digest = "a" * 64
    archive = tmp_path / "bundles" / digest / "payload.zip"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"example")
    response = requests.Response()
    response.status_code = 403
    response._content = b"{}"

    def missing(*args, **kwargs):
        raise requests.HTTPError("Permission denied", response=response)

    creates = []
    backend = KaggleProvider(Account(user="tester"), tmp_path)
    backend._api = Obj(
        dataset_status=missing,
        dataset_list=lambda **kwargs: [],
        dataset_create_new=lambda *args, **kwargs: creates.append(kwargs) or Obj(error=None),
    )
    assert backend.ensure_bundle({"digest": digest}) is None
    assert len(creates) == 1 and creates[0]["public"] is False


@pytest.mark.parametrize("first_code", [403, 404])
@pytest.mark.parametrize("final_status", ["ready", "processing"])
def test_dataset_create_conflict_reconciles_exact_ref(tmp_path, first_code, final_status):
    digest = "d" * 64
    archive = tmp_path / "bundles" / digest / "payload.zip"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"example")
    response = requests.Response()
    response.status_code = first_code
    calls = []

    def status(ref):
        calls.append(ref)
        if len(calls) == 1:
            raise requests.HTTPError("Not yet visible", response=response)
        return final_status

    backend = KaggleProvider(Account(user="tester"), tmp_path)
    backend._api = Obj(
        dataset_status=status,
        dataset_list=lambda **kwargs: [],
        dataset_create_new=lambda *args, **kwargs: Obj(
            error='The requested title "kgr b digest" is already in use by a dataset. '
            "Please choose another title."
        ),
    )
    ref = f"tester/kgr-b-{digest[:40]}"
    assert backend.ensure_bundle({"digest": digest}) == (ref + "/1" if final_status == "ready" else None)
    assert calls == [ref, ref]


def test_dataset_create_conflict_with_invisible_ref_remains_retryable(tmp_path):
    digest = "e" * 64
    archive = tmp_path / "bundles" / digest / "payload.zip"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"example")
    response = requests.Response()
    response.status_code = 404

    def status(ref):
        raise requests.HTTPError("Not yet visible", response=response)

    backend = KaggleProvider(Account(user="tester"), tmp_path)
    backend._api = Obj(
        dataset_status=status,
        dataset_create_new=lambda *args, **kwargs: Obj(error="Title already in use by a dataset"),
    )
    with pytest.raises(RemoteError) as error:
        backend.ensure_bundle({"digest": digest})
    assert error.value.kind == "transient"


@pytest.mark.parametrize("code", [403, 404])
def test_accepted_dataset_waits_for_visibility_without_reuploading(tmp_path, code):
    digest = "f" * 64
    archive = tmp_path / "bundles" / digest / "payload.zip"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"example")
    response = requests.Response()
    response.status_code = code
    ready, creates = [False], []

    def status(ref):
        if ready[0]:
            return "ready"
        raise requests.HTTPError("Not yet visible", response=response)

    def backend(owner):
        provider = KaggleProvider(Account(user=owner), tmp_path)
        provider._api = Obj(
            dataset_status=status,
            dataset_list=lambda **kwargs: [],
            dataset_create_new=lambda *args, **kwargs: (
                creates.append(owner)
                or Obj(status="Ok", error=None, url=f"https://www.kaggle.com/datasets/{owner}/data")
            ),
        )
        return provider

    first, second = backend("tester"), backend("second")
    assert first.ensure_bundle({"digest": digest}) is None
    assert first.ensure_bundle({"digest": digest}) is None
    assert creates == ["tester"]
    assert second.ensure_bundle({"digest": digest}) is None
    assert first.ensure_bundle({"digest": digest}) is None
    assert creates == ["tester", "second"]
    ready[0] = True
    assert first.ensure_bundle({"digest": digest}) == f"tester/kgr-b-{digest[:40]}/1"


def test_bundle_uploads_hold_only_the_bundle_and_a_deleted_one_is_created_again(tmp_path):
    digest = "c" * 64
    ref = f"tester/kgr-b-{digest[:40]}"
    archive = tmp_path / "bundles" / digest / "payload.zip"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"example")
    response = requests.Response()
    response.status_code = 404
    uploaded, deleted = [], []

    def missing(ref):
        raise requests.HTTPError("Not yet visible", response=response)

    def create(folder, **kwargs):
        uploaded.append(sorted(os.listdir(folder)))
        return Obj(status="Ok", error=None, url="https://www.kaggle.com/datasets/x")

    def delete_dataset(request):
        deleted.append(f"{request.owner_slug}/{request.dataset_slug}")
        return Obj(error="")

    class Client:
        datasets = Obj(dataset_api_client=Obj(delete_dataset=delete_dataset))

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def backend(owner):
        provider = KaggleProvider(Account(user=owner), tmp_path)
        provider._api = Obj(dataset_status=missing, dataset_create_new=create, build_kaggle_client=Client)
        return provider

    first, second = backend("tester"), backend("second")
    assert first.ensure_bundle({"digest": digest}) is None
    assert second.ensure_bundle({"digest": digest}) is None
    # The second upload does not carry the first account's creation receipts.
    assert uploaded == [["dataset-metadata.json", "payload.zip"]] * 2
    # Accepted and still invisible: no second upload.
    assert first.ensure_bundle({"digest": digest}) is None and len(uploaded) == 2
    # Once deleted, the receipt no longer holds the bundle back: it is uploaded again.
    first.bundles.delete(ref)
    assert deleted == [ref]
    assert first.ensure_bundle({"digest": digest}) is None and len(uploaded) == 3
    # The other account's receipt is untouched.
    assert second.ensure_bundle({"digest": digest}) is None and len(uploaded) == 3


def test_existing_dataset_403_waits_without_creating_another(tmp_path):
    # Seen live: a dataset created moments ago answers 403 while Kaggle processes it.
    digest = "b" * 64
    response = requests.Response()
    response.status_code = 403
    response._content = b"{}"

    def forbidden(*args, **kwargs):
        raise requests.HTTPError("Permission denied", response=response)

    backend = KaggleProvider(Account(user="tester"), tmp_path)
    # No dataset_create_new: creating would fail the test.
    backend._api = Obj(
        dataset_status=forbidden, dataset_list=lambda **k: [Obj(ref=f"tester/kgr-b-{digest[:40]}")]
    )
    assert backend.ensure_bundle({"digest": digest}) is None


def test_dataset_inventory_failure_after_403_stays_retryable(tmp_path):
    response = requests.Response()
    response.status_code = 403
    response._content = b"{}"

    def forbidden(*args, **kwargs):
        raise requests.HTTPError("Permission denied", response=response)

    def offline(**kwargs):
        raise requests.ConnectionError("network down")

    backend = KaggleProvider(Account(user="tester"), tmp_path)
    backend._api = Obj(dataset_status=forbidden, dataset_list=offline)
    with pytest.raises(RemoteError) as error:
        backend.ensure_bundle({"digest": "c" * 64})
    assert error.value.kind == "transient"


def saved_bundle(state_dir, digest):
    archive = state_dir / "bundles" / digest / "payload.zip"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"example")
    return archive


def not_found(*args, **kwargs):
    response = requests.Response()
    response.status_code = 404
    raise requests.HTTPError("Not found", response=response)


def test_d13_the_dataset_link_is_removed_once_kaggle_accepts_it(tmp_path):
    digest = "a" * 64
    archive = saved_bundle(tmp_path, digest)
    staged = tmp_path / "uploads" / digest / "dataset"
    answers = [
        requests.ConnectionError("upload interrupted"),
        Obj(status="Error", error="Dataset storage limit exceeded", url=None),
        Obj(status="Ok", error=None, url="https://www.kaggle.com/datasets/tester/data"),
    ]
    uploads = []

    def create(folder, **kwargs):
        uploads.append((folder, os.stat(Path(folder) / "payload.zip").st_ino))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    backend = KaggleProvider(Account(user="tester"), tmp_path)
    backend._api = Obj(dataset_status=not_found, dataset_create_new=create)
    # Neither an interrupted nor a refused creation removes the link: a retry uploads it from the same path.
    for kind in ("transient", "storage"):
        with pytest.raises(RemoteError) as error:
            backend.ensure_bundle({"digest": digest})
        assert error.value.kind == kind and archive.stat().st_nlink == 2
    assert backend.ensure_bundle({"digest": digest}) is None
    assert uploads == [(str(staged), archive.stat().st_ino)] * 3
    # Accepted: the receipts stay, the link goes, and the archive has one name again.
    assert sorted(path.name for path in staged.parent.iterdir()) == [
        "accepted-create-tester.json",
        "create-receipt.json",
    ]
    assert archive.stat().st_nlink == 1
    # Still processing on Kaggle: it waits without uploading again.
    assert backend.ensure_bundle({"digest": digest}) is None and len(uploads) == 3


def test_d13_kaggle_bundle_readiness_is_checked_once_per_account(tmp_path):
    asked, processing = [], {"tester/kgr-b-" + "b" * 40}

    def status(ref):
        asked.append(ref)
        return "processing" if ref in processing else "ready"

    deleting = Obj(datasets=Obj(dataset_api_client=Obj(delete_dataset=lambda request: Obj(error=""))))

    def backend(owner):
        provider = KaggleProvider(Account(user=owner), tmp_path)
        provider._api = Obj(
            dataset_status=status, build_kaggle_client=lambda: contextlib.nullcontext(deleting)
        )
        return provider

    first, second = backend("tester"), backend("second")
    for _ in range(3):
        for provider in (first, second):
            for digest in ("a" * 64, "b" * 64):
                provider.ensure_bundle({"digest": digest})
    # Once per account for a ready dataset; one still processing is asked about each time.
    ready = ["tester/kgr-b-" + "a" * 40, "second/kgr-b-" + "a" * 40, "second/kgr-b-" + "b" * 40]
    assert sorted(asked) == sorted(ready + ["tester/kgr-b-" + "b" * 40] * 3)
    processing.clear()
    assert first.ensure_bundle({"digest": "b" * 64}) == "tester/kgr-b-" + "b" * 40 + "/1"
    # Deleting a dataset forgets that it was ready, on that account only.
    first.bundles.delete("tester/kgr-b-" + "a" * 40)
    asked.clear()
    for provider in (first, second):
        for digest in ("a" * 64, "b" * 64):
            provider.ensure_bundle({"digest": digest})
    assert asked == ["tester/kgr-b-" + "a" * 40]
    # A cleanup in another process deletes the dataset's acceptance receipt with it; the worker notices.
    worker, cli = backend("tester"), backend("tester")
    receipt = worker.bundles._accepted_path("b" * 64)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({"ref": "tester/kgr-b-" + "b" * 40}))
    worker.ensure_bundle({"digest": "b" * 64})
    cli.bundles.delete("tester/kgr-b-" + "b" * 40)
    asked.clear()
    worker.ensure_bundle({"digest": "b" * 64})
    assert asked == ["tester/kgr-b-" + "b" * 40]


def test_d13_a_kaggle_attempt_folder_holds_only_what_the_push_reads(setup):
    client, backend, spec = setup
    job = client.submit(spec)
    backend.stage(job, 1)
    folder = backend.attempt_folder(job, 1)
    backend._api = Obj(
        kernels_push=lambda *a, **k: Obj(
            error=None, kernel_id=9, ref="job", version_number=1, url="https://www.kaggle.com/code/tester/job"
        ),
        parse_kernel_string=lambda ref: (*ref.split("/"), None),
    )
    # The adapter's own push, which the simulated account replaces.
    assert KaggleProvider.push(backend, folder, timeout_seconds=60)["ref"] == "tester/job"
    assert sorted(path.name for path in folder.iterdir()) == ["kernel-metadata.json", "workload.py"]


def test_persisted_log_events_are_readable():
    assert render_log('[{"stream_name":"stdout","data":"hello\\n"}]') == "hello\n"
    assert render_log("plain text") == "plain text"


@pytest.mark.parametrize(
    "ref", ["/code/tester/job", "https://www.kaggle.com/code/tester/job", "tester/job", "job"]
)
def test_live_save_response_reference_forms(tmp_path, ref):
    backend = KaggleProvider(Account(user="tester"), tmp_path)
    backend._api = Obj(
        kernels_push=lambda *a, **k: Obj(
            error=None, kernel_id=135, ref=ref, version_number=1, url="https://www.kaggle.com/code/tester/job"
        ),
        parse_kernel_string=lambda ref: (*ref.split("/"), None),
    )
    assert backend.push(tmp_path, timeout_seconds=180) == {"ref": "tester/job", "version": 1}


def test_http_quota_error_remains_retryable_not_auth_failure():
    response = requests.Response()
    response.status_code = 403
    response._content = b'{"message":"GPU quota exhausted"}'
    error = remote_error(requests.HTTPError("Forbidden", response=response), mutation=True)
    assert error.kind == "quota" and error.definitive
    assert "quota exhausted" in str(error)


@pytest.mark.parametrize(
    "code,message,kind,definitive",
    [
        (401, "Unauthenticated", "auth", True),
        (403, "Permission denied", "auth", True),
        (404, "Not found", "missing", True),
        (429, "Too many requests", "rate_limit", True),
        (429, "Maximum session limit reached", "capacity", True),
        (400, "Invalid slug", "invalid", True),
        (400, "Dataset storage limit exceeded", "storage", True),
        (408, "Timeout", "transient", False),
        (500, "Server error", "transient", False),
    ],
)
def test_remote_error_mapping(code, message, kind, definitive):
    response = requests.Response()
    response.status_code = code
    response._content = ('{"message": "%s"}' % message).encode()
    error = remote_error(requests.HTTPError(message, response=response))
    assert (error.kind, error.definitive) == (kind, definitive)


@pytest.mark.parametrize(
    "update, message",
    [
        ({"accelerator": "TpuV38"}, "NVIDIA"),
        ({"timeout_seconds": 43201}, "43200 seconds"),
        ({"datasets": ["not a reference"]}, "Invalid Kaggle dataset reference"),
    ],
)
def test_kaggle_rejects_specs_it_cannot_run_before_queueing(setup, update, message):
    client, _, spec = setup
    with pytest.raises(ValueError, match=message):
        client.submit(spec.model_copy(update=update))
    assert client.list() == []


def test_dataset_copies_keep_the_clients_url_banner_out_of_stdout(tmp_path, capsys):
    def download(ref, path, quiet, unzip):
        print(f"Dataset URL: https://www.kaggle.com/datasets/{ref}")
        (Path(path) / "rows.csv").write_text("x\n")

    backend = KaggleProvider(Account(user="tester"), tmp_path)
    backend._api = Obj(dataset_download_files=download)
    backend.fetch_dataset("owner/data/1", tmp_path)
    assert (tmp_path / "rows.csv").is_file() and capsys.readouterr().out == ""


def test_importing_and_authenticating_kaggle_prints_nothing_to_stdout(tmp_path):
    # Without default credentials Kaggle's package prints setup help on import, which used to
    # precede the JSON of every command; accounts configured by credentials file hit this.
    code = (
        "from compute_runner import Account\n"
        "from compute_runner.providers.kaggle import KaggleProvider\n"
        f"KaggleProvider(Account(user='x', credentials={str(tmp_path / 'token')!r}), None).api\n"
    )
    (tmp_path / "token").write_text('{"username": "x", "key": "local-only"}')
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE")} | {"HOME": str(tmp_path)}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def test_validation_errors_name_every_problem_plainly(tmp_path):
    from compute_runner import JobSpec

    with pytest.raises(Exception) as typo:
        JobSpec.model_validate({"sorce": "x.py"})
    message = safe_message(typo.value)
    assert (
        "Invalid source: Field required" in message
        and "Invalid sorce: Extra inputs are not permitted" in message
    )
    with pytest.raises(Exception) as secret:
        JobSpec(source=tmp_path, params={"api_key": "abc"})
    assert safe_message(secret.value) == "parameter api_key looks secret; only nonsecret values are accepted"

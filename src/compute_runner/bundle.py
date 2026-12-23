"""Deterministic, credential-excluding snapshots; no remote calls."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

import nbformat
import pathspec

from .files import atomic_write, json_bytes, sync_folder
from .models import JobSpec
from .runtime import MANIFEST, MIB, file_digest, json_digest, manifest_records, safe_relative, verify_files
from .security import SCREEN_VERSION, detected_secret, secret_filename

# The archive of every bundle; see BundleWriter.
PAYLOAD = "payload.zip"
# Beside it: the version of the secret screen that checked the files, and the manifest a bundle
# keeps once its archive is released (see release_bundle).
SCREENED = "screened"
RELEASED = "manifest.json"

PROTECTED = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".kaggle",
    ".ssh",
    ".aws",
    ".azure",
    ".docker",
    ".gnupg",
    ".kube",
    ".password-store",
    "node_modules",
}


def _protected(path: Path) -> bool:
    """Version control, environments, caches and credentials never enter a bundle."""
    return any(part.casefold() in PROTECTED for part in path.parts) or secret_filename(path.name)


class SourceScan:
    """The files of a source or input to snapshot: what lies below it, less ignored and protected files.

    exclude and the ignore files hold gitignore patterns. skip lists folders left out wherever
    they appear inside the source, such as its results folder. Links are refused, not followed.
    """

    def __init__(self, source: Path, exclude, *, ignore_files=(".gitignore", ".kgrignore"), skip=()):
        self.skipped = {Path(os.path.realpath(folder)) for folder in skip}
        source = source.expanduser().absolute()
        if source.is_symlink():
            raise ValueError(f"Symlink source is not supported: {source}")
        self.source = source.resolve(strict=True)
        self.root = self.source if self.source.is_dir() else self.source.parent
        patterns = [*exclude, *self._ignore_patterns(ignore_files)]
        self.ignored = pathspec.PathSpec.from_lines("gitwildmatch", patterns)

    def _ignore_patterns(self, names) -> list[str]:
        patterns = []
        for name in names:
            file = self.root / name
            if file.is_file() and not file.is_symlink():
                patterns.extend(file.read_text().splitlines())
        return patterns

    def files(self) -> list[Path]:
        """The selected files, relative to root, in sorted order."""
        candidates = self._walk() if self.source.is_dir() else [Path(self.source.name)]
        selected = [relative for relative in sorted(candidates) if self._selected(relative)]
        if not selected:
            raise ValueError(f"No uploadable files in {self.source}")
        return selected

    def _walk(self) -> list[Path]:
        candidates = []
        for current, dirs, files in os.walk(self.root, followlinks=False):
            relative = Path(current).relative_to(self.root)
            dirs[:] = [name for name in sorted(dirs) if self._entered(relative / name)]
            candidates.extend(relative / name for name in sorted(files))
        return candidates

    def _entered(self, relative: Path) -> bool:
        if _protected(relative) or self.ignored.match_file(relative.as_posix() + "/"):
            return False
        if self.root / relative in self.skipped:
            return False
        if (self.root / relative).is_symlink():
            raise ValueError(f"Symlinks are not supported: {relative}")
        return True

    def _selected(self, relative: Path) -> bool:
        if _protected(relative) or self.ignored.match_file(relative.as_posix()):
            return False
        full = self.root / relative
        if full.is_symlink():
            raise ValueError(f"Symlinks are not supported: {relative}")
        if not full.is_file():
            raise ValueError(f"Only regular files are supported: {relative}")
        if relative.as_posix() == MANIFEST:
            raise ValueError(f"{MANIFEST} is reserved; rename it or exclude it")
        return True


def scan(
    source: Path, exclude, *, ignore_files=(".gitignore", ".kgrignore"), skip=()
) -> tuple[Path, list[Path]]:
    """(root, files relative to it) of a source or input to snapshot; see SourceScan."""
    found = SourceScan(source, exclude, ignore_files=ignore_files, skip=skip)
    return found.root, found.files()


def clean_notebook(path: Path, *, python=False) -> bytes:
    # nbformat raises jsonschema's ValidationError, not a ValueError, while reading and validating.
    try:
        notebook = nbformat.read(path, as_version=4)
        language = notebook.metadata.get("kernelspec", {}).get("language", "python")
        if python and language.lower() != "python":
            raise ValueError("Only Python notebooks are supported")
        for cell in notebook.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
        notebook.metadata.pop("widgets", None)
        nbformat.validate(notebook)
    except nbformat.ValidationError as error:
        raise ValueError(f"Invalid notebook {path.name}: {error.message}") from None
    return nbformat.writes(notebook).encode()


def describe(spec: JobSpec, *, skip=()) -> dict:
    """Plan the snapshot of a spec whose inputs are all local paths."""
    root, files = scan(spec.source, spec.exclude, skip=skip)
    source = spec.source.expanduser().resolve()
    entrypoint, kind = _entry(spec, source, root, files)
    if spec.requirements and Path(safe_relative(spec.requirements)) not in files:
        raise ValueError("requirements must identify an included project file")
    return dict(
        root=str(root),
        kind=kind,
        single_file=source.is_file(),
        entrypoint=entrypoint,
        module=spec.module,
        files=[p.as_posix() for p in files],
        bytes=sum((root / p).stat().st_size for p in files),
        inputs={alias: _describe_input(path, skip) for alias, path in spec.inputs.items()},
        gpu=spec.gpu,
        accelerator=spec.accelerator,
        internet=spec.internet,
        timeout_seconds=spec.timeout_seconds,
        private=True,
        datasets=spec.datasets,
        environment_keys=list(spec.env),
    )


def _entry(spec: JobSpec, source: Path, root: Path, files: list[Path]) -> tuple[str | None, str]:
    """(entrypoint, kind) of what runs: a file source itself, a module, or an entrypoint in the folder."""
    entrypoint = spec.entrypoint
    if source.is_file():
        if entrypoint or spec.module:
            raise ValueError("For a file source, omit entrypoint/module; its filename is the entrypoint")
        entrypoint = source.name
    if spec.module:
        module_path = spec.module.replace(".", "/")
        if not any(Path(p) in files for p in (module_path + ".py", module_path + "/__main__.py")):
            raise ValueError(f"Module {spec.module} is absent or excluded from the snapshot")
        return entrypoint, "script"
    if not entrypoint:
        raise ValueError("Folder sources require entrypoint or module")
    entrypoint = safe_relative(entrypoint)
    if Path(entrypoint) not in files:
        raise ValueError(f"Entrypoint is absent or excluded: {entrypoint}")
    if Path(entrypoint).suffix not in {".py", ".ipynb"}:
        raise ValueError("Entrypoint must be a .py or .ipynb file")
    if entrypoint.endswith(".ipynb"):
        clean_notebook(root / entrypoint, python=True)
        return entrypoint, "notebook"
    return entrypoint, "script"


def _describe_input(path: Path, skip) -> dict:
    # Data folders often .gitignore exactly the files they exist to carry; only .kgrignore applies.
    root, files = scan(path, [], ignore_files=(".kgrignore",), skip=skip)
    return dict(
        root=str(root),
        files=[p.as_posix() for p in files],
        bytes=sum((root / p).stat().st_size for p in files),
    )


def plain_files(root: Path, *, allow_bundle_manifest=False) -> list[str]:
    """Files for a dataset copy, optionally unwrapping a verified runner bundle.

    A runner-created dataset already contains our manifest. Verify its complete
    inventory and hashes before regenerating that metadata in the new snapshot.
    Arbitrary user inputs still reject the reserved name by default.
    """
    files = []
    for current, dirs, names in os.walk(root):
        for name in [*dirs, *names]:
            if (Path(current) / name).is_symlink():
                raise ValueError(f"Symlinks are not supported: {name}")
        files += [(Path(current) / name).relative_to(root).as_posix() for name in names]
    if MANIFEST in files:
        if not allow_bundle_manifest:
            raise ValueError(f"{MANIFEST} is reserved")
        try:
            metadata = json.loads((root / MANIFEST).read_text())
            records = manifest_records(metadata, metadata["digest"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid existing bundle manifest") from error
        if set(files) != set(records) | {MANIFEST} or MANIFEST in records:
            raise ValueError("Existing bundle inventory differs from manifest")
        verify_files(root, records)
        files = list(records)
    if not files:
        raise ValueError("The dataset has no files")
    return sorted(files)


def snapshot_bundle(root: Path, files: list, bundle_root: Path, *, notebooks=False, screen=True) -> dict:
    """Copy an inventory of files into an immutable, content-addressed bundle; see BundleWriter."""
    return BundleWriter(bundle_root, notebooks=notebooks, screen=screen).write(root, files)


def bundles_dir(state_dir: Path) -> Path:
    """Where the state directory keeps its bundles, a folder per digest."""
    return state_dir / "bundles"


def bundle_payload(state_dir: Path, digest: str) -> Path:
    """A saved bundle's archive: every file and the manifest, and the only copy the runner keeps."""
    return bundles_dir(state_dir) / digest / PAYLOAD


def bundle_files(state_dir: Path, digest: str, names) -> dict[str, bytes]:
    """Some files of a saved bundle, read from its archive."""
    with zipfile.ZipFile(bundle_payload(state_dir, digest)) as archive:
        return {name: archive.read(name) for name in names}


def bundle_manifest(state_dir: Path, digest: str) -> dict:
    """A saved bundle's file records, {name: {"sha256", "size"}}, checked against its digest.

    The one copy of a bundle's file list: read from its archive, or from the manifest it kept when
    its archive was released.
    """
    folder = bundles_dir(state_dir) / digest
    try:
        return _archived_records(folder, digest)
    except FileNotFoundError:
        return manifest_records(json.loads((folder / RELEASED).read_bytes()), digest)


def release_bundle(state_dir: Path, digest: str) -> int:
    """Delete a bundle's archive whose files can be made again from where they came; bytes freed.

    Only for bundles made from another job's downloaded outputs. The manifest stays, so that the
    bundle can be rebuilt and checked to hold the same files (see reruns.Reruns).
    """
    folder = bundles_dir(state_dir) / digest
    payload = folder / PAYLOAD
    size = payload.stat().st_size
    atomic_write(folder / RELEASED, _manifest_bytes(digest, _archived_records(folder, digest)))
    payload.unlink()
    return size


def _archived_records(folder: Path, digest: str) -> dict:
    with zipfile.ZipFile(folder / PAYLOAD) as archive:
        return manifest_records(json.loads(archive.read(MANIFEST)), digest)


def _manifest_bytes(digest: str, records: dict) -> bytes:
    return json_bytes(dict(schema_version=1, digest=digest, files=records))


class BundleWriter:
    """Writes immutable, content-addressed bundles: bundle_root/DIGEST/payload.zip.

    Files go straight into the archive, which is byte-for-byte reproducible; no unpacked copy is
    kept. screen rejects files containing recognizable credentials; copies of provider datasets,
    which are already on the provider, are not screened. notebooks clears notebooks' outputs.

    The files are hashed first. A bundle already saved with that digest, and screened by this
    version of the screen when this writer screens, is reused without screening or archiving
    again: most submissions repeat code and data that are already saved.
    """

    def __init__(self, bundle_root: Path, *, notebooks=False, screen=True):
        self.bundle_root = bundle_root
        self.notebooks = notebooks
        self.screen = screen

    def write(self, root: Path, files: list) -> dict:
        # In name order, so the same files always make the same archive.
        names = sorted(Path(relative).as_posix() for relative in files)
        records = {name: self._record(root / name) for name in names}
        digest = json_digest(records)
        if not self._reusable(digest):
            self._build(root, names, records, digest)
        return dict(digest=digest, bytes=sum(record["size"] for record in records.values()), files=records)

    def _record(self, original: Path) -> dict:
        """A file's record as the archive will hold it: a notebook cleared of its outputs."""
        cleaned = self._cleaned(original)
        if cleaned is None:
            return {"sha256": file_digest(original), "size": original.stat().st_size}
        return {"sha256": hashlib.sha256(cleaned).hexdigest(), "size": len(cleaned)}

    def _reusable(self, digest: str) -> bool:
        """Whether a saved archive holds these files, screened by this screen if this writer screens.

        Its manifest is checked against the digest; the file contents are verified wherever a
        bundle is unpacked (runtime.verify_files).
        """
        folder = self.bundle_root / digest
        if self.screen and _text(folder / SCREENED) != SCREEN_VERSION:
            return False
        try:
            _archived_records(folder, digest)
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            return False
        return True

    def _build(self, root: Path, names: list[str], records: dict, digest: str) -> None:
        self.bundle_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.TemporaryDirectory(prefix=".building-", dir=self.bundle_root) as temporary:
            payload = Path(temporary) / PAYLOAD
            with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name in names:
                    if self._copy(root / name, archive, name) != records[name]:
                        raise ValueError(f"File changed during snapshot; submit again: {root / name}")
                manifest = _manifest_bytes(digest, records)
                with archive.open(_archive_entry(MANIFEST, len(manifest)), "w") as target:
                    target.write(manifest)
            with payload.open("rb") as written:
                os.fsync(written.fileno())
            self._publish(payload, digest)
        if self.screen:
            atomic_write(self.bundle_root / digest / SCREENED, SCREEN_VERSION.encode())

    def _copy(self, original: Path, archive: zipfile.ZipFile, name: str) -> dict:
        """Add one file to the archive, screened; it must not change meanwhile. Returns its record."""
        before = original.stat()
        cleaned = self._cleaned(original)
        size = before.st_size if cleaned is None else len(cleaned)
        with archive.open(_archive_entry(name, size), "w") as output:
            if cleaned is not None:
                self._check(cleaned, name)
                output.write(cleaned)
                digest = hashlib.sha256(cleaned)
            else:
                digest, size = self._stream(original, output, name)
        after = original.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ino,
        ):
            raise ValueError(f"File changed during snapshot; submit again: {original}")
        return {"sha256": digest.hexdigest(), "size": size}

    def _cleaned(self, original: Path) -> bytes | None:
        if not (self.notebooks and original.suffix == ".ipynb"):
            return None
        try:
            return clean_notebook(original)
        except ValueError:
            return None  # Only the entrypoint runs, and describe() validated it; copy others unchanged.

    def _stream(self, original: Path, output, name: str):
        digest, size, tail = hashlib.sha256(), 0, b""
        with original.open("rb") as stream:
            while chunk := stream.read(MIB):
                # A credential split between two chunks is still found in the previous chunk's tail.
                self._check(tail + chunk, name)
                digest.update(chunk)
                output.write(chunk)
                size += len(chunk)
                tail = chunk[-512:]
        return digest, size

    def _check(self, data: bytes, name: str) -> None:
        if self.screen and (kind := detected_secret(data)):
            raise ValueError(f"Detected {kind} in {name}; remove or exclude that credential")

    def _publish(self, payload: Path, digest: str) -> None:
        """Move a finished archive into place, replacing a released or damaged one.

        Archives are reproducible, so one replaced meanwhile by another writer has the same bytes,
        and a reader that has it open keeps reading the file it opened.
        """
        folder = self.bundle_root / digest
        folder.mkdir(exist_ok=True, mode=0o700)
        os.replace(payload, folder / PAYLOAD)
        (folder / RELEASED).unlink(missing_ok=True)
        sync_folder(folder)


def _text(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def _archive_entry(name: str, size: int) -> zipfile.ZipInfo:
    """An archive entry that does not depend on when or where it was written."""
    info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    # Known in advance, so a file over 2 GiB gets ZIP64 headers rather than failing.
    info.file_size = size
    return info


def snapshot(spec: JobSpec, state_dir: Path, *, skip=()) -> dict:
    plan = describe(spec, skip=skip)
    parts = [plan, *plan["inputs"].values()]
    if any((Path(part["root"]) / name).is_relative_to(state_dir) for part in parts for name in part["files"]):
        raise ValueError("The state directory must not be inside a source or input folder")

    def save(part, **options):
        return snapshot_bundle(Path(part["root"]), part["files"], bundles_dir(state_dir), **options)

    return {key: plan[key] for key in ("kind", "single_file", "entrypoint", "module")} | {
        "source": save(plan, notebooks=True),
        "inputs": {alias: save(part) for alias, part in plan["inputs"].items()},
    }

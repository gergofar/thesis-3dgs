"""What a saved artefact needs in order to still mean something in six months.

A PLY is a scene; it is not a result. A result is a scene plus the claim "this is what
configuration C, seed S, code commit G produced from dataset D" — and every one of those
four is needed to defend a reported number, or to reproduce it after the code has
moved on. None of them can be recovered from the PLY afterwards.

So they are recorded at save time, together, in the sidecar. The dataset is identified by a
HASH of its camera transforms rather than by its path, because a path is not an identity:
re-running the extractor with a different camera model or a fixed rolling shutter leaves
the directory name unchanged and every number in it different.

Identity and integrity are two different checks, and both live here. The FINGERPRINT
(`dataset_fingerprint`) says which dataset an artefact came from — it hashes the manifest,
not the data, so it is cheap enough to record at every checkpoint. VERIFICATION
(`verify_manifest`) says the data still matches its manifest — it re-hashes every listed
file, so it runs at the moments that matter: resuming a run, evaluating a model.
`assert_same_dataset` composes the two, and is the one entry point consumers should use.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, is_dataclass


def _git(cwd: str, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                             text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


# Directories that never hold run-defining sources — build residue and environments.
_SNAPSHOT_SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache",
                       "node_modules", "build", "dist"}


def _snapshot_paths(root: str) -> list[str]:
    """The repo-relative paths whose CONTENT is the run's executable surface.

    Package sources (`libs/*/src`, `src/`), the notebooks, and the dependency
    manifests. Deliberately NOT the tests, the docs or the notebook outputs: none of
    them change what a running training executes, and an identity that moves when a
    test is edited mid-run would fail-close on exactly the harmless case the old
    raw-diff hash did.
    """
    picked: list[str] = []
    src_roots = [os.path.join(root, "src")]
    libs = os.path.join(root, "libs")
    if os.path.isdir(libs):
        for lib in sorted(os.listdir(libs)):
            src_roots.append(os.path.join(libs, lib, "src"))
            for name in ("pyproject.toml",):
                p = os.path.join(libs, lib, name)
                if os.path.isfile(p):
                    picked.append(p)
    for src in src_roots:
        for dirpath, dirnames, filenames in os.walk(src):
            dirnames[:] = [d for d in dirnames
                           if d not in _SNAPSHOT_SKIP_DIRS
                           and not d.endswith(".egg-info") and not d.startswith(".")]
            picked.extend(os.path.join(dirpath, f)
                          for f in filenames if f.endswith(".py"))
    nb_dir = os.path.join(root, "notebooks")
    if os.path.isdir(nb_dir):
        picked.extend(os.path.join(nb_dir, f)
                      for f in sorted(os.listdir(nb_dir)) if f.endswith(".ipynb"))
    for name in ("pyproject.toml", "uv.lock"):
        p = os.path.join(root, name)
        if os.path.isfile(p):
            picked.append(p)
    return sorted(os.path.relpath(p, root) for p in picked if os.path.isfile(p))


def _notebook_source_digest(path: str) -> str:
    """SHA-256 of a notebook's CODE-CELL SOURCES — outputs and metadata excluded.

    Executing a notebook rewrites its outputs and execution counts on every autosave;
    hashing the file bytes makes each render a new code identity, which is how the
    Run 3 artefacts ended up labelled by a diff hash nobody can reconstruct. The cell
    sources are what actually executes. An unparseable notebook falls back to file
    bytes — fail closed, never silent.
    """
    try:
        with open(path, encoding="utf-8") as f:
            nb = json.load(f)
        h = hashlib.sha256()
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            src = cell.get("source", "")
            if isinstance(src, list):
                src = "".join(src)
            h.update(src.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()
    except (OSError, ValueError):
        return file_digest(path) or ""


# One snapshot per repo root, invalidated by a stat signature (path, size, mtime_ns)
# — the walk is milliseconds, the hash of 26 MB of notebooks is not, and the trainer
# captures its identity at every construction.
_SOURCE_CACHE: dict[str, tuple[tuple, dict]] = {}


def source_snapshot(repo_dir: str | None = None) -> dict | None:
    """A semantic hash of the sources a run executes — and nothing else.

    Per-file SHA-256 of the package sources and dependency manifests, the CODE-CELL
    sources (not outputs) of every notebook, folded into one aggregate. Two states
    share a `source_sha256` iff the executable surface is identical: notebook
    autosaves, docs edits and test edits do not move it; a one-line change in any
    package source or notebook cell does.

    repo_dir:  a directory inside the repository; None → this file's

    Returns: dict with `source_sha256` and `files` {relpath: sha256},
             or None outside a git repository
    """
    cwd = repo_dir or os.path.dirname(os.path.abspath(__file__))
    root = _git(cwd, "rev-parse", "--show-toplevel")
    if not root:
        return None

    rels = _snapshot_paths(root)
    signature = tuple((r, s.st_size, s.st_mtime_ns)
                      for r in rels for s in (os.stat(os.path.join(root, r)),))
    cached = _SOURCE_CACHE.get(root)
    if cached is not None and cached[0] == signature:
        return {"source_sha256": cached[1]["source_sha256"],
                "files": dict(cached[1]["files"])}

    files: dict[str, str] = {}
    for rel in rels:
        full = os.path.join(root, rel)
        if rel.endswith(".ipynb"):
            files[rel] = _notebook_source_digest(full)
        else:
            files[rel] = file_digest(full) or ""
    agg = hashlib.sha256()
    for rel in sorted(files):
        agg.update(rel.encode("utf-8"))
        agg.update(b"\x00")
        agg.update(files[rel].encode("utf-8"))
        agg.update(b"\n")
    record = {"source_sha256": agg.hexdigest(), "files": files}
    _SOURCE_CACHE[root] = (signature, {"source_sha256": record["source_sha256"],
                                       "files": dict(files)})
    return record


def git_commit(repo_dir: str | None = None) -> dict | None:
    """The commit the code was at, whether the tree was dirty — and what the SOURCES were.

    A dirty tree is recorded, not hidden: "commit abc123 plus uncommitted changes" is an
    honest and useful thing to know about a result, and silently reporting the commit alone
    would be a claim the code does not support. The raw diff hash records WHICH dirty
    state, for forensics; the `source_sha256` (see ``source_snapshot``) is the identity
    comparisons act on — it ignores notebook outputs and docs, so an autosave is not an
    identity change and a real source edit always is.

    repo_dir:  a directory inside the repository; None → this file's

    Returns: dict with `commit`, `dirty`, `source_sha256`, `source_files`
             (+ `diff_sha256` when dirty), or None outside a git repository
    """
    cwd = repo_dir or os.path.dirname(os.path.abspath(__file__))
    commit = _git(cwd, "rev-parse", "HEAD")
    if commit is None:
        return None

    status = _git(cwd, "status", "--porcelain")
    record: dict = {"commit": commit, "dirty": bool(status)}
    if record["dirty"]:
        # WHICH dirty state, not just that there is one. The hash covers the tracked
        # diff, the porcelain listing, and the CONTENTS of untracked files —
        # descending into untracked DIRECTORIES too, which porcelain reports only by
        # name (`?? dir/`).
        diff = _git(cwd, "diff", "HEAD")
        h = hashlib.sha256(((status or "") + "\n" + (diff or "")).encode())
        root = _git(cwd, "rev-parse", "--show-toplevel") or cwd
        for line in (status or "").splitlines():
            if not line.startswith("??"):
                continue
            entry = os.path.join(root, line[3:].strip())
            if os.path.isfile(entry):
                targets = [entry]
            elif os.path.isdir(entry):
                targets = sorted(
                    os.path.join(dp, f)
                    for dp, dns, fns in os.walk(entry)
                    for f in fns
                    if not any(part in _SNAPSHOT_SKIP_DIRS or part.startswith(".")
                               for part in os.path.relpath(dp, root).split(os.sep)))
            else:
                targets = []
            for p in targets:
                h.update(os.path.relpath(p, root).encode())
                h.update((file_digest(p) or "").encode())
        record["diff_sha256"] = h.hexdigest()

    snapshot = source_snapshot(cwd)
    if snapshot is not None:
        record["source_sha256"] = snapshot["source_sha256"]
        record["source_files"]  = snapshot["files"]
    return record


def file_digest(path: str) -> str | None:
    """SHA-256 of a file's bytes.

    path:  the file

    Returns: str — hex digest, or None when the file does not exist
    """
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dataset_fingerprint(dataset_dir: str | None) -> dict | None:
    """Identify the dataset a run consumed, by content rather than by path.

    The primary identity is the hash of `manifest.json`, which the extractor writes
    last and which contains the SHA-256 of EVERY file in the dataset plus the raw
    tfrecord's. Its hash therefore changes iff any byte of the dataset does. Hashing
    only `transforms.json` — the previous behaviour, kept as a fallback for datasets
    that predate the manifest — identifies the extraction's SCHEMA, not its bytes: a
    re-run with a fixed colouriser changes every sweep and not one line of the index,
    and the two datasets would have fingerprinted as identical.

    dataset_dir:  the processed dataset root; None → no fingerprint

    Returns: dict — the directory, the hashes, and what the identity is based on
    """
    if not dataset_dir:
        return None

    manifest   = os.path.join(dataset_dir, "manifest.json")
    transforms = os.path.join(dataset_dir, "transforms.json")

    record: dict = {
        "dataset_dir":       dataset_dir,
        "manifest_sha256":   file_digest(manifest),
        "transforms_sha256": file_digest(transforms),
        # What a comparison may rely on. "manifest" covers every byte; "transforms"
        # covers only the index, and a consumer should say so when it matters.
        "identity": "manifest" if os.path.exists(manifest) else "transforms",
    }

    try:
        with open(transforms) as f:
            data = json.load(f)
        record["camera_model"] = data.get("camera_model")
        record["extractor"]    = data.get("extractor")
        record["segment"]      = data.get("segment")
    except (OSError, ValueError):
        pass

    return record


def verify_manifest(dataset_dir: str) -> int:
    """Prove the dataset's bytes still match its manifest — fail closed.

    The fingerprint above is an IDENTITY, not an integrity check: it hashes
    `manifest.json` alone, and the manifest only lists what every file's SHA-256 WAS
    when the extractor finished. Modify a sweep or a mask in place and the fingerprint
    keeps vouching for the dataset, because the manifest never changed. This function
    closes that gap: it re-hashes every listed file and refuses on the first
    discrepancy — a file missing, resized, rewritten, or present on disk without being
    listed. (Dotfiles are exempt: macOS drops `.DS_Store` into any directory it looks
    at, and the extractor's own `.gitkeep` is tracked bookkeeping, not data.)

    Hashing the whole dataset costs a few seconds, which is why this runs at the
    moments that matter — resume, evaluation — and not at every checkpoint save.

    dataset_dir:  the processed dataset root

    Raises: ValueError — naming every offending file (missing/corrupt manifest included)

    Returns: int — the number of files verified
    """
    manifest_path = os.path.join(dataset_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        raise ValueError(
            f"{dataset_dir} has no manifest.json — nothing vouches for its bytes. "
            f"Re-run the extractor; it writes the manifest as its final step."
        )
    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError(f"{manifest_path} is unreadable or malformed: {e}") from e

    # The manifest's own schema is part of what is being verified. An unknown version
    # could mean anything; a `files` that is not a mapping would crash below with an
    # AttributeError instead of a verdict; and an entry whose path climbs out of the
    # dataset would make this function hash — and effectively vouch for — files that
    # are not the dataset's at all.
    version = manifest.get("version")
    if version != 1:
        raise ValueError(
            f"{manifest_path} is manifest version {version!r}; this code reads "
            f"version 1. Refusing to guess what its entries mean."
        )
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError(
            f"{manifest_path} is malformed: 'files' must map relative paths to hash "
            f"entries, got {type(files).__name__}."
        )
    if not files:
        raise ValueError(
            f"{manifest_path} lists no files — an empty dataset is not a dataset, "
            f"and 'verified: 0 files' must not read as a pass."
        )
    raw = manifest.get("raw_tfrecord")
    if raw is not None and not (
            isinstance(raw, dict)
            and isinstance(raw.get("name"), str) and raw.get("name")
            and isinstance(raw.get("sha256"), str) and len(raw.get("sha256", "")) == 64
            and isinstance(raw.get("bytes"), int)
            and not isinstance(raw.get("bytes"), bool)
            and raw.get("bytes") > 0):
        raise ValueError(
            f"{manifest_path} carries a malformed raw_tfrecord record. The chain of "
            f"custody back to the raw segment is a name + 64-hex SHA-256 + positive "
            f"size, or absent entirely — a half-record vouches for nothing while "
            f"looking like it does."
        )

    # realpath, not abspath: a symlink INSIDE the dataset pointing outside it would
    # otherwise pass the containment test while this function hashes — and vouches
    # for — bytes that are not the dataset's.
    root = os.path.realpath(dataset_dir)
    problems: list[str] = []
    for rel, entry in sorted(files.items()):
        if not isinstance(entry, dict):
            problems.append(f"malformed entry: {rel}")
            continue
        full = os.path.realpath(os.path.join(root, rel))
        if os.path.isabs(rel) or not full.startswith(root + os.sep):
            problems.append(f"escapes the dataset: {rel}")
            continue
        # isfile, not exists: a directory where a file should be is not "present",
        # and file_digest on it would leak an IsADirectoryError instead of a verdict.
        if not os.path.isfile(full):
            problems.append(f"missing: {rel}")
            continue
        size = os.path.getsize(full)
        if size != entry.get("bytes"):
            problems.append(f"resized: {rel} ({entry.get('bytes')} B -> {size} B)")
            continue
        if file_digest(full) != entry.get("sha256"):
            problems.append(f"rewritten: {rel}")

    listed = set(files)
    for root, _, names in os.walk(dataset_dir):
        for name in names:
            if name.startswith(".") or name == "manifest.json":
                continue
            rel = os.path.relpath(os.path.join(root, name), dataset_dir)
            if rel not in listed:
                problems.append(f"unlisted: {rel}")

    if problems:
        shown = "; ".join(problems[:5]) + ("; …" if len(problems) > 5 else "")
        raise ValueError(
            f"{dataset_dir} does not match its manifest ({len(problems)} "
            f"discrepancies): {shown}. The dataset was modified after extraction — "
            f"nothing produced from it can be tied to these bytes. Re-run the extractor."
        )
    return len(files)


def assert_same_dataset(saved: dict, dataset_dir: str, verify: bool = True) -> None:
    """Refuse to pair an artefact with data it was not produced from.

    ``saved`` is the ``dataset`` record an artefact carries (`dataset_fingerprint` at
    save time); ``dataset_dir`` is the data it is about to be used with. Two rules,
    both fail-closed:

    - A manifest identity NEVER downgrades. An artefact that named its data by the
      manifest (every byte) must not be accepted on the strength of `transforms.json`
      alone — deleting the manifest would otherwise loosen the check exactly when it
      is needed. Only an artefact that predates the manifest is compared by transforms,
      because that is all it ever recorded.
    - Matching fingerprints prove the manifests agree, not that the files still match
      them; ``verify`` re-hashes every listed file to close that last gap.

    saved:        the artefact's recorded dataset fingerprint
    dataset_dir:  the dataset it is about to be used with
    verify:       also run ``verify_manifest`` after the identity matches

    Raises: ValueError — different dataset, downgrade attempt, or failed verification

    Returns: None
    """
    # An "identity" whose every hash is None is a fingerprint of NOTHING — it comes
    # from pointing at a directory that does not exist (or holds no dataset), and two
    # such nothings must not vouch for each other by being equally absent.
    if saved.get("manifest_sha256") is None and saved.get("transforms_sha256") is None:
        raise ValueError(
            f"the artefact's dataset fingerprint is empty (recorded against "
            f"{saved.get('dataset_dir')!r}, which held no manifest and no transforms) — "
            f"it does not identify any data, so no dataset can be accepted on it."
        )
    current = dataset_fingerprint(dataset_dir)
    if (current is None
            or (current.get("manifest_sha256") is None
                and current.get("transforms_sha256") is None)):
        raise ValueError(
            f"no dataset at {dataset_dir!r} to check against — the directory holds "
            f"neither a manifest.json nor a transforms.json."
        )

    # The identity kind is a closed enum. An unknown value — a typo, or a future
    # format this code predates — must not quietly fall through to the WEAKEST
    # comparison; that is a downgrade wearing a spelling mistake.
    if saved.get("identity") not in ("manifest", "transforms"):
        raise ValueError(
            f"the artefact's dataset identity kind is {saved.get('identity')!r}; this "
            f"code knows 'manifest' and 'transforms'. Refusing to guess which "
            f"comparison it deserves — an unknown kind must not default to the "
            f"weakest one."
        )

    if saved.get("identity") == "manifest":
        if current.get("identity") != "manifest":
            raise ValueError(
                f"the artefact identifies its dataset by manifest, but {dataset_dir} "
                f"has no manifest.json. Refusing to fall back to the transforms hash: "
                f"it covers only the index, and a re-extraction can change every image "
                f"and sweep without touching one line of it. Re-run the extractor."
            )
        if saved.get("manifest_sha256") != current.get("manifest_sha256"):
            raise ValueError(
                f"the artefact was produced from a different dataset than {dataset_dir} "
                f"(manifest_sha256: {str(saved.get('manifest_sha256'))[:12]}… vs "
                f"{str(current.get('manifest_sha256'))[:12]}…)."
            )
        if verify:
            verify_manifest(dataset_dir)
    elif saved.get("transforms_sha256") != current.get("transforms_sha256"):
        raise ValueError(
            f"the artefact was produced from a different dataset than {dataset_dir} "
            f"(transforms_sha256: {str(saved.get('transforms_sha256'))[:12]}… vs "
            f"{str(current.get('transforms_sha256'))[:12]}…)."
        )


def changed_sources(identity: dict, current: dict) -> list[str]:
    """Which snapshot files differ between two code identities.

    identity:  the run's starting code identity (must carry ``source_files``)
    current:   the current ``git_commit()`` record

    Returns: list[str] — changed / added / removed paths, sorted
    """
    old = identity.get("source_files") or {}
    new = current.get("source_files") or {}
    return sorted(p for p in set(old) | set(new) if old.get(p) != new.get(p))


def assert_code_unchanged(identity: dict | None, repo_dir: str | None = None) -> None:
    """The code about to produce an artefact must be the code the run started with.

    One policy, shared by the checkpoint and the final sidecar so they cannot drift
    apart. A COMMIT change is never innocent (under a notebook's %autoreload it is two
    implementations sharing one run) and raises. On the same commit the comparison is
    SEMANTIC: the `source_sha256` covers package sources, notebook cell sources and
    the dependency manifests — a changed source raises, naming the files, while
    notebook outputs, docs and test edits move nothing. (An earlier policy compared
    the raw dirty-diff hash, which a notebook autosave changes on every render; it
    could therefore only warn, and a real mid-run code edit sailed through as the
    same warning.) Identities recorded before the semantic snapshot existed fall back
    to that warning, because a hash they never stored cannot be demanded of them.

    identity:  the git record captured when the run started; None (no repo at start)
               disables the check
    repo_dir:  where to read the current state; None → this package's repository

    Raises: ValueError on a commit change or a source change

    Returns: None
    """
    import warnings

    current = git_commit(repo_dir)
    if identity is None or current is None:
        return
    if identity.get("commit") != current.get("commit"):
        raise ValueError(
            f"the code changed mid-run: this run started at commit "
            f"{str(identity.get('commit'))[:12]} and the working tree is now at "
            f"{str(current.get('commit'))[:12]}. Refusing to produce an artefact that "
            f"labels the run with code it did not start on — restore the starting "
            f"commit, or restart the run on the new one."
        )
    if identity.get("source_sha256") and current.get("source_sha256"):
        if identity["source_sha256"] != current["source_sha256"]:
            changed = changed_sources(identity, current)
            shown = ", ".join(changed[:5]) + (", …" if len(changed) > 5 else "")
            raise ValueError(
                f"the SOURCES changed mid-run ({len(changed)} file(s): {shown}). "
                f"Under a notebook's %autoreload the remaining iterations execute "
                f"different code than the ones already trained — that is a different "
                f"run wearing this run's name. Restore the starting sources, or "
                f"restart the run on the new ones."
            )
        return
    if ((bool(identity.get("dirty")), identity.get("diff_sha256"))
            != (bool(current.get("dirty")), current.get("diff_sha256"))):
        warnings.warn(
            "the working tree's uncommitted state changed since this run started; "
            "the artefact records the run's STARTING state. Harmless for docs edits — "
            "but a code edit under a notebook's %autoreload changes what the remaining "
            "iterations execute, and that is a different run.",
            RuntimeWarning,
            stacklevel=2,
        )


def environment_record() -> dict:
    """The numeric environment a result was produced under.

    A PSNR is a function of the code AND of the kernels underneath it; torch, numpy
    and the platform are the part of the stack that changes numerics without changing
    a line of this repository.

    Returns: dict — JSON-serializable version/platform strings
    """
    import platform

    import numpy
    import torch

    return {
        "torch":    str(torch.__version__),
        "python":   platform.python_version(),
        "numpy":    str(numpy.__version__),
        "platform": platform.platform(),
    }


def run_provenance(
    config=None,
    seed: int | None = None,
    dataset_dir: str | None = None,
    extra: dict | None = None,
    dataset_identity: dict | None = None,
    code_identity: dict | None = None,
) -> dict:
    """Everything needed to re-run a result, in one dict.

    config:            the TrainerConfig the run used (a dataclass, or its asdict)
    seed:              the run's seed — the VIEW ORDER and the split's children
    dataset_dir:       the processed dataset the run consumed
    extra:             anything else worth recording; the reserved keys below are
                       protected — an extra that could overwrite `git` or `dataset`
                       would let free-form metadata rewrite the testimony
    dataset_identity:  the fingerprint captured when the run's data was VERIFIED and
                       loaded. When given, it is copied — not recomputed — because the
                       live path is a moving target: the extractor replaces it
                       atomically, and a save-time re-scan can label a run with data
                       it never trained on.
    code_identity:     the git record captured when the run STARTED
                       (``trainer.code_identity``). Same principle as the dataset's:
                       a save-time `git_commit()` labels the run with whatever the
                       tree is at save time, and a checkout between the last
                       checkpoint and the final save once did exactly that.

    Returns: dict — JSON-serializable
    """
    record: dict = {
        "git":         code_identity if code_identity is not None else git_commit(),
        "environment": environment_record(),
        "seed":        seed,
        "dataset":     (dataset_identity if dataset_identity is not None
                        else dataset_fingerprint(dataset_dir)),
        "config":      asdict(config) if is_dataclass(config) else config,
    }
    if extra:
        clash = set(extra) & set(record)
        if clash:
            raise ValueError(
                f"extra must not overwrite the protected provenance fields "
                f"{sorted(clash)} — free-form metadata does not get to rewrite the "
                f"run's testimony."
            )
        record.update(extra)
    return record

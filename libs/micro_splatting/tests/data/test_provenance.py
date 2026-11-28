"""Identity and integrity are two different claims, and both have to hold.

The FINGERPRINT (`dataset_fingerprint`) hashes the manifest, not the data — it says
which dataset an artefact came from, cheaply enough to record at every checkpoint.
That leaves a gap: the manifest records what every file's hash WAS at extraction,
and nothing about the fingerprint notices a file rewritten afterwards. VERIFICATION
(`verify_manifest`) closes it by re-hashing every listed file, and
`assert_same_dataset` composes the two with one more rule — a manifest identity
never downgrades to the transforms hash, because deleting the manifest must not
weaken the very check it anchors.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest

from micro_splatting.data.provenance import (
    assert_same_dataset,
    dataset_fingerprint,
    verify_manifest,
)


def _write_manifest(root) -> None:
    """Manifest over every non-hidden file, in the extractor's layout."""
    files = {}
    for dirpath, _, names in os.walk(root):
        for name in sorted(names):
            if name.startswith(".") or name == "manifest.json":
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root)
            with open(full, "rb") as f:
                payload = f.read()
            files[rel] = {"sha256": hashlib.sha256(payload).hexdigest(),
                          "bytes": len(payload)}
    (root / "manifest.json").write_text(json.dumps({"version": 1, "files": files}))


def _dataset(root, tag: str = "a", transforms: str | None = None) -> str:
    """A minimal extracted dataset: transforms.json, one sweep, a manifest."""
    d = root / f"processed_{tag}"
    (d / "lidar").mkdir(parents=True)
    (d / "transforms.json").write_text(
        transforms if transforms is not None
        else json.dumps({"camera_model": "PINHOLE_ROLLING_SHUTTER", "segment": tag}))
    (d / "lidar" / "frame_0000.npz").write_bytes(b"sweep-bytes-" + tag.encode())
    _write_manifest(d)
    return str(d)


# ─── verify_manifest: every listed byte, and nothing unlisted ───────────────

def test_an_intact_dataset_verifies(tmp_path):
    d = _dataset(tmp_path)
    assert verify_manifest(d) == 2


def test_a_rewritten_file_is_caught(tmp_path):
    """Same size, different bytes — the case the size check alone would wave through,
    and the case the fingerprint NEVER sees: the manifest did not change, so the
    dataset still fingerprints as itself while its contents are something else."""
    d = _dataset(tmp_path)
    sweep = os.path.join(d, "lidar", "frame_0000.npz")
    original = open(sweep, "rb").read()
    with open(sweep, "wb") as f:
        f.write(b"X" * len(original))

    before = dataset_fingerprint(d)["manifest_sha256"]
    assert before == dataset_fingerprint(d)["manifest_sha256"]  # fingerprint is blind
    with pytest.raises(ValueError, match="rewritten: lidar"):
        verify_manifest(d)


def test_a_resized_file_is_caught(tmp_path):
    d = _dataset(tmp_path)
    with open(os.path.join(d, "lidar", "frame_0000.npz"), "ab") as f:
        f.write(b"trailing")
    with pytest.raises(ValueError, match="resized: lidar"):
        verify_manifest(d)


def test_a_missing_file_is_caught(tmp_path):
    d = _dataset(tmp_path)
    os.remove(os.path.join(d, "lidar", "frame_0000.npz"))
    with pytest.raises(ValueError, match="missing: lidar"):
        verify_manifest(d)


def test_an_unlisted_file_is_caught(tmp_path):
    """A file the manifest never heard of is as suspect as a rewritten one — it is
    data the extractor did not produce, sitting where the loaders will read it."""
    d = _dataset(tmp_path)
    with open(os.path.join(d, "lidar", "frame_0001.npz"), "wb") as f:
        f.write(b"planted")
    with pytest.raises(ValueError, match="unlisted: lidar"):
        verify_manifest(d)


def test_dotfiles_are_not_data(tmp_path):
    """macOS drops .DS_Store into any directory it looks at; failing on it would make
    the check cry wolf on every Mac, which is how checks get disabled."""
    d = _dataset(tmp_path)
    with open(os.path.join(d, ".DS_Store"), "wb") as f:
        f.write(b"finder debris")
    assert verify_manifest(d) == 2


def test_a_missing_manifest_fails_closed(tmp_path):
    d = _dataset(tmp_path)
    os.remove(os.path.join(d, "manifest.json"))
    with pytest.raises(ValueError, match="no manifest"):
        verify_manifest(d)


def test_a_corrupt_manifest_fails_closed(tmp_path):
    d = _dataset(tmp_path)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        f.write("{not json")
    with pytest.raises(ValueError, match="unreadable or malformed"):
        verify_manifest(d)


# ─── assert_same_dataset: identity first, then integrity, never weaker ──────

def test_the_same_dataset_is_accepted(tmp_path):
    d = _dataset(tmp_path)
    assert_same_dataset(dataset_fingerprint(d), d)


def test_a_different_dataset_is_refused(tmp_path):
    a = _dataset(tmp_path, "a")
    b = _dataset(tmp_path, "b")
    with pytest.raises(ValueError, match="different dataset"):
        assert_same_dataset(dataset_fingerprint(a), b)


def test_a_manifest_identity_never_downgrades(tmp_path):
    """Deleting manifest.json leaves transforms.json — and its hash — untouched, so a
    transforms-only comparison would PASS on a directory whose images and sweeps could
    be anything. The artefact named its data by the manifest; nothing less is a match."""
    d = _dataset(tmp_path)
    saved = dataset_fingerprint(d)
    assert saved["identity"] == "manifest"

    os.remove(os.path.join(d, "manifest.json"))
    with pytest.raises(ValueError, match="no manifest"):
        assert_same_dataset(saved, d)


def test_a_matching_fingerprint_still_verifies_the_bytes(tmp_path):
    """The end-to-end case the fingerprint alone cannot catch: the manifest is
    byte-identical (so the identity matches) but a data file was rewritten in place."""
    d = _dataset(tmp_path)
    saved = dataset_fingerprint(d)

    sweep = os.path.join(d, "lidar", "frame_0000.npz")
    original = open(sweep, "rb").read()
    with open(sweep, "wb") as f:
        f.write(b"Y" * len(original))

    with pytest.raises(ValueError, match="rewritten"):
        assert_same_dataset(saved, d)


def test_an_unknown_identity_kind_is_refused(tmp_path):
    """A typo'd or future identity kind must not quietly fall through to the WEAKEST
    comparison — that is a downgrade wearing a spelling mistake."""
    d = _dataset(tmp_path)
    saved = dataset_fingerprint(d)
    saved["identity"] = "manfest"
    with pytest.raises(ValueError, match="manfest"):
        assert_same_dataset(saved, d)


def test_a_pre_manifest_artefact_compares_by_transforms(tmp_path):
    """An artefact saved before the manifest existed only ever recorded the transforms
    hash — that comparison is the best it can offer, and it must keep working."""
    d = _dataset(tmp_path)
    saved = {"identity": "transforms",
             "transforms_sha256": dataset_fingerprint(d)["transforms_sha256"]}
    assert_same_dataset(saved, d)

    other = _dataset(tmp_path, "b")
    with pytest.raises(ValueError, match="different dataset"):
        assert_same_dataset(saved, other)


def test_an_empty_fingerprint_vouches_for_nothing(tmp_path):
    """A fingerprint recorded against a missing directory has None for every hash.
    A second missing directory produces the same Nones — and two absences must not
    accept each other as the same dataset."""
    d = _dataset(tmp_path)
    empty = {"identity": "transforms", "dataset_dir": "/nowhere",
             "manifest_sha256": None, "transforms_sha256": None}
    with pytest.raises(ValueError, match="empty"):
        assert_same_dataset(empty, d)


def test_a_missing_current_dataset_is_refused(tmp_path):
    d = _dataset(tmp_path)
    saved = dataset_fingerprint(d)
    with pytest.raises(ValueError, match="no dataset at"):
        assert_same_dataset(saved, str(tmp_path / "does_not_exist"))


def test_an_unknown_manifest_version_is_refused(tmp_path):
    """An unrecognised version could mean anything about the entries' semantics —
    verifying against a guessed schema would vouch for what was never checked."""
    d = _dataset(tmp_path)
    path = os.path.join(d, "manifest.json")
    m = json.load(open(path))
    m["version"] = 999
    json.dump(m, open(path, "w"))
    with pytest.raises(ValueError, match="version 999"):
        verify_manifest(d)


def test_a_malformed_raw_tfrecord_record_is_refused(tmp_path):
    """The chain of custody to the raw segment is a name + SHA-256 + size or absent;
    a half-record (a truncated hash, a zero size) vouches for nothing while looking
    like it does."""
    d = _dataset(tmp_path)
    path = os.path.join(d, "manifest.json")
    m = json.load(open(path))
    m["raw_tfrecord"] = {"name": "seg.tfrecord", "sha256": "deadbeef", "bytes": 5}
    json.dump(m, open(path, "w"))
    with pytest.raises(ValueError, match="raw_tfrecord"):
        verify_manifest(d)


def test_a_non_mapping_files_field_is_refused(tmp_path):
    """`files: []` used to die with an AttributeError instead of a verdict."""
    d = _dataset(tmp_path)
    json.dump({"version": 1, "files": []},
              open(os.path.join(d, "manifest.json"), "w"))
    with pytest.raises(ValueError, match="must map"):
        verify_manifest(d)


def test_a_path_escaping_entry_is_refused(tmp_path):
    """A `../` entry would make the verifier hash — and effectively vouch for —
    files that are not the dataset's at all."""
    d = _dataset(tmp_path)
    path = os.path.join(d, "manifest.json")
    m = json.load(open(path))
    m["files"]["../outside.bin"] = {"sha256": "0" * 64, "bytes": 1}
    json.dump(m, open(path, "w"))
    with pytest.raises(ValueError, match="escapes the dataset"):
        verify_manifest(d)


def test_a_symlink_escaping_the_dataset_is_refused(tmp_path):
    """abspath containment passes a symlink that points outside the dataset;
    realpath does not. Hashing the target would vouch for bytes that are not
    the dataset's."""
    d = _dataset(tmp_path)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"foreign bytes")
    os.symlink(outside, os.path.join(d, "lidar", "link.npz"))

    path = os.path.join(d, "manifest.json")
    m = json.load(open(path))
    m["files"]["lidar/link.npz"] = {
        "sha256": hashlib.sha256(b"foreign bytes").hexdigest(), "bytes": 13}
    json.dump(m, open(path, "w"))

    with pytest.raises(ValueError, match="escapes the dataset"):
        verify_manifest(d)


def test_a_directory_where_a_file_should_be_is_refused(tmp_path):
    """`exists` is true for a directory; hashing it leaks IsADirectoryError
    instead of a verdict."""
    d = _dataset(tmp_path)
    path = os.path.join(d, "manifest.json")
    m = json.load(open(path))
    m["files"]["lidar"] = {"sha256": "0" * 64, "bytes": 0}
    json.dump(m, open(path, "w"))

    with pytest.raises(ValueError, match="missing: lidar"):
        verify_manifest(d)


def test_an_empty_manifest_is_refused(tmp_path):
    """'verified: 0 files' must not read as a pass."""
    d = _dataset(tmp_path)
    json.dump({"version": 1, "files": {}},
              open(os.path.join(d, "manifest.json"), "w"))
    with pytest.raises(ValueError, match="lists no files"):
        verify_manifest(d)


def test_untracked_contents_move_the_code_identity(tmp_path):
    """`git diff HEAD` cannot see untracked contents, and the porcelain listing
    names them without reading them — so an untracked module could swap its whole
    implementation without moving the identity. The identity now hashes untracked
    FILE CONTENTS too."""
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()

    def g(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    try:
        g("init")
        g("config", "user.email", "t@t")
        g("config", "user.name", "t")
        (repo / "tracked.py").write_text("x = 1\n")
        g("add", ".")
        g("commit", "-m", "init")
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git unavailable")

    from micro_splatting.data.provenance import git_commit

    (repo / "untracked.py").write_text("IMPL = 'A'\n")
    first = git_commit(str(repo))
    (repo / "untracked.py").write_text("IMPL = 'B'\n")   # same name, new contents
    second = git_commit(str(repo))

    assert first["dirty"] and second["dirty"]
    assert first["commit"] == second["commit"]
    assert first["diff_sha256"] != second["diff_sha256"]


def _tmp_repo(tmp_path, files: dict[str, str]):
    """A committed git repo with the given {relpath: content} files, or None."""
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)

    def g(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    try:
        g("init")
        g("config", "user.email", "t@t")
        g("config", "user.name", "t")
        for rel, content in files.items():
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
        g("add", ".")
        g("commit", "-m", "init")
    except (OSError, subprocess.SubprocessError):
        return None
    return repo


def _nb_json(cell_source: str, output: str, count) -> str:
    return json.dumps({
        "cells": [{"cell_type": "code", "source": [cell_source],
                   "outputs": [{"output_type": "stream", "text": [output]}],
                   "execution_count": count, "metadata": {}}],
        "metadata": {}, "nbformat": 4, "nbformat_minor": 5,
    })


def test_untracked_directory_contents_move_the_code_identity(tmp_path):
    """Porcelain reports an untracked directory as `?? dir/` without descending, so
    a module INSIDE one used to swap its implementation without moving the raw diff
    hash. The identity now walks the directory."""
    repo = _tmp_repo(tmp_path, {"tracked.py": "x = 1\n"})
    if repo is None:
        pytest.skip("git unavailable")

    from micro_splatting.data.provenance import git_commit

    pkg = repo / "pkg"
    pkg.mkdir()
    (pkg / "impl.py").write_text("IMPL = 'A'\n")
    first = git_commit(str(repo))
    (pkg / "impl.py").write_text("IMPL = 'B!'\n")
    second = git_commit(str(repo))

    assert first["commit"] == second["commit"]
    assert first["diff_sha256"] != second["diff_sha256"]


def test_source_snapshot_tracks_cell_sources_not_outputs(tmp_path):
    """The semantic identity: notebook OUTPUTS (what autosave rewrites on every
    render) move nothing; a cell SOURCE or a package source moves it. This is what
    lets the save fail closed on real drift without dying on every autosave."""
    repo = _tmp_repo(tmp_path, {
        "src/mod.py":          "y = 1\n",
        "notebooks/nb.ipynb":  _nb_json("x = 1\n", "out-A", 1),
        "pyproject.toml":      "[project]\nname='t'\n",
    })
    if repo is None:
        pytest.skip("git unavailable")

    from micro_splatting.data.provenance import source_snapshot

    base = source_snapshot(str(repo))
    assert "src/mod.py" in base["files"]
    assert "notebooks/nb.ipynb" in base["files"]

    # Outputs and execution counts churn — the identity must not.
    (repo / "notebooks/nb.ipynb").write_text(_nb_json("x = 1\n", "out-B longer", 7))
    assert source_snapshot(str(repo))["source_sha256"] == base["source_sha256"]

    # A cell-source edit is a code change.
    (repo / "notebooks/nb.ipynb").write_text(_nb_json("x = 22\n", "out-B longer", 7))
    after_cell = source_snapshot(str(repo))
    assert after_cell["source_sha256"] != base["source_sha256"]

    # A package-source edit is a code change, and the map names the file.
    (repo / "src/mod.py").write_text("y = 22\n")
    after_src = source_snapshot(str(repo))
    assert after_src["source_sha256"] != after_cell["source_sha256"]
    assert after_src["files"]["src/mod.py"] != after_cell["files"]["src/mod.py"]


def test_source_change_fails_code_check_and_names_the_file(tmp_path):
    """`assert_code_unchanged` raises on a source change — naming the changed file —
    while an identity with the SAME sources passes silently regardless of the raw
    dirty diff."""
    import warnings

    repo = _tmp_repo(tmp_path, {"src/mod.py": "y = 1\n"})
    if repo is None:
        pytest.skip("git unavailable")

    from micro_splatting.data.provenance import assert_code_unchanged, git_commit

    started = git_commit(str(repo))
    assert started.get("source_sha256")

    # Non-source churn (an untracked artefact) flips the raw diff; still the same code.
    (repo / "scratch.txt").write_text("not source\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_code_unchanged(started, str(repo))

    (repo / "src/mod.py").write_text("y = 2\n")
    with pytest.raises(ValueError, match="src/mod.py"):
        assert_code_unchanged(started, str(repo))


def test_extra_cannot_overwrite_protected_provenance():
    """Free-form metadata must not be able to rewrite the run's testimony."""
    from micro_splatting.data.provenance import run_provenance

    with pytest.raises(ValueError, match="protected"):
        run_provenance(seed=0, extra={"git": {"commit": "0" * 40, "dirty": False}})


def test_run_provenance_copies_the_code_identity():
    """When the run's starting git state is given, it is COPIED — a fresh
    save-time git_commit() would label the artefact with whatever the tree
    happens to be then."""
    from micro_splatting.data.provenance import run_provenance

    started = {"commit": "a" * 40, "dirty": False}
    record = run_provenance(seed=0, code_identity=started)
    assert record["git"] == started

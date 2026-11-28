"""The saved-model contract: a PLY plus the sidecar that makes it interpretable.

A trained model's coordinates live in the local frame the scene was centred on, so
the PLY alone is meaningless — a consumer that ignores the origin places the camera
tens of meters away. Every save therefore writes a ``<model>.json`` beside the
``<model>.ply``, and every consumer (inference notebooks, the scene viewer) must
read it back and pass ``scene_center`` into ``load_waymo_scene``.
"""
from __future__ import annotations

import json
import os

from micro_splatting.data.provenance import run_provenance
from micro_splatting.data.waymo import WaymoScene


def save_gaussians_with_meta(
    gaussians,
    path: str,
    scene: WaymoScene,
    iterations: int,
    test_frame_indices: list[int],
    config=None,
    seed: int | None = None,
    dataset_dir: str | None = None,
    dataset_identity: dict | None = None,
    code_identity: dict | None = None,
    extra: dict | None = None,
) -> None:
    """Save the model PLY plus the sidecar .json describing its local frame.

    ``test_frame_indices`` is required, not optional: which frames were held out is
    part of the model, and a consumer that re-derives the split from the training
    indices is guessing. It has been wrong before — the evaluation notebook inferred
    'the midpoints between training cameras', which is a different protocol from the
    one the training notebook actually used.

    ``config``, ``seed`` and ``dataset_dir`` are how a saved model stops being an
    anonymous point cloud and becomes a result. None of them can be recovered from the PLY,
    and a reported number that cannot name the configuration, the seed and the dataset that
    produced it cannot be defended or reproduced. They are optional only so the 2D demo,
    which has neither a Waymo dataset nor a claim to defend, can still call this.

    The pair is written atomically. Previously the PLY landed first and the sidecar second,
    directly on their final names: an interruption between the two left a NEW model
    described by the PREVIOUS run's metadata — a model that loads, renders, and is wrong.

    gaussians:           GaussianSet3D to save
    path:                destination .ply; the sidecar takes the same stem
    scene:               the pool the model was trained on
    iterations:          how long it was trained, recorded for provenance
    test_frame_indices:  the held-out frames, which the model must never have seen
    config:              the TrainerConfig the run used, or its asdict record
    seed:                the run's seed — it names the view order AND the split's children
    dataset_dir:         the processed dataset consumed
    dataset_identity:    the fingerprint captured when the run's data was VERIFIED and
                         loaded (``trainer.dataset_identity``). When given it is COPIED
                         into the sidecar, and the directory is fully re-verified
                         against it first — a save-time re-scan would fingerprint
                         whatever sits at the path now, and the extractor swaps that
                         path atomically: a model must not be labelled with data it
                         never trained on. Omitted, the sidecar records a scan of
                         ``dataset_dir`` as before (the 2D/demo path).
    code_identity:       the git record captured when the run STARTED
                         (``trainer.code_identity``). Same principle: a save-time
                         `git_commit()` labels the model with whatever the tree is
                         NOW, and a checkout between the last checkpoint and this
                         save once put commit B on a model trained under A. When
                         given, the live tree is checked against it first — a commit
                         change fails this save, exactly as it fails a checkpoint.
    extra:               anything else the run's testimony needs — the init profile
                         (point budget, voxel size), skipped-step count, completion
                         flag. Merged into the provenance record; the protected
                         fields (git, dataset, seed, config, environment) cannot be
                         overwritten through it.

    Returns: None
    """
    seen = set(scene.frame_indices) & set(test_frame_indices)
    if seen:
        raise ValueError(
            f"frames {sorted(seen)} are in BOTH the training pool and the test split — "
            f"a model trained on them cannot be evaluated on them"
        )

    if dataset_identity is not None and dataset_dir:
        # The final artefact of the run: verify=True, so the sidecar's claim rests on
        # bytes re-hashed NOW, not on a fingerprint from hours ago.
        from micro_splatting.data.provenance import assert_same_dataset

        assert_same_dataset(dataset_identity, dataset_dir, verify=True)
    if code_identity is not None:
        # Same policy as the checkpoint's: commit change raises, dirty-diff drift
        # warns — shared helper, so the two saves cannot diverge in strictness.
        from micro_splatting.data.provenance import assert_code_unchanged

        assert_code_unchanged(code_identity)

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)

    meta = {
        "scene_center":       scene.scene_center.tolist(),
        "center_frame":       scene.center_frame,
        "camera":             scene.camera_name,
        "frame_indices":      scene.frame_indices,
        "test_frame_indices": list(test_frame_indices),
        "scene_extent":       scene.scene_extent,
        "render_size":        list(scene.render_size),
        "iterations":         iterations,
        "provenance":         run_provenance(config=config, seed=seed,
                                             dataset_dir=dataset_dir,
                                             dataset_identity=dataset_identity,
                                             code_identity=code_identity,
                                             extra=extra),
    }

    ply_tmp  = path + ".tmp"
    meta_tmp = _meta_path(path) + ".tmp"

    gaussians.save(ply_tmp)
    # The sidecar names the exact PLY it describes. Two files cannot be renamed
    # atomically as a pair — a crash between the two `os.replace` calls below leaves a
    # NEW model beside the OLD metadata, and that pair loads, renders, and is wrong.
    # The hash converts that silent mismatch into a loud one: `load_scene_meta`
    # verifies it and refuses the torn pair.
    from micro_splatting.data.provenance import file_digest
    meta["ply_sha256"] = file_digest(ply_tmp)

    with open(meta_tmp, "w") as f:
        json.dump(meta, f, indent=2)
        f.flush()
        os.fsync(f.fileno())

    # Both files exist and are complete before either takes its final name.
    os.replace(ply_tmp, path)
    os.replace(meta_tmp, _meta_path(path))


def load_scene_meta(model_path: str) -> dict | None:
    """Read the sidecar metadata saved next to a model, verifying it describes THIS model.

    A sidecar written by one save and a PLY written by another can share a directory —
    an interrupted save, a copied file, a manual rename. The pair loads and renders;
    only the numbers are wrong. When the sidecar records the PLY's hash, the pairing is
    checked and a torn pair is refused. Sidecars that predate the hash pass unchecked,
    which is the honest fallback: absence of evidence, not evidence.

    model_path:  the .ply file

    Returns: dict — the sidecar contents, or None when it does not exist
    """
    meta_path = _meta_path(model_path)
    if not os.path.exists(meta_path):
        return None
    with open(meta_path) as f:
        meta = json.load(f)

    expected = meta.get("ply_sha256")
    if expected is not None and os.path.exists(model_path):
        from micro_splatting.data.provenance import file_digest
        actual = file_digest(model_path)
        if actual != expected:
            raise ValueError(
                f"{model_path} is not the model this sidecar describes "
                f"(sha256 {str(actual)[:12]}… vs recorded {expected[:12]}…). "
                f"An interrupted save or a copied file has torn the pair; re-save the "
                f"model rather than trusting metadata about a different one."
            )
    return meta


def _meta_path(model_path: str) -> str:
    """Sidecar path for a model path.

    model_path:  the .ply file

    Returns: str — the same stem with a .json suffix
    """
    root, _ = os.path.splitext(model_path)
    return root + ".json"

"""Checkpoint and resume: making an interrupted run continuable, not merely restartable.

The PLY + sidecar save (`model_store`) is a MODEL. It is what you publish, load into the
viewer, and render from. It is not a run: it carries no Adam moments, no step counter, no
densification statistics and no RNG. "Resuming" from it restarts Adam cold, replays the
schedule from zero and re-draws the same views — a different run wearing the same name.

That distinction did not matter while the runs were minutes long. At the 30 k budget a
run is ~20 hours on MPS, and the question is no longer whether it will be interrupted but
what happens when it is. So the state that makes a run a run is saved here, and it is
saved ATOMICALLY: a checkpoint half-written by a process that died mid-`torch.save` is
worse than no checkpoint, because it is the one you would reach for.

What is deliberately NOT recomputed on resume:

  the optimizer's moments      Adam's exp_avg / exp_avg_sq encode the last ~1/(1-β) steps
                               of gradient history. Restarting them cold makes the first
                               few hundred iterations after a resume behave like the first
                               few hundred of a fresh run.
  the densifier's accumulators the split/clone decision reads the MEAN view-space gradient
                               since the last topology change. Dropped, the next refine
                               fires on a handful of iterations' evidence.
  the view bag                 a resumed run must not replay the views it just trained on.
  the global step              the schedule — LR decay, densify window, SH bands, opacity
                               resets — is a function of it.
"""
from __future__ import annotations

import os
from dataclasses import asdict

import torch

from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.training.config import TrainerConfig
from micro_splatting.training.optimizer import build_3d_optimizer
from micro_splatting.training.splat_trainer import SplatTrainer

# Bumped when the payload's shape changes. A resume that silently ignores a field it does
# not understand is how a "continued" run quietly becomes a different one.
#
# 2: added `split_rng`. A version-1 checkpoint cannot be resumed faithfully — it never
#    recorded the RNG the split draws its children from, so there is no state to restore
#    and no way to reproduce the topology it would have grown. Refusing it is the honest
#    outcome; silently reseeding would produce a run that merely looks continuous.
# 3: added `git` and `dataset` (the fingerprint `resume` checks). Refusing version 2 is
#    correct beyond the schema: every v2 checkpoint predates the extractor's colour-mask
#    fix, i.e. was trained on data whose init colours leaked through the exclusion masks,
#    and continuing one on the fixed dataset is exactly the spliced run the fingerprint
#    exists to prevent — the checkpoint just doesn't carry the evidence to prove it.
# 4: added `environment` (torch version, device, dtype) and the commit/dtype checks in
#    `resume`. The bump also FENCES A SEMANTIC CHANGE with no schema of its own: version-3
#    checkpoints predate the empty-refinement fix (Adam used to step on refinement
#    iterations that selected nothing; the reference never does), so a v3 run continued
#    under this code would change training semantics mid-run — exactly the hybrid the
#    version field exists to refuse.
# 5: added `effective` (the live schedule/loss/densifier values, which `resume` compares
#    against the ones it rebuilds from the config — a run whose policies were mutated
#    after construction is not resumable faithfully and now says so). The bump also
#    fences another semantic change: version-4 checkpoints predate the off-screen
#    visibility fix (Gaussians whose support never touched the canvas used to count as
#    "visible" to the densifier, inflating its gradient denominator and feeding the
#    view-space prune), so a v4 run continued here would densify under different rules.
# 6: the `git` record gained the SEMANTIC source identity (`source_sha256` +
#    `source_files` — package sources and notebook CELL sources, outputs excluded),
#    which is what `resume` now compares instead of the raw dirty-diff hash: a
#    notebook autosave no longer blocks a legitimate resume, and a real source edit
#    is refused instead of warned about. The bump also fences a semantic change:
#    version-5 checkpoints predate the reset-accumulator fix (an opacity reset used
#    to drop the densifier's gradient/visibility statistics, which the reference
#    keeps; any non-densify-aligned reset cadence densified from partial evidence).
CHECKPOINT_VERSION = 6


def save(path: str, trainer: SplatTrainer, provenance: dict | None = None,
         dataset_dir: str | None = None) -> str:
    """Write a resumable checkpoint, atomically.

    The git commit and the dataset fingerprint are recorded WITHOUT being asked: they
    are what `resume` checks before continuing, and a caller who forgets to pass them
    should not thereby produce a checkpoint that skips the check. The caller's
    free-form `provenance` rides alongside.

    path:         destination .pt
    trainer:      the run to snapshot
    provenance:   free-form record of WHAT was being trained — the train/test split,
                  the render size. It is what lets a checkpoint found six months
                  later be identified at all.
    dataset_dir:  the processed dataset the run consumes; defaults to the trainer's
                  bound dataset. The recorded fingerprint is the trainer's IDENTITY —
                  captured when the data was verified and loaded — not a fresh scan:
                  the extractor replaces the live path atomically, so a save-time scan
                  can label a run with data it never trained on. The path is
                  re-scanned only to prove it still IS that dataset; a swap fails the
                  save instead of mislabelling the run.

    Returns: str — the path written
    """
    from micro_splatting.data.provenance import (
        assert_code_unchanged,
        assert_same_dataset,
        dataset_fingerprint,
        git_commit,
    )

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)

    dataset_dir = dataset_dir or getattr(trainer, "dataset_dir", None)
    identity = getattr(trainer, "dataset_identity", None)
    if identity is not None and dataset_dir:
        # verify=False: the identity comparison (manifest hash) is enough to detect a
        # swap, and this runs at every periodic checkpoint; the full byte-level
        # re-verification belongs to resume, evaluation and the final sidecar save.
        assert_same_dataset(identity, dataset_dir, verify=False)
    dataset_record = identity if identity is not None else dataset_fingerprint(dataset_dir)

    # The CODE identity: recorded as it was at CONSTRUCTION, compared against the live
    # tree now — commit change raises, dirty-diff drift warns. One shared policy
    # (`assert_code_unchanged`) with the final sidecar save, so the two cannot drift.
    code_identity = getattr(trainer, "code_identity", None)
    assert_code_unchanged(code_identity)
    git_record = code_identity if code_identity is not None else git_commit()

    # The numeric environment, recorded so `resume` can notice it changed. dtype is the
    # sharp one: a float32 run continued in float64 diverges within one step, silently.
    live_param = next(trainer.model.parameters())
    payload = {
        "version":          CHECKPOINT_VERSION,
        "trainer":          trainer.state_dict(),
        # The CONSTRUCTION-time record, not asdict(trainer.config): the schedule, the
        # densifier, the loss and the optimizer all read their values at construction,
        # so a config mutated afterwards changes nothing that runs — and must change
        # nothing that gets recorded, either.
        "config":           getattr(trainer, "config_record", None)
                            or asdict(trainer.config),
        "spatial_lr_scale": trainer.spatial_lr_scale,
        "scene_extent":     trainer.scene_extent,
        "git":              git_record,
        "dataset":          dataset_record,
        "environment": {
            # str(), because torch.__version__ is a TorchVersion object and the
            # weights_only unpickler in `resume` (rightly) refuses arbitrary classes.
            "torch":  str(torch.__version__),
            "device": live_param.device.type,
            "dtype":  str(live_param.dtype),
        },
        # The values the run is ACTUALLY driven by. The schedule, loss and densifier
        # copy their numbers out of the config at construction, and they are public,
        # mutable objects — so "rebuild from config" only reproduces the run if nobody
        # touched them since. `resume` rebuilds and COMPARES against this record; a
        # mutated policy makes the run non-resumable and now says so instead of
        # silently continuing a different one.
        "effective":        _effective_record(trainer),
        "provenance":       provenance or {},
    }

    # Atomic: a process killed during torch.save leaves a .tmp behind, not a truncated
    # checkpoint that loads far enough to look plausible.
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def _major_minor(version: str) -> str:
    """'2.9.1+cpu' → '2.9' — the granularity at which numeric behaviour tends to move."""
    return ".".join(version.split("+")[0].split(".")[:2])


def _effective_record(trainer) -> dict:
    """The live schedule/loss/densifier values — what the run actually obeys.

    Derivable from the config only while nobody has mutated the policy objects; this
    record is what lets `resume` prove that.
    """
    return {
        "schedule": asdict(trainer.schedule),
        "loss": {
            "lambda_depth":         trainer.loss.lambda_depth,
            "depth_keep_fraction":  trainer.loss.depth_keep_fraction,
            "lambda_alpha_entropy": trainer.loss.lambda_alpha_entropy,
        },
        "densifier": {
            k: getattr(trainer.densifier, k)
            for k in ("densify_size_threshold", "densify_grad_threshold",
                      "prune_opacity_threshold", "max_gaussians",
                      "max_anisotropy_ratio", "view_space_radius_max_px",
                      "world_space_prune_frac", "view_space_prune_from_iter",
                      "world_space_prune_from_iter", "scene_extent")
        },
    }


def resume(path: str, renderer, ctx,
           dataset_dir: str | None = None,
           allow_commit_mismatch: bool = False,
           allow_environment_mismatch: bool = False) -> tuple[SplatTrainer, dict]:
    """Rebuild a trainer that continues the run this checkpoint came from.

    The model is reconstructed from the checkpoint's tensors rather than re-densified
    into shape — the Gaussian count is an output of training, not something a fresh
    `from_point_cloud` could reproduce. The optimizer is then built around THOSE tensors,
    so its saved moments line up.

    path:         the checkpoint
    renderer:     the renderer to bind (cameras are supplied per frame by the caller)
    ctx:          device/dtype context to restore onto. The DTYPE must match the
                  checkpoint's: a float32 run continued in float64 diverges within one
                  step, and nothing downstream would know the run changed precision
                  halfway.
    dataset_dir:  the dataset the resumed run will train on. Fail-closed in every
                  direction: a checkpoint that names its dataset must be given one to
                  check against, a caller that names one must find it in the checkpoint,
                  a manifest identity never downgrades to the transforms hash, and a
                  matching manifest is then verified against the actual bytes on disk.
                  Pass None only when the checkpoint genuinely has no dataset (the 2D
                  demo path).
    allow_commit_mismatch:
                  by default a checkpoint written from OTHER CODE is refused: another
                  commit, or the same commit with a different dirty state or a
                  different uncommitted diff. Training semantics can change between
                  commits (the empty-refinement Adam fix did exactly that), and the
                  finished run's sidecar would name only the final commit, hiding the
                  hybrid. Pass True to accept the splice knowingly.
    allow_environment_mismatch:
                  by default a checkpoint from another dtype, device type or torch
                  major.minor is refused — each changes the numerics without changing
                  anything visible. Pass True to continue anyway, accepting that the
                  run is no longer the bit-identical one the docs promise.

    Returns:
      trainer:     ready to continue at the checkpoint's step
      provenance:  whatever was recorded at save time
    """
    from micro_splatting.data.provenance import (
        assert_same_dataset,
        changed_sources,
        git_commit,
    )

    # weights_only=True: the payload is tensors, primitives and containers by
    # construction, so nothing legitimate needs the pickle machinery — and with it a
    # checkpoint file is data, not code, and can be resumed from a source that is
    # trusted about its numbers without being trusted to execute on this machine.
    payload = torch.load(path, map_location="cpu", weights_only=True)

    version = payload.get("version")
    if version != CHECKPOINT_VERSION:
        raise ValueError(
            f"{path} is checkpoint version {version}, this code writes "
            f"{CHECKPOINT_VERSION}. Refusing to guess: a resume that ignores fields it "
            f"does not understand produces a run that is not the one it claims to be."
        )

    # A version-5 payload always carries every field below — `save` writes them
    # unconditionally, None-valued at worst. A payload MISSING one was truncated or
    # edited, and resuming it would skip exactly the check the field exists for.
    required = ("trainer", "config", "spatial_lr_scale", "scene_extent",
                "git", "dataset", "environment", "effective", "provenance")
    absent = [k for k in required if k not in payload]
    if absent:
        raise ValueError(
            f"{path} is missing the field(s) {absent} — a version-{CHECKPOINT_VERSION} "
            f"checkpoint always carries them. This payload was truncated or edited; "
            f"resuming it would silently skip the checks those fields feed."
        )

    # The config must match TrainerConfig EXACTLY, key for key. TrainerConfig(**cfg)
    # alone rejects unknown keys but silently fills MISSING ones with the dataclass
    # defaults — a checkpoint with `lambda_depth` deleted resumed under 0.01 while
    # claiming the run's 0.321, which is the quietest possible way to change a loss.
    from dataclasses import fields as dc_fields

    expected_keys = {f.name for f in dc_fields(TrainerConfig)}
    got_keys = set(payload["config"])
    if got_keys != expected_keys:
        raise ValueError(
            f"{path}'s config does not match TrainerConfig: missing "
            f"{sorted(expected_keys - got_keys)}, unknown "
            f"{sorted(got_keys - expected_keys)}. A missing field would silently "
            f"resume under the dataclass DEFAULT instead of the run's value."
        )

    # The environment values are load-bearing for the checks below; `save` always
    # writes all three, so an absent one means the record was stripped — and a
    # stripped record would make every comparison silently pass.
    env = payload["environment"] or {}
    lacking = [k for k in ("dtype", "device", "torch") if env.get(k) is None]
    if lacking:
        raise ValueError(
            f"{path}'s environment record lacks {lacking} — a "
            f"version-{CHECKPOINT_VERSION} checkpoint always records them, and "
            f"without them the dtype/device/torch checks would pass vacuously."
        )

    # The code that wrote the checkpoint and the code about to continue it must be the
    # SAME code — same commit, same dirty state, same uncommitted diff. The commit SHA
    # alone let a dirty-tree checkpoint be resumed on a clean tree (or a differently
    # dirty one): different code wearing the same SHA. Comparable only when both sides
    # know their commit — a pip-installed copy outside any repository has nothing to
    # compare, and refusing there would break every legitimate non-repo use for no
    # evidence of a mismatch.
    saved_git   = payload.get("git")
    current_git = git_commit()
    if (not allow_commit_mismatch
            and saved_git is not None and current_git is not None):
        # The commit must match, and so must the SEMANTIC source identity — package
        # sources and notebook cell sources, not outputs. The raw dirty-diff hash is
        # recorded for forensics but deliberately not compared: a notebook autosave
        # changes it on every render, and requiring byte-equality made the innocent
        # case (resume after the producing notebook saved its own outputs) fail
        # exactly like the guilty one. Identities that predate the snapshot fall
        # back to the old byte comparison — they recorded nothing better.
        if saved_git.get("source_sha256") and current_git.get("source_sha256"):
            same_code = (saved_git.get("commit") == current_git.get("commit")
                         and saved_git["source_sha256"] == current_git["source_sha256"])
            detail = ", ".join(changed_sources(saved_git, current_git)[:5]) or "—"
        else:
            same_code = (
                saved_git.get("commit") == current_git.get("commit")
                and bool(saved_git.get("dirty")) == bool(current_git.get("dirty"))
                and saved_git.get("diff_sha256") == current_git.get("diff_sha256")
            )
            detail = "pre-snapshot identity: raw diff compared"
        if not same_code:
            raise ValueError(
                f"{path} was written by different code: commit "
                f"{str(saved_git.get('commit'))[:12]} "
                f"(source={str(saved_git.get('source_sha256'))[:12]}) vs the resuming "
                f"{str(current_git.get('commit'))[:12]} "
                f"(source={str(current_git.get('source_sha256'))[:12]}; "
                f"changed: {detail}). Training semantics can change between commits — "
                f"and between source states — while the finished run's sidecar names "
                f"only the final one: a hybrid run wearing one name. Restore the "
                f"checkpoint's exact code, or pass allow_commit_mismatch=True to "
                f"accept the splice knowingly."
            )

    if not allow_environment_mismatch:
        if env.get("dtype") is not None and env["dtype"] != str(ctx.dtype):
            raise ValueError(
                f"{path} was trained in {env['dtype']}; this context is {ctx.dtype}. "
                f"A run continued at another precision diverges within one step "
                f"(measured 1e-7 parameter drift after a single float64 step on a "
                f"float32 checkpoint) and the drift compounds into different "
                f"split/prune decisions. Resume with the dtype the run was trained in, "
                f"or pass allow_environment_mismatch=True."
            )
        if env.get("device") is not None and env["device"] != ctx.device.type:
            raise ValueError(
                f"{path} was trained on {env['device']}; this context is "
                f"{ctx.device.type}. Different backends round differently, so the "
                f"continued run is not the run the checkpoint holds half of — the "
                f"bit-exact resume this codebase promises is per-device. Resume on "
                f"the device the run was trained on, or pass "
                f"allow_environment_mismatch=True."
            )
        saved_torch = env.get("torch")
        if (saved_torch is not None
                and _major_minor(saved_torch) != _major_minor(str(torch.__version__))):
            raise ValueError(
                f"{path} was written under torch {saved_torch}; this is "
                f"{torch.__version__}. Kernels change numerics between feature "
                f"releases. Match the torch line, or pass "
                f"allow_environment_mismatch=True."
            )

    saved = payload.get("dataset")
    if dataset_dir is not None and saved is None:
        raise ValueError(
            f"{path} records no dataset fingerprint, so nothing ties it to "
            f"{dataset_dir} — it could be continued on ANY data and no check would "
            f"fire. Re-save the checkpoint with dataset_dir, or drop the argument only "
            f"if this genuinely is a dataset-less (2D demo) run."
        )
    if dataset_dir is None and saved is not None:
        raise ValueError(
            f"{path} names its dataset ({saved.get('dataset_dir')!r}) but no "
            f"dataset_dir was given to check it against. Pass the data the checkpoint "
            f"was trained on — resuming unchecked is how two datasets get spliced into "
            f"one run."
        )
    if dataset_dir is not None and saved is not None:
        # Fail-closed: a manifest identity never downgrades to the transforms hash
        # (deleting manifest.json would otherwise WEAKEN the check), and a matching
        # manifest is then verified against the bytes actually on disk — the manifest
        # records what the hashes were at extraction, not what they still are.
        assert_same_dataset(saved, dataset_dir)

    state  = payload["trainer"]
    if "sh_dc" not in state["model"]:
        raise ValueError(
            f"{path} holds a 2D model (no spherical-harmonic parameters), and resume "
            f"rebuilds a GaussianSet3D — it cannot continue a 2D run. The 2D demo "
            f"trains in minutes; rerun it instead of resuming."
        )
    config = TrainerConfig(**payload["config"])

    tensors = {k: v.to(device=ctx.device, dtype=ctx.dtype)
               for k, v in state["model"].items()}
    model = GaussianSet3D(
        means=tensors["means"], scales=tensors["scales"],
        rotations=tensors["rotations"], opacities=tensors["opacities"],
        sh_dc=tensors["sh_dc"], sh_rest=tensors["sh_rest"],
    )

    optimizer = build_3d_optimizer(model, config,
                                   spatial_lr_scale=payload["spatial_lr_scale"])
    trainer = SplatTrainer(
        model, renderer, optimizer,
        scene_extent=payload["scene_extent"],
        spatial_lr_scale=payload["spatial_lr_scale"],
        config=config,
        seed=state["seed"],
    )
    trainer.load_state_dict(state)
    # The dataset this run was verified against survives onto the trainer — path AND
    # identity. The identity restored here is the ORIGINAL run's (save copies it
    # forward), so every later checkpoint keeps labelling the run with the data it
    # actually started on, and a mid-run swap of the live path fails the next save.
    trainer._dataset_dir = dataset_dir
    trainer._dataset_identity = payload.get("dataset")
    # The CODE identity likewise: the fresh trainer captured the CURRENT tree, which
    # the commit check above proved equal to the run's — except outside a repository,
    # where the fresh capture is None and the run's original label would be lost.
    # Under allow_commit_mismatch the current tree is kept on purpose — the caller
    # chose the splice, and future saves must compare against the code that will
    # actually produce them — but the ORIGINAL identity is not discarded: it nests as
    # `resumed_from`, so a twice-spliced run carries its whole lineage and every
    # artefact it saves names the code segments that actually produced it.
    if trainer.code_identity is None:
        trainer._code_identity = payload.get("git")
    elif allow_commit_mismatch and payload.get("git") is not None:
        saved_ident   = payload["git"]
        current_ident = trainer.code_identity
        same = current_ident.get("commit") == saved_ident.get("commit")
        if same and saved_ident.get("source_sha256") and current_ident.get("source_sha256"):
            same = saved_ident["source_sha256"] == current_ident["source_sha256"]
        elif same:
            same = (bool(saved_ident.get("dirty")) == bool(current_ident.get("dirty"))
                    and saved_ident.get("diff_sha256") == current_ident.get("diff_sha256"))
        if not same:
            spliced = dict(current_ident)
            spliced["resumed_from"] = saved_ident
            trainer._code_identity = spliced

    # The rebuilt policies must MATCH the ones the run actually obeyed. Everything
    # above rebuilt schedule/loss/densifier from the config; that reproduces the run
    # only if nobody mutated the live objects after construction — and they are
    # public. The saved effective record is the proof either way.
    if _effective_record(trainer) != payload["effective"]:
        raise ValueError(
            f"{path}'s recorded effective policies differ from the ones rebuilt from "
            f"its config — the run's schedule, loss or densifier was mutated after "
            f"construction, and a resume from the config alone would continue a "
            f"DIFFERENT run. Reproduce the mutation explicitly or retrain."
        )

    return trainer, payload.get("provenance", {})

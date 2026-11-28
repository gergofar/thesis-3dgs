"""The things that decide whether a 20-hour run survives being a 20-hour run.

Every failure here is silent. A schedule that restarts does not raise; it just re-runs
densification. An IID sampler does not raise; it just never shows the model a dozen of
its views. A NaN gradient does not raise; Adam folds it into the moments and the run
keeps going, producing garbage. A checkpoint missing the optimizer does not raise; it
"resumes" into a cold Adam and a replayed view order.

So each is asserted directly, against the property that actually matters.
"""
from __future__ import annotations

import torch

from micro_splatting.data.camera import Camera
from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D
from micro_splatting.render.renderer_3d import Renderer3D
from micro_splatting.training.checkpoint import resume, save
from micro_splatting.training.config import TrainerConfig
from micro_splatting.training.optimizer import build_3d_optimizer
from micro_splatting.training.splat_trainer import SplatTrainer


def _camera(ctx, tz: float = 6.0) -> Camera:
    w2c = torch.eye(4)
    w2c[2, 3] = tz
    return Camera(width=32, height=24, fx=30.0, fy=30.0, cx=16.0, cy=12.0,
                  world_to_camera_matrix=w2c, ctx=ctx)


def _build(ctx, epochs: int = 100, seed: int = 0, n_points: int = 60, **cfg_overrides):
    torch.manual_seed(0)
    model = GaussianSet3D.from_point_cloud(
        torch.randn(n_points, 3) * 0.8, torch.rand(n_points, 3), init_scale=0.3)
    # Schedule/threshold overrides go through the CONFIG, never by mutating the built
    # policies: the checkpoint records the effective values and resume refuses a run
    # whose live objects were mutated past its config — the contract these tests
    # themselves helped motivate.
    cfg = TrainerConfig(max_gaussians=5_000, position_lr_max_steps=epochs,
                        **cfg_overrides)
    renderer = Renderer3D(_camera(ctx), ctx, train_chunk_size=64)
    trainer = SplatTrainer(
        model, renderer, build_3d_optimizer(model, cfg, spatial_lr_scale=2.0),
        scene_extent=2.0, config=cfg, seed=seed,
    )
    return trainer, renderer


def _frames(ctx, n: int = 5):
    torch.manual_seed(1)
    return [(torch.rand(3, 24, 32), _camera(ctx, 5.0 + 0.5 * i)) for i in range(n)]


# ─── The schedule is global, not per-call ───────────────────────────────────

def test_step_counter_continues_across_calls(cpu_ctx):
    trainer, _ = _build(cpu_ctx)
    frames = _frames(cpu_ctx)

    trainer.fit_multiview(frames, epochs=6, log_every=0)
    assert trainer._step == 6

    trainer.fit_multiview(frames, epochs=4, log_every=0)
    assert trainer._step == 10, "the second call restarted the step counter"


def test_densification_fires_on_the_global_step(cpu_ctx):
    """THE regression, and it was only half visible.

    The LR decay and the SH bands already read the global step; densification and the
    opacity resets read the loop's LOCAL epoch. So a second `fit_multiview` call kept
    decaying the learning rate — the thing anyone would check — while restarting the
    densify window from zero, re-running a growth phase the run had already been through
    at a learning rate that said otherwise.

    Densifying every 3 steps over two calls of 4: the global schedule fires at steps 3
    and 6. The local one fires at 3 and 3.
    """
    trainer, _ = _build(cpu_ctx)
    trainer.schedule.densify_every      = 3
    trainer.schedule.densify_from_iter  = 0
    trainer.schedule.densify_until_iter = 10 ** 9
    frames = _frames(cpu_ctx)

    seen: list[int] = []
    real_refine = trainer.densifier.refine
    trainer.densifier.refine = lambda step: (seen.append(step), real_refine(step))[1]

    trainer.fit_multiview(frames, epochs=4, log_every=0)
    trainer.fit_multiview(frames, epochs=4, log_every=0)

    assert seen == [3, 6], f"densification restarted with the call: fired at {seen}"


def test_opacity_resets_fire_on_the_global_step(cpu_ctx):
    trainer, _ = _build(cpu_ctx)
    trainer.schedule.opacity_reset_every = 3
    trainer.schedule.densify_until_iter  = 10 ** 9
    frames = _frames(cpu_ctx)

    seen: list[int] = []
    real_reset = trainer.model.reset_opacities
    trainer.model.reset_opacities = lambda **kw: (seen.append(trainer._step),
                                                  real_reset(**kw))[1]

    trainer.fit_multiview(frames, epochs=4, log_every=0)
    trainer.fit_multiview(frames, epochs=4, log_every=0)

    assert seen == [3, 6], f"the reset cadence restarted with the call: fired at {seen}"


def test_learning_rate_keeps_decaying_across_calls(cpu_ctx):
    """This one always passed — the LR was already global. It is here to keep it that
    way, and to mark the half of the schedule that was never broken."""
    trainer, _ = _build(cpu_ctx, epochs=50)
    frames = _frames(cpu_ctx)

    trainer.fit_multiview(frames, epochs=10, log_every=0)
    first = trainer.history["lr_pos"][-1]
    trainer.fit_multiview(frames, epochs=10, log_every=0)

    assert trainer.history["lr_pos"][-1] < first, "the LR schedule restarted"


# ─── The view sampler is a shuffled bag ─────────────────────────────────────

def test_every_view_is_seen_once_per_pass(cpu_ctx):
    """The reference visits each view once per epoch, in a random permutation. IID draws
    left 12 of 41 cameras entirely unseen in a 41-draw pass — the model over-fits a
    subset while the rest arrives late, which is the coverage problem the pool exists to
    avoid."""
    trainer, _ = _build(cpu_ctx)
    n = 7

    drawn = [trainer._next_view(n) for _ in range(n)]

    assert sorted(drawn) == list(range(n)), f"a pass missed some views: {sorted(drawn)}"


def test_the_bag_refills_and_reshuffles(cpu_ctx):
    trainer, _ = _build(cpu_ctx)
    n = 6

    first  = [trainer._next_view(n) for _ in range(n)]
    second = [trainer._next_view(n) for _ in range(n)]

    assert sorted(second) == list(range(n)), "the second pass is not a permutation"
    assert first != second, "the bag is refilling in the same order every time"


def test_the_bag_resets_when_the_pool_changes_size(cpu_ctx):
    """A leftover index from a larger pool would be an out-of-range frame."""
    trainer, _ = _build(cpu_ctx)

    trainer._next_view(10)
    drawn = [trainer._next_view(3) for _ in range(3)]

    assert sorted(drawn) == [0, 1, 2]


# ─── NaN and Inf are not stepped on ─────────────────────────────────────────

def test_a_nonfinite_gradient_does_not_reach_adam(cpu_ctx):
    """A NaN gradient stepped into Adam poisons `exp_avg` / `exp_avg_sq` permanently:
    every subsequent step of that parameter is NaN, the loss becomes NaN, and the run
    keeps going for hours producing nothing. One skipped iteration is survivable; the
    moment estimates are not."""
    trainer, _ = _build(cpu_ctx)
    frames = _frames(cpu_ctx, n=1)

    trainer.fit_multiview(frames, epochs=2, log_every=0)   # warm Adam's moments up
    before = trainer.model.means.detach().clone()

    # Poison the gradient the way an exp() overflow would.
    real_backward = torch.Tensor.backward

    def poisoned(self, *a, **kw):
        real_backward(self, *a, **kw)
        trainer.model.means.grad[0, 0] = float("nan")

    torch.Tensor.backward = poisoned
    try:
        trainer.train_step(frames[0][0])
    finally:
        torch.Tensor.backward = real_backward

    assert trainer.skipped_steps == 1, "the poisoned step was taken"
    assert torch.equal(trainer.model.means, before), "parameters moved on a NaN gradient"
    assert torch.isfinite(trainer.model.means).all()

    # And Adam's state is still clean, so training continues normally.
    trainer.fit_multiview(frames, epochs=2, log_every=0)
    assert torch.isfinite(trainer.model.means).all()
    for st in trainer.optimizer.state.values():
        assert torch.isfinite(st["exp_avg"]).all(), "Adam's moments were poisoned"
        assert torch.isfinite(st["exp_avg_sq"]).all()


def test_the_step_counter_advances_even_when_a_step_is_skipped(cpu_ctx):
    """The schedule is a function of the step, and a skipped iteration is still an
    iteration. Stalling the counter would stretch every phase by the number of bad
    steps."""
    trainer, _ = _build(cpu_ctx)
    frames = _frames(cpu_ctx, n=1)

    real_backward = torch.Tensor.backward

    def poisoned(self, *a, **kw):
        real_backward(self, *a, **kw)
        trainer.model.opacities.grad[:] = float("inf")

    torch.Tensor.backward = poisoned
    try:
        trainer.train_step(frames[0][0])
    finally:
        torch.Tensor.backward = real_backward

    assert trainer._step == 1
    assert trainer.skipped_steps == 1


# ─── Half precision is refused, not "supported" ─────────────────────────────

def test_float16_is_refused_at_construction(cpu_ctx):
    """In fp16 Adam's eps (1e-15) underflows to zero and the entropy's log(1 - a) hits
    log(0). Neither raises — they produce NaNs thousands of iterations in, when it looks
    like a mysterious divergence rather than a dtype mistake."""
    torch.manual_seed(0)
    model = GaussianSet3D.from_point_cloud(torch.randn(20, 3), init_scale=0.3).half()
    cfg = TrainerConfig()

    try:
        opt = build_3d_optimizer(model, cfg, spatial_lr_scale=1.0)
        raised = False
        try:
            SplatTrainer(model, Renderer3D(_camera(cpu_ctx), cpu_ctx), opt, config=cfg)
        except TypeError as e:
            raised = "float32" in str(e)
    except Exception:
        raised = False

    assert raised, "a half-precision model was accepted"


# ─── Checkpoint / resume ────────────────────────────────────────────────────

def test_resume_continues_the_same_run(cpu_ctx, tmp_path):
    """The property that matters: training 6 + 6 across a checkpoint must land exactly
    where 12 straight through would. Anything left out of the checkpoint — Adam's
    moments, the step, the RNG, the view bag, the densifier's accumulators — shows up
    here as a divergence."""
    frames = _frames(cpu_ctx)

    straight, _ = _build(cpu_ctx)
    straight.fit_multiview(frames, epochs=12, log_every=0)

    split, renderer = _build(cpu_ctx)
    split.fit_multiview(frames, epochs=6, log_every=0)
    path = save(str(tmp_path / "run.pt"), split, provenance={"note": "halfway"})

    resumed, prov = resume(path, renderer, cpu_ctx)
    assert prov["note"] == "halfway"
    assert resumed._step == 6

    resumed.fit_multiview(frames, epochs=6, log_every=0)

    assert resumed._step == straight._step
    assert resumed.model.num_gaussians == straight.model.num_gaussians
    assert torch.allclose(resumed.model.means, straight.model.means, atol=1e-6), \
        "the resumed run diverged from the uninterrupted one"
    assert torch.allclose(resumed.model.opacities, straight.model.opacities, atol=1e-6)


def test_resume_across_a_schedule_event_is_still_the_same_run(cpu_ctx, tmp_path):
    """The subtle half of the global-step fix, and the one that only showed up on real
    data.

    Densification and the opacity reset are skipped on the run's LAST iteration — their
    result would never be trained on. When "last" meant "last of THIS CALL", checkpointing
    exactly at a step where a reset was due DROPPED that reset: the call ended there, the
    run resumed, and it had quietly skipped a schedule event. The resumed run then
    diverged from the same run trained straight through — on a device that is otherwise
    bit-deterministic.

    So the split here lands exactly on a reset step. There is nothing to announce any
    more — the final-iteration special case is gone, so the boundary cannot swallow the
    event no matter what the caller passes.
    """
    frames = _frames(cpu_ctx)

    def make():
        return _build(cpu_ctx, opacity_reset_every=4, densify_until_iter=10 ** 9)

    straight, _ = make()
    straight.fit_multiview(frames, epochs=8, log_every=0)

    split, renderer = make()
    split.fit_multiview(frames, epochs=4, log_every=0)   # cut ON the reset
    path = save(str(tmp_path / "run.pt"), split)

    # No re-application of any override: the schedule lives in the CONFIG, so the
    # resumed run rebuilds it — which is exactly what makes it the same run.
    resumed, _ = resume(path, renderer, cpu_ctx)
    resumed.fit_multiview(frames, epochs=4, log_every=0)

    assert torch.allclose(resumed.model.opacities, straight.model.opacities, atol=1e-6), \
        "the checkpoint boundary swallowed an opacity reset"
    assert torch.allclose(resumed.model.means, straight.model.means, atol=1e-6)


def test_resume_reproduces_the_stochastic_split(cpu_ctx, tmp_path):
    """A split draws its children from the parent Gaussian — densification is RANDOM.

    That randomness used to come from the global torch RNG, which no checkpoint saves. A
    resumed run therefore drew different children from the run it claimed to continue: same
    Gaussian COUNT, different Gaussians (measured: 0.84 m maximum mean displacement), on a
    device that is otherwise bit-deterministic. `seed` did not reproduce a run either, for
    the same reason — it only ever seeded the view sampler.

    The other resume tests could not see this: they run 12 iterations while densification
    starts at 500, so they never split at all. This one forces splits inside the window and
    asserts they happened before asserting they match.
    """
    frames = _frames(cpu_ctx)

    def make():
        # Densify early, often, and unconditionally: this test is about the split's
        # randomness, not about which Gaussians earn one. All of it goes through the
        # CONFIG, so the resumed run rebuilds the identical policies.
        return _build(cpu_ctx,
                      densify_from_iter=0, densify_every=3,
                      densify_until_iter=10 ** 9, opacity_reset_every=0,
                      densify_grad_threshold=0.0)

    straight, _ = make()
    n_start = straight.model.num_gaussians
    straight.fit_multiview(frames, epochs=12, log_every=0)

    assert straight.model.num_gaussians > n_start, (
        "no densification happened, so this test proves nothing — it is the flaw it was "
        "written to fix"
    )

    split, renderer = make()
    split.fit_multiview(frames, epochs=6, log_every=0)
    path = save(str(tmp_path / "run.pt"), split)

    resumed, _ = resume(path, renderer, cpu_ctx)
    resumed.fit_multiview(frames, epochs=6, log_every=0)

    assert resumed.model.num_gaussians == straight.model.num_gaussians
    assert torch.allclose(resumed.model.means, straight.model.means, atol=1e-6), (
        "the resumed run grew DIFFERENT Gaussians — the split's RNG is not in the "
        "checkpoint"
    )
    assert torch.allclose(resumed.model.scales, straight.model.scales, atol=1e-6)


def test_seed_reproduces_the_split(cpu_ctx):
    """Two fresh runs at the same seed must grow the same Gaussians, not just see the same
    views. Before the split had its own seeded generator, this was false."""
    frames = _frames(cpu_ctx)

    def run(seed: int):
        trainer, _ = _build(cpu_ctx, seed=seed)
        trainer.schedule.densify_from_iter     = 0
        trainer.schedule.densify_every         = 3
        trainer.schedule.densify_until_iter    = 10 ** 9
        trainer.densifier.densify_grad_threshold = 0.0
        trainer.fit_multiview(frames, epochs=9, log_every=0)
        return trainer.model

    a, b = run(0), run(0)
    assert a.num_gaussians == b.num_gaussians
    assert torch.allclose(a.means, b.means, atol=1e-6), \
        "the same seed produced a different scene"


def test_resume_restores_adams_moments(cpu_ctx, tmp_path):
    """The single most valuable thing in the checkpoint, and the one a PLY does not have.
    Cold moments make the hundred iterations after a resume behave like the first hundred
    of a fresh run."""
    frames = _frames(cpu_ctx)
    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(frames, epochs=5, log_every=0)

    before = {id(p): trainer.optimizer.state[p]["exp_avg"].clone()
              for g in trainer.optimizer.param_groups for p in g["params"]}
    assert any(v.abs().sum() > 0 for v in before.values()), "Adam has no state to restore"

    path = save(str(tmp_path / "run.pt"), trainer)
    resumed, _ = resume(path, renderer, cpu_ctx)

    restored = [resumed.optimizer.state[p]["exp_avg"]
                for g in resumed.optimizer.param_groups for p in g["params"]]
    assert all(torch.isfinite(t).all() for t in restored)
    assert any(t.abs().sum() > 0 for t in restored), "Adam's moments came back empty"


def test_resume_does_not_replay_the_view_order(cpu_ctx, tmp_path):
    """A resumed run that reseeds from scratch trains on the views it just finished."""
    trainer, renderer = _build(cpu_ctx)
    n = 5
    first_pass = [trainer._next_view(n) for _ in range(3)]

    path = save(str(tmp_path / "run.pt"), trainer)
    resumed, _ = resume(path, renderer, cpu_ctx)

    rest = [resumed._next_view(n) for _ in range(2)]

    assert set(first_pass) & set(rest) == set(), "the resumed run replayed views"
    assert sorted(first_pass + rest) == list(range(n))


def test_resume_restores_the_densifier_statistics(cpu_ctx, tmp_path):
    """`refine` splits and clones on the MEAN view-space gradient since the last topology
    change. Dropped, the next refine fires on a few fresh iterations' evidence — a
    different decision from the one the run was about to make."""
    frames = _frames(cpu_ctx)
    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(frames, epochs=5, log_every=0)

    assert trainer.densifier._grad_accum is not None, "nothing accumulated to test"
    expected = trainer.densifier._grad_accum.clone()

    path = save(str(tmp_path / "run.pt"), trainer)
    resumed, _ = resume(path, renderer, cpu_ctx)

    assert resumed.densifier._grad_accum is not None, "the accumulators were dropped"
    assert torch.allclose(resumed.densifier._grad_accum, expected)


def test_checkpoint_write_is_atomic(cpu_ctx, tmp_path):
    """A checkpoint half-written by a process that died mid-save is worse than none: it
    is the one you would reach for."""
    trainer, _ = _build(cpu_ctx)
    save(str(tmp_path / "nested" / "run.pt"), trainer)

    assert not (tmp_path / "nested" / "run.pt.tmp").exists()
    assert (tmp_path / "nested" / "run.pt").exists()


def test_fit_multiview_checkpoints_periodically_and_at_the_end(cpu_ctx, tmp_path):
    """The checkpoint has to be written BY the run, not by a caller who remembers to. A
    20-hour run whose safety net depends on notebook boilerplate does not have one."""
    frames = _frames(cpu_ctx)
    trainer, renderer = _build(cpu_ctx)
    path = str(tmp_path / "run.pt")

    trainer.fit_multiview(frames, epochs=5, log_every=0,
                          checkpoint_path=path, checkpoint_every=2,
                          provenance={"split": "test"})

    resumed, prov = resume(path, renderer, cpu_ctx)
    assert resumed._step == 5, "the final checkpoint was not written"
    assert prov["split"] == "test"


def test_checkpoint_every_without_a_path_is_refused(cpu_ctx):
    """Silently not checkpointing is the failure this whole module exists to prevent."""
    import pytest

    trainer, _ = _build(cpu_ctx)
    with pytest.raises(ValueError, match="checkpoint_path"):
        trainer.fit_multiview(_frames(cpu_ctx), epochs=1, checkpoint_every=1)


def test_a_checkpoint_from_another_version_is_refused(cpu_ctx, tmp_path):
    """Silently ignoring a field it does not understand is how a "continued" run quietly
    becomes a different one."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    path = str(tmp_path / "run.pt")
    save(path, trainer)

    payload = torch.load(path, weights_only=False)
    payload["version"] = 999
    torch.save(payload, path)

    with pytest.raises(ValueError, match="checkpoint version"):
        resume(path, renderer, cpu_ctx)


# ─── Provenance is checked, not decorative ──────────────────────────────────

def _fake_dataset(root, tag: str) -> str:
    """A minimal dataset directory with a manifest, distinguishable by `tag`."""
    import hashlib
    import json
    d = root / f"processed_{tag}"
    d.mkdir()
    (d / "transforms.json").write_text(json.dumps({"camera_model": "PINHOLE_ROLLING_SHUTTER",
                                                   "segment": tag}))
    payload = (d / "transforms.json").read_bytes()
    (d / "manifest.json").write_text(json.dumps({
        "version": 1, "segment": tag,
        "files": {"transforms.json": {"sha256": hashlib.sha256(payload).hexdigest(),
                                      "bytes": len(payload)}},
    }))
    return str(d)


def test_resume_refuses_a_different_dataset(cpu_ctx, tmp_path):
    """A checkpoint continued on re-extracted data is a run whose two halves saw
    different worlds — different masks, different colours — and nothing downstream can
    tell. The fingerprint (the extractor's manifest hashes every byte) turns that
    silent splice into a refusal."""
    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=2, log_every=0)

    data_a = _fake_dataset(tmp_path, "a")
    data_b = _fake_dataset(tmp_path, "b")

    path = save(str(tmp_path / "run.pt"), trainer, dataset_dir=data_a)

    # Same data: resumes.
    resumed, _ = resume(path, renderer, cpu_ctx, dataset_dir=data_a)
    assert resumed._step == 2

    # Different data: refused, loudly.
    import pytest
    with pytest.raises(ValueError, match="different dataset"):
        resume(path, renderer, cpu_ctx, dataset_dir=data_b)


def test_resume_refuses_a_dataset_modified_after_extraction(cpu_ctx, tmp_path):
    """The fingerprint hashes the MANIFEST, so a file rewritten in place — manifest
    untouched — still fingerprints as the same dataset. Resume must catch it anyway:
    after the identity matches, every listed file is re-hashed against the manifest."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=2, log_every=0)

    data = _fake_dataset(tmp_path, "a")
    path = save(str(tmp_path / "run.pt"), trainer, dataset_dir=data)

    tf = tmp_path / "processed_a" / "transforms.json"
    tf.write_text("X" * len(tf.read_text()))     # same size, different bytes

    with pytest.raises(ValueError, match="rewritten"):
        resume(path, renderer, cpu_ctx, dataset_dir=data)


def test_resume_never_downgrades_to_the_transforms_hash(cpu_ctx, tmp_path):
    """A checkpoint that identified its data by the manifest must not be resumable on
    the strength of transforms.json alone. Deleting the manifest used to do exactly
    that: the comparison quietly fell back to the index hash, which a re-extraction
    can leave untouched while changing every image and sweep."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=2, log_every=0)

    data = _fake_dataset(tmp_path, "a")
    path = save(str(tmp_path / "run.pt"), trainer, dataset_dir=data)

    (tmp_path / "processed_a" / "manifest.json").unlink()

    with pytest.raises(ValueError, match="no manifest"):
        resume(path, renderer, cpu_ctx, dataset_dir=data)


def test_resume_refuses_a_commit_mismatch(cpu_ctx, tmp_path):
    """Training semantics can change between commits (the empty-refinement Adam fix
    did exactly that), and a run whose halves ran different code is a hybrid whose
    sidecar names only the final commit. Refused by default; the override exists so
    the splice can be accepted KNOWINGLY, never silently."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=2, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    payload = torch.load(path, weights_only=False)
    payload["git"] = {"commit": "0" * 40, "dirty": False}
    torch.save(payload, path)

    with pytest.raises(ValueError, match="commit"):
        resume(path, renderer, cpu_ctx)

    resumed, _ = resume(path, renderer, cpu_ctx, allow_commit_mismatch=True)
    assert resumed._step == 2


def test_resume_refuses_a_dtype_change(cpu_ctx, tmp_path):
    """A float32 run continued in float64 diverges within one step — measured 1e-7
    parameter drift after a single step, and drift compounds into different
    split/prune decisions. The precision of a run is part of the run."""
    import pytest

    from micro_splatting.utils.device_context import DeviceContext

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=2, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    ctx64 = DeviceContext(device=torch.device("cpu"), dtype=torch.float64)
    with pytest.raises(ValueError, match="float32"):
        resume(path, renderer, ctx64)


def test_resume_refuses_a_fingerprintless_checkpoint_given_data(cpu_ctx, tmp_path):
    """A checkpoint that never named its data cannot be checked against any — and
    accepting it silently is how it gets continued on the wrong dataset. The caller
    who has data to name must use a checkpoint that names it too."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=2, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)          # no dataset_dir

    data = _fake_dataset(tmp_path, "a")
    with pytest.raises(ValueError, match="no dataset fingerprint"):
        resume(path, renderer, cpu_ctx, dataset_dir=data)


def test_resume_refuses_unchecked_data_when_the_checkpoint_names_it(cpu_ctx, tmp_path):
    """The symmetric hole: a checkpoint that names its dataset must be given one to
    check against. Omitting dataset_dir used to skip the check entirely."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=2, log_every=0)
    data = _fake_dataset(tmp_path, "a")
    path = save(str(tmp_path / "run.pt"), trainer, dataset_dir=data)

    with pytest.raises(ValueError, match="names its dataset"):
        resume(path, renderer, cpu_ctx)


def test_a_resumed_trainer_remembers_its_dataset(cpu_ctx, tmp_path):
    """The dataset the resume was verified against must survive onto the trainer:
    a later save_checkpoint() with no dataset argument used to write a checkpoint
    that no longer named its data, quietly shedding the very fingerprint the resume
    had just enforced."""
    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=2, log_every=0)
    data = _fake_dataset(tmp_path, "a")
    path = save(str(tmp_path / "run.pt"), trainer, dataset_dir=data)

    resumed, _ = resume(path, renderer, cpu_ctx, dataset_dir=data)
    assert resumed.dataset_dir == data

    second = resumed.save_checkpoint(str(tmp_path / "run2.pt"))
    payload = torch.load(second, weights_only=False)
    assert payload["dataset"] is not None
    assert payload["dataset"]["manifest_sha256"] is not None


def test_fit_multiview_remembers_its_dataset(cpu_ctx, tmp_path):
    trainer, _ = _build(cpu_ctx)
    data = _fake_dataset(tmp_path, "a")
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0, dataset_dir=data)
    assert trainer.dataset_dir == data
    assert trainer.dataset_identity is not None     # bound, not just remembered


# ─── The run's identity is captured once, and every save copies it ──────────

def _swap_dataset_contents(data_dir: str, tag: str) -> None:
    """Replace the dataset at `data_dir` with different, internally-valid content —
    exactly what the extractor's transactional swap does to the live path."""
    import hashlib
    import json
    import os

    tf = os.path.join(data_dir, "transforms.json")
    with open(tf, "w") as f:
        json.dump({"camera_model": "PINHOLE_ROLLING_SHUTTER", "segment": tag}, f)
    with open(tf, "rb") as f:
        payload = f.read()
    with open(os.path.join(data_dir, "manifest.json"), "w") as f:
        json.dump({"version": 1, "segment": tag,
                   "files": {"transforms.json": {
                       "sha256": hashlib.sha256(payload).hexdigest(),
                       "bytes": len(payload)}}}, f)


def test_a_mid_run_dataset_swap_fails_the_save(cpu_ctx, tmp_path):
    """The run's identity is the dataset it LOADED, not whatever sits at the path at
    save time — the extractor replaces the live path atomically, and a save-time scan
    once labelled a run with data it never trained on. With the identity pinned at
    bind time, the swap fails the save instead of being written into history."""
    import pytest

    trainer, _ = _build(cpu_ctx)
    data = _fake_dataset(tmp_path, "a")
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0, dataset_dir=data)

    _swap_dataset_contents(data, "b")     # same path, different (valid) dataset

    with pytest.raises(ValueError, match="different dataset"):
        trainer.save_checkpoint(str(tmp_path / "run.pt"))


def test_a_checkpoint_copies_the_run_identity(cpu_ctx, tmp_path):
    """The payload's dataset record is the BOUND identity, byte for byte — and it gets
    there even when the caller gives `save` no dataset argument at all: the trainer's
    binding, not the call site, names the run's data."""
    trainer, _ = _build(cpu_ctx)
    data = _fake_dataset(tmp_path, "a")
    trainer.bind_dataset(data)

    path = save(str(tmp_path / "run.pt"), trainer)      # no dataset_dir argument
    payload = torch.load(path, weights_only=False)
    assert payload["dataset"] == trainer.dataset_identity


def test_resume_restores_the_run_identity(cpu_ctx, tmp_path):
    trainer, renderer = _build(cpu_ctx)
    data = _fake_dataset(tmp_path, "a")
    trainer.fit_multiview(_frames(cpu_ctx), epochs=2, log_every=0, dataset_dir=data)
    path = save(str(tmp_path / "run.pt"), trainer)

    resumed, _ = resume(path, renderer, cpu_ctx, dataset_dir=data)
    assert resumed.dataset_identity == trainer.dataset_identity


def test_fit_refuses_to_rebind_to_another_dataset(cpu_ctx, tmp_path):
    """A trainer bound to one dataset must not quietly accept another — that is two
    datasets spliced into one run, the exact thing the identity exists to prevent."""
    import pytest

    trainer, _ = _build(cpu_ctx)
    a = _fake_dataset(tmp_path, "a")
    b = _fake_dataset(tmp_path, "b")
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0, dataset_dir=a)

    with pytest.raises(ValueError, match="bound to"):
        trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0, dataset_dir=b)


def test_identity_fields_are_read_only(cpu_ctx, tmp_path):
    """The identities are the run's testimony: what the checkpoint and the sidecar
    will swear to. Assignable attributes let any stray line rewrite them; the
    properties refuse, and the getters return copies so mutation cannot reach the
    originals either."""
    import pytest

    trainer, _ = _build(cpu_ctx)
    for field in ("dataset_dir", "dataset_identity", "code_identity"):
        with pytest.raises(AttributeError):
            setattr(trainer, field, {"identity": "manifest"})

    data = _fake_dataset(tmp_path, "a")
    trainer.bind_dataset(data)
    grabbed = trainer.dataset_identity
    grabbed["manifest_sha256"] = "0" * 64        # mutate the copy...
    assert trainer.dataset_identity["manifest_sha256"] != "0" * 64   # ...not the run


def test_binding_after_unbound_steps_is_refused(cpu_ctx, tmp_path):
    """Steps trained without a dataset identity cannot acquire one after the fact —
    a checkpoint of such a run could otherwise be 'bound' to any dataset later,
    hiding what the early steps actually consumed."""
    import pytest

    trainer, _ = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)   # unbound step

    data = _fake_dataset(tmp_path, "a")
    with pytest.raises(ValueError, match="launder"):
        trainer.bind_dataset(data)


def test_a_dirty_state_flip_is_refused(cpu_ctx, tmp_path):
    """The commit SHA alone is not the code: a checkpoint written from a dirty tree
    and resumed on a clean one (or vice versa) at the SAME commit ran different code.
    This payload carries NO semantic source hash — it pins the PRE-SNAPSHOT fallback,
    where the dirty flag and the raw diff hash are all a comparison can stand on."""
    import pytest

    from micro_splatting.data.provenance import git_commit

    current = git_commit()
    if current is None:
        pytest.skip("not inside a git repository")

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    payload = torch.load(path, weights_only=False)
    payload["git"] = {"commit": current["commit"], "dirty": not current["dirty"],
                      "diff_sha256": None if current["dirty"] else "f" * 64}
    torch.save(payload, path)

    with pytest.raises(ValueError, match="different code"):
        resume(path, renderer, cpu_ctx)


def test_resume_refuses_a_device_change(cpu_ctx, tmp_path):
    """Different backends round differently; the bit-exact resume this codebase
    promises is per-device. Refused by default, override for a knowing continuation."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    payload = torch.load(path, weights_only=False)
    payload["environment"]["device"] = "cuda"
    torch.save(payload, path)

    with pytest.raises(ValueError, match="cuda"):
        resume(path, renderer, cpu_ctx)

    resumed, _ = resume(path, renderer, cpu_ctx, allow_environment_mismatch=True)
    assert resumed._step == 1


def test_resume_refuses_a_torch_version_change(cpu_ctx, tmp_path):
    """Kernels change numerics between feature releases; a run continued under
    another torch line is not the run the checkpoint holds half of."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    payload = torch.load(path, weights_only=False)
    payload["environment"]["torch"] = "0.1.0"
    torch.save(payload, path)

    with pytest.raises(ValueError, match="0.1.0"):
        resume(path, renderer, cpu_ctx)


def test_a_degenerate_scene_extent_is_refused(cpu_ctx):
    """A one-camera pool has extent 0, and 0 does not fail — it multiplies both LR
    endpoints, freezing the means and turning the decay ratio into 0/0 = NaN. The
    trainer refuses at construction and names the extent_over='trajectory' fallback."""
    import pytest

    torch.manual_seed(0)
    model = GaussianSet3D.from_point_cloud(torch.randn(10, 3), init_scale=0.3)
    cfg = TrainerConfig(max_gaussians=100, position_lr_max_steps=10)

    with pytest.raises(ValueError, match="spatial_lr_scale"):
        SplatTrainer(
            model, Renderer3D(_camera(cpu_ctx), cpu_ctx, train_chunk_size=64),
            build_3d_optimizer(model, cfg, spatial_lr_scale=1.0),
            scene_extent=0.0, config=cfg, seed=0,
        )


# ─── The code identity is fixed at construction, and every save copies it ───

def test_a_checkpoint_copies_the_code_identity(cpu_ctx, tmp_path):
    """The payload's git record is the state the run STARTED in, not whatever the
    tree is at save time — the working tree is as much a moving target as the
    dataset path, especially under a notebook's %autoreload."""
    import pytest

    trainer, _ = _build(cpu_ctx)
    if trainer.code_identity is None:
        pytest.skip("not inside a git repository")

    path = save(str(tmp_path / "run.pt"), trainer)
    payload = torch.load(path, weights_only=False)
    assert payload["git"] == trainer.code_identity


def test_a_mid_run_commit_change_fails_the_save(cpu_ctx, tmp_path):
    """A checkout mid-run is never innocent: under %autoreload it is two
    implementations sharing one run. The save refuses rather than labels."""
    import pytest

    from micro_splatting.data.provenance import git_commit

    if git_commit() is None:
        pytest.skip("not inside a git repository")

    trainer, _ = _build(cpu_ctx)
    trainer._code_identity = {"commit": "0" * 40, "dirty": False}

    with pytest.raises(ValueError, match="changed mid-run"):
        save(str(tmp_path / "run.pt"), trainer)


def test_a_mid_run_output_only_drift_saves_silently(cpu_ctx, tmp_path):
    """A changed RAW diff at the same commit and the same SOURCES is notebook
    outputs or docs — not a code-identity change. The old policy warned on every
    notebook autosave, which is also why it could never afford to fail closed;
    the semantic snapshot keeps this case silent and lets a real source change
    raise (next test). The checkpoint keeps recording the run's STARTING state."""
    import warnings

    import pytest

    from micro_splatting.data.provenance import git_commit

    current = git_commit()
    if current is None or not current.get("source_sha256"):
        pytest.skip("not inside a git repository")

    trainer, _ = _build(cpu_ctx)
    started = dict(current)
    started["dirty"] = not current["dirty"]
    started["diff_sha256"] = "a" * 64 if not current["dirty"] else None
    trainer._code_identity = started

    with warnings.catch_warnings():
        warnings.simplefilter("error")        # any warning fails the test
        path = save(str(tmp_path / "run.pt"), trainer)
    payload = torch.load(path, weights_only=False)
    assert payload["git"] == started          # the START state, not the drifted one


def test_a_mid_run_source_change_fails_the_save(cpu_ctx, tmp_path):
    """A changed SOURCE at the same commit is a different implementation wearing
    the run's name (under %autoreload it is literally what executes next). The
    save refuses, naming the changed files — this used to be the same warning an
    innocent notebook autosave produced."""
    import pytest

    from micro_splatting.data.provenance import git_commit

    current = git_commit()
    if current is None or not current.get("source_sha256"):
        pytest.skip("not inside a git repository")

    trainer, _ = _build(cpu_ctx)
    started = dict(current)
    started["source_sha256"] = "b" * 64
    files = dict(started.get("source_files") or {})
    files["libs/x/src/edited_mid_run.py"] = "c" * 64
    started["source_files"] = files
    trainer._code_identity = started

    with pytest.raises(ValueError, match="edited_mid_run"):
        save(str(tmp_path / "run.pt"), trainer)


def test_resume_ignores_output_only_drift(cpu_ctx, tmp_path):
    """A notebook autosave between the save and the resume changes the raw diff
    hash but not one executable line; refusing there blocked the run's own
    legitimate continuation — which is exactly what the pre-snapshot byte
    comparison did."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    payload = torch.load(path, weights_only=False)
    if not (payload.get("git") or {}).get("source_sha256"):
        pytest.skip("not inside a git repository")
    payload["git"]["dirty"] = not payload["git"]["dirty"]
    payload["git"]["diff_sha256"] = "e" * 64
    torch.save(payload, path)

    resume(path, renderer, cpu_ctx)           # must not raise


def test_resume_refuses_a_source_change(cpu_ctx, tmp_path):
    """Same commit, different sources: the remaining iterations would execute code
    the finished part never ran. Refused, not warned."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    payload = torch.load(path, weights_only=False)
    if not (payload.get("git") or {}).get("source_sha256"):
        pytest.skip("not inside a git repository")
    payload["git"]["source_sha256"] = "b" * 64
    torch.save(payload, path)

    with pytest.raises(ValueError, match="different code"):
        resume(path, renderer, cpu_ctx)


def test_an_allowed_splice_keeps_the_lineage(cpu_ctx, tmp_path):
    """`allow_commit_mismatch=True` accepts the splice knowingly — but the original
    identity must nest as `resumed_from`, not vanish: every artefact the spliced
    run saves afterwards names BOTH code segments, not just the survivor."""
    import pytest

    from micro_splatting.data.provenance import git_commit

    if git_commit() is None:
        pytest.skip("not inside a git repository")

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    payload = torch.load(path, weights_only=False)
    original = {"commit": "0" * 40, "dirty": False}
    payload["git"] = original
    torch.save(payload, path)

    resumed, _ = resume(path, renderer, cpu_ctx, allow_commit_mismatch=True)
    ident = resumed.code_identity
    assert ident is not None
    assert ident["commit"] != "0" * 40           # labels the code that runs NOW
    assert ident["resumed_from"] == original     # and remembers where it came from


def test_a_truncated_payload_is_refused(cpu_ctx, tmp_path):
    """A version-4 payload always carries every field; one missing means the file
    was truncated or edited, and resuming it would skip the very checks the
    fields feed."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    payload = torch.load(path, weights_only=False)
    del payload["environment"]
    torch.save(payload, path)

    with pytest.raises(ValueError, match="missing the field"):
        resume(path, renderer, cpu_ctx)


def test_a_2d_checkpoint_is_refused_with_a_reason(cpu_ctx, tmp_path):
    """resume rebuilds a GaussianSet3D; a 2D payload used to die with a bare
    KeyError: 'sh_dc' instead of saying what is actually wrong."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    payload = torch.load(path, weights_only=False)
    payload["trainer"]["model"] = {
        k: v for k, v in payload["trainer"]["model"].items()
        if k not in ("sh_dc", "sh_rest")
    }
    torch.save(payload, path)

    with pytest.raises(ValueError, match="2D model"):
        resume(path, renderer, cpu_ctx)


def test_bind_verifies_the_dataset(cpu_ctx, tmp_path):
    """Without a pre-captured identity, bind_dataset VERIFIES every listed byte
    before fingerprinting — the generic path used to train happily on corrupted
    payload behind an intact manifest."""
    import pytest

    trainer, _ = _build(cpu_ctx)
    data = _fake_dataset(tmp_path, "a")
    tf = tmp_path / "processed_a" / "transforms.json"
    tf.write_text("X" * len(tf.read_text()))    # same size, manifest untouched

    with pytest.raises(ValueError, match="rewritten"):
        trainer.bind_dataset(data)


def test_the_config_record_is_a_copy(cpu_ctx):
    """The record is the run's testimony; handed out by reference it could be
    edited after the fact, and a checkpoint then restored a learning rate the
    run never used."""
    trainer, _ = _build(cpu_ctx)
    stolen = trainer.config_record
    stolen["lr_opacities"] = 0.999
    assert trainer.config_record["lr_opacities"] != 0.999


def test_an_infinite_spatial_lr_scale_is_refused(cpu_ctx):
    import pytest

    torch.manual_seed(0)
    model = GaussianSet3D.from_point_cloud(torch.randn(10, 3), init_scale=0.3)
    cfg = TrainerConfig(max_gaussians=100, position_lr_max_steps=10)

    with pytest.raises(ValueError, match="spatial_lr_scale"):
        SplatTrainer(
            model, Renderer3D(_camera(cpu_ctx), cpu_ctx, train_chunk_size=64),
            build_3d_optimizer(model, cfg, spatial_lr_scale=1.0),
            scene_extent=1.0, spatial_lr_scale=float("inf"), config=cfg, seed=0,
        )


def test_a_mutated_policy_is_not_resumable(cpu_ctx, tmp_path):
    """resume rebuilds the schedule/loss/densifier FROM THE CONFIG, which reproduces
    the run only if nobody touched the live objects — and they are public. The
    checkpoint's effective record is the proof; a mismatch refuses instead of
    silently continuing a different run under the recorded config."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)
    trainer.loss.lambda_depth = 0.654          # a mutation the config knows nothing of
    path = save(str(tmp_path / "run.pt"), trainer)

    with pytest.raises(ValueError, match="mutated"):
        resume(path, renderer, cpu_ctx)


def test_a_config_missing_a_field_is_refused(cpu_ctx, tmp_path):
    """TrainerConfig(**cfg) fills missing keys with the dataclass DEFAULTS — a
    checkpoint with lambda_depth deleted used to resume under 0.01 while claiming
    the run's value, the quietest possible way to change a loss."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    payload = torch.load(path, weights_only=False)
    del payload["config"]["lambda_depth"]
    torch.save(payload, path)

    with pytest.raises(ValueError, match="does not match TrainerConfig"):
        resume(path, renderer, cpu_ctx)


def test_a_stripped_environment_value_is_refused(cpu_ctx, tmp_path):
    """A None dtype/device/torch would make every environment comparison pass
    vacuously — the checks must not be strippable."""
    import pytest

    trainer, renderer = _build(cpu_ctx)
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    payload = torch.load(path, weights_only=False)
    payload["environment"]["dtype"] = None
    torch.save(payload, path)

    with pytest.raises(ValueError, match="lacks"):
        resume(path, renderer, cpu_ctx)


def test_resume_restores_the_code_identity_outside_a_repo(cpu_ctx, tmp_path,
                                                          monkeypatch):
    """Outside a repository the fresh trainer captures no git state, and the run's
    original label would be lost — the checkpoint's record survives onto the
    resumed trainer instead."""
    import pytest

    import micro_splatting.data.provenance as prov

    trainer, renderer = _build(cpu_ctx)
    if trainer.code_identity is None:
        pytest.skip("not inside a git repository")
    trainer.fit_multiview(_frames(cpu_ctx), epochs=1, log_every=0)
    path = save(str(tmp_path / "run.pt"), trainer)

    monkeypatch.setattr(prov, "git_commit", lambda repo_dir=None: None)
    resumed, _ = resume(path, renderer, cpu_ctx)
    assert resumed.code_identity == trainer.code_identity


# ─── The recorded config is the effective config ────────────────────────────

def test_the_trainers_config_is_a_snapshot(cpu_ctx):
    """The schedule, densifier, loss and optimizer copy their values out at
    construction. If the trainer kept the caller's mutable config instead of a
    snapshot, editing it afterwards would change what the checkpoint and sidecar
    RECORD without changing anything that runs — a recorded config that disagrees
    with the effective one, which is worse than no record at all."""
    from micro_splatting.gaussians.gaussian_set_3d import GaussianSet3D as GS
    from micro_splatting.render.renderer_3d import Renderer3D as R3D

    torch.manual_seed(0)
    model = GS.from_point_cloud(torch.randn(20, 3) * 0.8, init_scale=0.3)
    cfg = TrainerConfig(max_gaussians=5_000, position_lr_max_steps=100)
    trainer = SplatTrainer(
        model, R3D(_camera(cpu_ctx), cpu_ctx, train_chunk_size=64),
        build_3d_optimizer(model, cfg, spatial_lr_scale=2.0),
        scene_extent=2.0, config=cfg, seed=0,
    )

    cfg.lambda_depth = 0.456
    cfg.densify_every = 17

    assert trainer.config.lambda_depth == TrainerConfig().lambda_depth
    assert trainer.config.densify_every == TrainerConfig().densify_every


# ─── Refinement iterations never step Adam, selection or no selection ───────

def test_an_empty_refinement_still_noops_the_adam_step(cpu_ctx):
    """The reference rebuilds every parameter as a fresh nn.Parameter at every
    refinement — gradients dropped — even when nothing is cloned, split or pruned,
    so Adam never steps on a refinement iteration. An empty refinement here used to
    leave the gradients standing, and Adam stepped on them: an extra update the
    reference never makes, on exactly the iterations it makes none."""
    trainer, _ = _build(cpu_ctx)
    # Arrange a refinement at step 2 that selects NOTHING: the densify gate
    # unreachable, the opacity prune impossible, the size prunes not yet armed.
    trainer.schedule.densify_every = 2
    trainer.schedule.densify_from_iter = 0
    trainer.densifier.densify_grad_threshold = float("inf")
    trainer.densifier.prune_opacity_threshold = 0.0

    torch.manual_seed(3)
    target = torch.rand(3, 24, 32)

    p0 = [p.detach().clone() for p in trainer.model.parameters()]
    trainer.train_step(target)                    # step 1: an ordinary iteration
    p1 = [p.detach().clone() for p in trainer.model.parameters()]
    trainer.train_step(target)                    # step 2: an empty refinement
    p2 = [p.detach().clone() for p in trainer.model.parameters()]

    assert trainer.schedule.should_densify(2)
    assert trainer.model.num_gaussians == p0[0].shape[0]   # topology untouched

    moved = max(float((a - b).abs().max()) for a, b in zip(p1, p0, strict=True))
    stuck = max(float((a - b).abs().max()) for a, b in zip(p2, p1, strict=True))
    assert moved > 1e-4    # an ordinary iteration visibly moves the parameters
    assert stuck < 1e-6    # the refinement iteration's Adam step is a no-op


def test_a_torn_model_sidecar_pair_is_refused(cpu_ctx, tmp_path):
    """The PLY and its sidecar are written as a pair, but two files cannot take their
    final names atomically — a crash between the renames leaves a NEW model beside OLD
    metadata, and that pair loads, renders, and is wrong. The sidecar records the PLY's
    hash so the tear is detected instead of trusted."""
    import numpy as np
    import pytest
    from micro_splatting.data.model_store import load_scene_meta, save_gaussians_with_meta
    from micro_splatting.data.waymo import WaymoScene

    torch.manual_seed(0)
    model = GaussianSet3D.from_point_cloud(torch.randn(8, 3), init_scale=0.1)
    scene = WaymoScene(frames=[], masks=[], scene_center=np.zeros(3), scene_extent=1.0,
                       center_frame=0, frame_indices=[0], camera_name="FRONT",
                       render_size=(8, 6))
    path = str(tmp_path / "model.ply")
    save_gaussians_with_meta(model, path, scene, iterations=1, test_frame_indices=[])

    # Intact pair: loads, and the hash matches.
    meta = load_scene_meta(path)
    assert meta is not None and "ply_sha256" in meta

    # Tear the pair the way an interrupted save would: a different PLY, same sidecar.
    other = GaussianSet3D.from_point_cloud(torch.randn(9, 3), init_scale=0.2)
    other.save(path)

    with pytest.raises(ValueError, match="not the model this sidecar describes"):
        load_scene_meta(path)

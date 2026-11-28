from __future__ import annotations

import copy
import math
from dataclasses import asdict, replace

import torch
from tqdm.auto import tqdm

from micro_splatting.training.config import TrainerConfig
from micro_splatting.training.densifier import Densifier
from micro_splatting.training.schedule import TrainingSchedule
from micro_splatting.training.splat_loss import SplatLoss

# Half precision is refused rather than supported. Adam's eps is 1e-15, which underflows
# to zero in float16; the alpha-entropy's 1 - eps rounds to 1, taking log(0) with it. A
# run in fp16 does not fail, it produces NaNs a few thousand iterations in — so the check
# belongs at construction, where it costs nothing.
SUPPORTED_DTYPES = (torch.float32, torch.float64)


class SplatTrainer:
    """The optimization loop of the paper (Kerbl et al. Alg. 1).

    Samples a view, renders it, backpropagates the loss and steps Adam; on the
    iterations the schedule marks, it lets the densifier refine the Gaussian set and
    resets the opacities. The three policies it drives are separate objects:

    schedule:   when each phase happens, and at what learning rate
    densifier:  which Gaussians to prune, split and clone
    loss:       what the objective is

    Works for the 3D and the 2D model alike — the 2D path simply has no camera and
    no depth target, so those branches stay inert.

    The iteration counter is GLOBAL: `fit_multiview` can be called repeatedly and the
    schedule carries on where it left off.

    It did not used to be, and the bug was a subtle one because it was only half wrong.
    The LR decay and the SH band schedule already read the global step; DENSIFICATION and
    the OPACITY RESETS read the loop's local epoch. So a second call kept decaying the
    learning rate — which is what anyone would look at — while restarting the densify
    window and the reset cadence from zero. A resumed run therefore re-ran a growth phase
    it had already been through, at a learning rate that said otherwise.
    """

    def __init__(
        self,
        model,
        renderer,
        optimizer,
        scene_extent: float | None = None,
        spatial_lr_scale: float | None = None,
        config: TrainerConfig | None = None,
        seed: int = 0,
    ) -> None:
        """Assemble the schedule, the densifier and the loss around a model.

        model:             GaussianSet3D or GaussianSet2D
        renderer:          matching renderer
        optimizer:         Adam from build_3d_optimizer / build_2d_optimizer
        scene_extent:      reference scene extent in meters; drives the paper's
                           extent-relative thresholds
        spatial_lr_scale:  position-LR multiplier; None → scene_extent
        config:            hyperparameters; None → paper defaults
        seed:              seeds the view sampler; saved and restored with the run
        """
        self.model = model
        self.renderer = renderer
        self.optimizer = optimizer
        # A SNAPSHOT of the caller's config, not the object itself. The schedule, the
        # densifier, the loss and the optimizer all copy their values out at
        # construction — so if the trainer kept the caller's mutable instance, a later
        # edit to it would change what the checkpoint and the sidecar RECORD without
        # changing anything that actually runs. The recorded config must be the
        # effective one.
        self.config = replace(config) if config is not None else TrainerConfig()
        self.config.validate()
        # The RECORD of this run's hyperparameters, frozen now — because this is the
        # moment the schedule, the densifier, the loss and the optimizer read their
        # values. Checkpoints and sidecars write THIS record (via the copy-returning
        # property below), so mutating `trainer.config` later changes nothing that
        # runs and, provably, nothing that gets recorded either.
        self._config_record: dict = asdict(self.config)

        # The CODE identity, fixed now for the same reason the dataset's is fixed at
        # bind time: the working tree is a moving target. A checkout — or an edit
        # under a notebook's %autoreload — mid-run changes what future iterations
        # execute, and a save-time `git_commit()` would label the whole run with
        # whatever the tree happens to be THEN. Checkpoints copy this; the save
        # compares the live tree against it and refuses a commit change.
        from micro_splatting.data.provenance import git_commit

        self._code_identity: dict | None = git_commit()

        self._check_dtype()

        if spatial_lr_scale is None:
            spatial_lr_scale = scene_extent if scene_extent is not None else 1.0
        self.spatial_lr_scale = float(spatial_lr_scale)
        if not (0.0 < self.spatial_lr_scale < math.inf):    # catches 0, NaN and inf
            raise ValueError(
                f"spatial_lr_scale is {self.spatial_lr_scale}: the position-LR schedule "
                f"multiplies both endpoints by it, so 0 freezes the means outright, "
                f"inf makes every step infinite, and NaN poisons the first update. A "
                f"single-camera pool has a degenerate camera extent; load the scene "
                f"with extent_over='trajectory' instead."
            )
        self.scene_extent = scene_extent

        self.schedule = TrainingSchedule.from_config(self.config, self.spatial_lr_scale)
        self.densifier = Densifier(
            model, renderer, optimizer, self.config,
            scene_extent=scene_extent,
            world_space_prune_from_iter=(self.schedule.opacity_reset_every
                                         if self.schedule.opacity_reset_every > 0 else None),
        )
        self.loss = SplatLoss(self.config, self.schedule)

        self._step = 0
        # The dataset this run consumes: the PATH it is read from, and the IDENTITY it
        # had when it was verified and loaded. The two are different things — the
        # extractor replaces the live path atomically, so the path is a moving target
        # while the identity is the run's. Checkpoints and sidecars copy the identity;
        # the path is only re-scanned to prove it still holds that dataset. PRIVATE
        # with read-only properties: these fields are the run's testimony, and code
        # outside `bind_dataset` / `checkpoint.resume` does not get to rewrite them.
        self._dataset_dir: str | None = None
        self._dataset_identity: dict | None = None
        self._sync_active_sh_degree()

        # The view sampler's RNG lives on the trainer, not inside fit_multiview, so it
        # can be checkpointed. A resumed run that reseeds from scratch would replay the
        # same view order it already trained on.
        self.seed = int(seed)
        self._rng = torch.Generator(device="cpu").manual_seed(self.seed)
        self._view_bag: list[int] = []
        self._bag_pool_size = 0

        # The OTHER source of randomness in a run: the split draws its children from the
        # parent Gaussian. It lives on the model (that is where the sampling happens), but
        # it is the trainer's seed that owns it — `seed` is meant to name a run, and it
        # could not, while half the run's randomness came from the global RNG.
        self.model.seed_split_rng(self.seed)

        self.skipped_steps = 0

        self.history: dict[str, list[float]] = {
            "loss": [], "loss_depth": [], "loss_alpha_entropy": [],
            "lr_pos": [], "n_gaussians": [],
        }

    @property
    def config_record(self) -> dict:
        """A COPY of the construction-time hyperparameter record.

        A copy, because the record is the run's testimony: handed out by reference
        it could be edited after the fact, and a checkpoint then documented — and a
        resume restored — a learning rate the run never used.

        Returns: dict — safe to mutate, JSON-serializable
        """
        return copy.deepcopy(self._config_record)

    @property
    def dataset_dir(self) -> str | None:
        """The path the run's data is read from — set by ``bind_dataset``, read-only."""
        return self._dataset_dir

    @property
    def dataset_identity(self) -> dict | None:
        """The run's dataset testimony — returned as a COPY, assignment refused."""
        return copy.deepcopy(self._dataset_identity)

    @property
    def code_identity(self) -> dict | None:
        """The run's starting code identity — returned as a COPY, assignment refused."""
        return copy.deepcopy(self._code_identity)

    def bind_dataset(self, dataset_dir: str, identity: dict | None = None) -> None:
        """Pin this run to the dataset it was verified against.

        The identity is captured ONCE and every checkpoint and sidecar then COPIES it
        instead of re-scanning the directory at save time. The live path is a moving
        target: the extractor replaces it atomically, and a save-time scan once
        labelled a run with a dataset it never trained on. Once bound, a save whose
        path no longer holds this dataset FAILS rather than mislabels.

        Without an ``identity``, the dataset is fully VERIFIED here (every listed
        byte) before being fingerprinted — so the generic path gets the same
        guarantee the notebook builds explicitly (verify, then fingerprint, then
        bind). Rebinding to different data is refused: that is two datasets spliced
        into one run, whether it arrives as a second call or as a swap behind the
        same path.

        dataset_dir:  the processed dataset root
        identity:     a ``dataset_fingerprint`` captured at verification time; None
                      verifies the dataset now and captures one

        Returns: None
        """
        from micro_splatting.data.provenance import dataset_fingerprint, verify_manifest

        if self._dataset_identity is None and self._step > 0:
            raise ValueError(
                f"this run has already trained {self._step} step(s) with no dataset "
                f"identity; binding one now would launder those steps under data they "
                f"cannot be tied to. Bind before the first step, or build a fresh "
                f"trainer."
            )

        if identity is None:
            verify_manifest(dataset_dir)
            identity = dataset_fingerprint(dataset_dir)

        if self._dataset_identity is not None:
            if dataset_dir == self._dataset_dir and identity == self._dataset_identity:
                return                       # already bound to exactly this data
            raise ValueError(
                f"this run is bound to {self._dataset_dir!r} "
                f"({str(self._dataset_identity.get('manifest_sha256'))[:12]}…); binding "
                f"{dataset_dir!r} ({str(identity.get('manifest_sha256'))[:12]}…) would "
                f"splice two datasets into one run. Build a fresh trainer for other "
                f"data."
            )

        self._dataset_dir = dataset_dir
        # A deep copy: the identity is the run's testimony, and a caller mutating the
        # dict it passed in must not be able to rewrite it afterwards.
        self._dataset_identity = copy.deepcopy(identity)

    def _check_dtype(self) -> None:
        """Refuse a model the optimizer cannot actually train.

        In float16 Adam's eps (1e-15) underflows to zero and the entropy's 1 - eps rounds
        to 1, so log(1 - a) becomes log(0). Neither raises; both produce NaNs some
        thousands of iterations in, by which point the run looks like a mysterious
        divergence rather than a dtype mistake.
        """
        for name, p in self.model.named_parameters():
            if p.dtype not in SUPPORTED_DTYPES:
                raise TypeError(
                    f"{name} is {p.dtype}; training supports "
                    f"{' / '.join(str(d) for d in SUPPORTED_DTYPES)}. Half precision "
                    f"silently produces NaNs here (Adam eps underflows, the entropy's "
                    f"log(1 - a) hits log(0)) — use float32."
                )

    def _update_position_lr(self, iteration: int) -> float:
        """Write the scheduled position LR into the optimizer's "means" group.

        Optimizers without a named means group — the 2D demo's pixel-space one — are
        deliberately left alone, so their own learning rates survive. For those the
        return value is NaN: the old code returned the schedule's value anyway, so the
        2D demo's log showed a decaying learning rate that no parameter ever used.

        iteration:  the 1-based step about to be rendered

        Returns: float — the learning rate actually applied, NaN when none was
        """
        lr = self.schedule.position_lr(iteration)
        applied = False
        for group in self.optimizer.param_groups:
            if group.get("name") == "means":
                group["lr"] = lr
                applied = True
        return lr if applied else float("nan")

    def _sync_active_sh_degree(self, iteration: int | None = None) -> int:
        """Push the currently active SH band onto the renderer (Kerbl et al. §5.1).

        iteration:  the 1-based step about to be rendered; None re-syncs the current step,
                    which is what a resumed run needs before it renders anything

        Returns: int — the degree that was set
        """
        deg = self.schedule.sh_degree(self._step if iteration is None else iteration)
        if hasattr(self.renderer, "active_sh_degree"):
            self.renderer.active_sh_degree = deg
        return deg

    def _record(self, metrics: dict[str, float]) -> None:
        """Append this iteration to the run history, NaN for the inactive terms.

        metrics:  the dict returned by ``train_step``

        Returns: None
        """
        self.history["loss"].append(metrics["loss"])
        self.history["loss_depth"].append(metrics.get("loss_depth", float("nan")))
        self.history["loss_alpha_entropy"].append(
            metrics.get("loss_alpha_entropy", float("nan")))
        self.history["lr_pos"].append(metrics["lr_pos"])
        self.history["n_gaussians"].append(float(self.model.num_gaussians))

    def train_step(
        self,
        target_image: torch.Tensor,
        target_depth: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """One iteration: render, compute the loss, backpropagate, step Adam.

        target_image:  (3, H, W) float32 — the training view
        target_depth:  (1, H, W) float32 — LiDAR depth, 0 where unsupervised; None
                       skips the depth term
        mask:          (1, H, W) float32 in {0, 1} — 0 on the dynamic objects this
                       static model is not meant to explain; None supervises everything

        Returns: dict — loss, lr_pos, and whichever loss terms were active
        """
        # 1-based, as in the reference training loop (`for iteration in range(1, ...)`).
        # Every schedule — position LR, SH band, densification, opacity reset, the entropy
        # term's start — reads the SAME index, so "iteration 1000" means one thing. They
        # used to disagree: densification counted from 1 while the LR and SH bands counted
        # from 0, which put the first SH band on the reference's 1001st render.
        iteration = self._step + 1

        lr_pos = self._update_position_lr(iteration)
        self._sync_active_sh_degree(iteration)
        self.optimizer.zero_grad()

        pred = self.renderer.rasterize(self.model)
        sm   = pred.screen_means
        if sm is not None and sm.requires_grad:
            sm.retain_grad()

        loss, metrics = self.loss(pred, target_image, target_depth, iteration, mask=mask)
        loss.backward()

        finite = self._gradients_are_finite(loss)
        if finite:
            self.densifier.observe(pred)
        else:
            # Do NOT step: Adam would fold the NaN into its moments, and every parameter
            # sharing that state is poisoned from then on — the run keeps going and
            # produces garbage. One bad iteration out of thousands is survivable; the
            # moment estimates are not. The gradients are dropped by the next zero_grad().
            #
            # And do not `observe` it either. The densifier's statistics are a running SUM:
            # one NaN gradient turns the accumulator for that Gaussian into NaN, and it
            # stays NaN for every refinement afterwards — so the run keeps going, Adam is
            # protected, `skipped_steps` ticks up, and densification quietly stops making
            # decisions at all because every candidate test compares against NaN.
            self.skipped_steps += 1
            metrics["skipped"] = 1.0

        # This iteration has been rendered and back-propagated; it is done. Committing the
        # counter here — rather than at the end of the method — keeps one invariant true:
        # while adaptive density control runs, `self._step` IS the iteration it is acting
        # on. Anything that inspects the trainer mid-refinement (a checkpoint, a callback,
        # a test) sees a consistent step number rather than one lagging by one.
        self._step = iteration

        # BEFORE the Adam step, as in the reference (train.py densifies inside the
        # no_grad block that precedes `optimizer.step()`). The surgery drops the
        # parameters' gradients, so on a densification iteration the step below is a
        # no-op and that iteration's gradient survives only in the statistics above —
        # which is exactly what the reference does, and why the order is observable.
        self._adaptive_control(iteration)

        if finite:
            self.optimizer.step()
            self.model.clamp_()

        metrics["lr_pos"] = lr_pos
        metrics["loss"]   = float(loss.item())
        self._record(metrics)
        return metrics

    def _adaptive_control(self, iteration: int) -> None:
        """Densify, prune and reset opacity on schedule (Kerbl et al. Alg. 1).

        Runs on EVERY scheduled iteration — including a run's last one. There used to be
        a "skip on the final step, its result is never trained on" special case, and it
        cost two rounds of bugs: first "final" meant final-of-this-call, so a checkpoint
        boundary silently swallowed whichever schedule event landed on it (a measured
        1.6e-3 divergence); then the fix required every resumed call to announce the
        run's true end via `total_steps`, and forgetting it reintroduced the same bug.
        The reference has no such special case FOR SCHEDULE EVENTS — its densify window
        closes at 15k of 30k, so no event can land on the final step — and with the
        mechanism gone, N steps is N steps no matter how many calls deliver them. (The
        reference does gate its ADAM step on `iteration < iterations`, skipping exactly
        the last one; that one-step deviation is accepted here rather than resurrecting
        `total_steps` — see implementation_notes §6.)

        iteration:  the 1-based step just rendered

        Returns: None
        """
        if self.schedule.should_densify(iteration):
            self.densifier.refine(iteration)

        if self.schedule.should_reset_opacity(iteration):
            self.model.reset_opacities(optimizer=self.optimizer)
            # Deliberately NO densifier-statistics reset here. The reset changes no
            # Gaussian's index, and the reference keeps its accumulators across it
            # (at its defaults every reset tick is also a densify tick, whose refine
            # just cleared them — coincidence, not policy). Dropping them here made
            # any non-densify-aligned cadence (e.g. reset 750 / densify 100) decide
            # the next refine from a fraction of a cycle's evidence.

    def _gradients_are_finite(self, loss: torch.Tensor) -> bool:
        """Whether this iteration is safe to step on.

        An extreme log-scale can overflow `exp()` to inf, whose gradient is NaN; a split
        then propagates NaN positions, and the anisotropy guard does not catch inf/inf.
        Checking here is cheap next to the render.

        loss:  this iteration's objective

        Returns: bool — True when the loss and every gradient are finite
        """
        if not torch.isfinite(loss):
            return False
        for p in self.model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                return False
        return True

    def _next_view(self, n: int) -> int:
        """Sample the next training view — a shuffled bag, not an IID draw.

        The reference visits every view once per epoch, in a random permutation
        (`viewpoint_stack.pop(randint(...))`). Drawing IID instead leaves views unseen
        for long stretches: measured on this repo's 41-frame pool, 41 IID draws touched
        only 29 distinct cameras and missed 12 entirely — so early training over-fits a
        subset and the rest arrives late, which is exactly the coverage problem the pool
        exists to avoid.

        The bag survives across `fit_multiview` calls and is checkpointed, so a resumed
        run does not replay views it already trained on.

        n:  pool size

        Returns: int — index of the view to train on
        """
        if n != self._bag_pool_size:
            self._view_bag = []
            self._bag_pool_size = n
        if not self._view_bag:
            self._view_bag = torch.randperm(n, generator=self._rng).tolist()
        return self._view_bag.pop()

    def fit_multiview(
        self,
        frames,
        epochs: int,
        log_every: int = 100,
        desc: str = "Multiview",
        checkpoint_path: str | None = None,
        checkpoint_every: int = 0,
        provenance: dict | None = None,
        dataset_dir: str | None = None,
    ) -> list[float]:
        """Train on a pool of views, sampling ONE per iteration (Alg. 1).

        Because a single view is rendered per step, the pool size does not change the
        cost of an iteration.

        The sampler's seed belongs to the TRAINER, not to this call: it has to survive a
        checkpoint, or a resumed run replays the view order it already trained on.

        frames:            list of (target_image, camera[, target_depth[, mask]]); the
                           depth target and the dynamic-object mask are optional per frame
        epochs:            iterations to run FROM THE CURRENT STEP
        log_every:         print every N iterations; 0 silences it
        desc:              progress-bar label
        checkpoint_path:   where to write a resumable checkpoint; None disables it
        checkpoint_every:  iterations between checkpoints. At the 30 k budget a run is
                           ~20 hours on MPS, so the question is not whether it will be
                           interrupted but what happens when it is
        provenance:        recorded in the checkpoint — split, render size. It is what
                           lets a checkpoint be identified later
        dataset_dir:       the dataset this run consumes; fingerprinted into every
                           checkpoint so `resume` can refuse to continue on other data

        There is deliberately no ``total_steps``. It existed so schedule events could be
        skipped on the run's final iteration, and it was a trap: a resumed call that
        forgot to announce the run's true end silently dropped whichever event landed on
        the checkpoint boundary. The reference has no final-step special case for its
        schedule events either — N steps is N steps, however many calls deliver them.

        Returns: list[float] — the loss at every iteration of THIS call
        """
        if not frames:
            raise ValueError("fit_multiview requires at least one frame")
        if checkpoint_every > 0 and checkpoint_path is None:
            raise ValueError("checkpoint_every is set but checkpoint_path is None")
        if dataset_dir is not None:
            # Bound (verified + fingerprinted) on first use, so even a caller that
            # never heard of bind_dataset gets a run identity — captured before the
            # first training step rather than at save time. On a later call this
            # re-verifies and must find the SAME data; different data raises.
            self.bind_dataset(dataset_dir)

        n = len(frames)
        history: list[float] = []
        with tqdm(total=epochs, desc=desc, unit="epoch", initial=0) as pbar:
            for epoch in range(epochs):
                idx   = self._next_view(n)
                frame = frames[idx]
                target_image, cam = frame[0], frame[1]
                target_depth      = frame[2] if len(frame) > 2 else None
                mask              = frame[3] if len(frame) > 3 else None
                if cam is not None:
                    self.renderer.camera = cam

                metrics = self.train_step(target_image, target_depth=target_depth,
                                          mask=mask)
                history.append(metrics["loss"])

                postfix = {"loss": f"{metrics['loss']:.6f}", "n": self.model.num_gaussians}
                if n > 1:
                    postfix["frame"] = idx
                pbar.set_postfix(**postfix)
                pbar.update(1)

                if log_every > 0 and (epoch + 1) % log_every == 0:
                    self._log(epoch, epochs, metrics, idx if n > 1 else None)

                # `train_step` has already run the adaptive density control for this
                # iteration, so the topology here is settled: resuming into the middle of a
                # densification step would have to reconstruct which half of it had run.
                if checkpoint_every > 0 and self._step % checkpoint_every == 0:
                    self.save_checkpoint(checkpoint_path, provenance, dataset_dir)

        if checkpoint_path is not None:
            self.save_checkpoint(checkpoint_path, provenance, dataset_dir)

        return history

    def save_checkpoint(self, path: str, provenance: dict | None = None,
                        dataset_dir: str | None = None) -> str:
        """Write a resumable snapshot of this run.

        Imported here rather than at module scope: `checkpoint` builds trainers, so a
        top-level import would be circular.

        path:        destination .pt
        provenance:  dataset / split / commit, for identifying the checkpoint later

        Returns: str — the path written
        """
        from micro_splatting.training import checkpoint

        return checkpoint.save(path, self, provenance,
                               dataset_dir=dataset_dir or self.dataset_dir)

    def state_dict(self) -> dict:
        """Everything needed to continue this run, and nothing that can be recomputed.

        The PLY + sidecar save is a MODEL, not a run: it carries no optimizer moments, no
        step counter, no densification statistics and no RNG, so "resuming" from it
        restarts Adam cold, replays the schedule from zero and re-draws the same views.
        This is the state that makes a resumed run the same run.

        Returns: dict — CPU tensors, safe to torch.save
        """
        return {
            "step":          self._step,
            "seed":          self.seed,
            "rng":           self._rng.get_state(),
            "split_rng":     self.model.split_rng_state(),
            "view_bag":      list(self._view_bag),
            "bag_pool_size": self._bag_pool_size,
            "skipped_steps": self.skipped_steps,
            "model":         {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "optimizer":     self.optimizer.state_dict(),
            "densifier":     self.densifier.state_dict(),
            "history":       {k: list(v) for k, v in self.history.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore a run saved by ``state_dict``.

        The model and the optimizer must already have the checkpoint's SHAPE — the
        Gaussian count changes during training, so a resumed trainer is built around the
        checkpoint's tensors rather than re-densified into them. ``checkpoint.resume``
        does that; this method only fills in the state.

        state:  a dict from ``state_dict``

        Returns: None
        """
        self._step          = int(state["step"])
        self.seed           = int(state["seed"])
        self._view_bag      = list(state["view_bag"])
        self._bag_pool_size = int(state["bag_pool_size"])
        self.skipped_steps  = int(state.get("skipped_steps", 0))
        self._rng.set_state(state["rng"])
        self.model.load_split_rng_state(state["split_rng"])

        self.optimizer.load_state_dict(state["optimizer"])
        self.densifier.load_state_dict(state["densifier"])
        self.history = {k: list(v) for k, v in state["history"].items()}
        self._sync_active_sh_degree()

    def _log(self, epoch: int, epochs: int, metrics: dict[str, float],
             frame_idx: int | None) -> None:
        """Print one progress line, naming only the loss terms that were active.

        epoch:      0-based iteration index
        epochs:     total iterations
        metrics:    the dict returned by ``train_step``
        frame_idx:  which view was sampled, or None for single-view training

        Returns: None
        """
        tqdm.write(
            f"Epoch {epoch + 1}/{epochs}  "
            f"loss={metrics['loss']:.6f}  "
            + (f"L_depth={metrics['loss_depth']:.3f}  "
               if "loss_depth" in metrics else "")
            + (f"L_entropy={metrics['loss_alpha_entropy']:.3f}  "
               if "loss_alpha_entropy" in metrics else "")
            # NaN when no parameter uses the schedule (the 2D demo): printing the
            # schedule's value there showed a decay no parameter ever felt.
            + (f"lr_pos={metrics['lr_pos']:.2e}  "
               if metrics["lr_pos"] == metrics["lr_pos"] else "")
            + f"n_gaussians={self.model.num_gaussians}"
            + (f"  frame={frame_idx}" if frame_idx is not None else "")
        )

    def fit(
        self,
        target_image: torch.Tensor,
        epochs: int,
        log_every: int = 100,
        target_depth: torch.Tensor | None = None,
    ) -> list[float]:
        """Single-view training — a one-frame pool.

        The 2D demo renderer has no camera, so the frame carries None and the loop
        leaves the renderer untouched.

        target_image:  (3, H, W) float32 — the only training view
        epochs:        number of iterations
        log_every:     print every N iterations; 0 silences it
        target_depth:  (1, H, W) float32 — optional LiDAR depth target

        Returns: list[float] — the loss at every iteration
        """
        camera = getattr(self.renderer, "camera", None)
        return self.fit_multiview(
            [(target_image, camera, target_depth)], epochs,
            log_every=log_every, desc="Training",
        )

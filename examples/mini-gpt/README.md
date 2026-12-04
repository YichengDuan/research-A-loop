# WikiText byte language model

Only edit and commit `train.py` in the assigned worktree. Return empty tunable_params.
Use PyTorch only. The runner samples training bytes, owns the clock, evaluates, and saves
a copy of the model source with the checkpoint. Leave data, evaluation, seeds, files outside
the worktree and other processes alone. Never read validation data or train outside the runner.

* `Model()` constructs a fresh causal language model with 10–30 million parameters. Given
  integer byte IDs of shape [batch, length], return logits [batch, length, 256]. Support
  lengths 1–256, CPU inference, eval mode, and strict state_dict reload without extra files.
* `BATCH` controls examples per update. `optimizer(model)` constructs training state.
* `step(model, opt, x, y, progress)` performs one update and returns a detached scalar loss.
  x and y are adjacent 256-byte windows shifted by one. They can be noncontiguous.
  Progress is the fraction of the training clock used. No external data, weights or state.
* The clock includes model construction, compilation, data sampling and synchronized steps.
  One final step may overrun by at most max(2 seconds, 1%). The runner measures validation
  bits per byte on all targets after reloading weights. Lower is better. Context resets every
  256 bytes. Validation is reused for search. The test split is withheld.
* For a local interface check use the configured torch Python with `-B bench/check.py`.
  This is a CPU check. The runtime schedules all GPU work.

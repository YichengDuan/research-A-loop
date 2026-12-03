# ADR 0009 — Spend less on repeated setup and inconclusive candidates

Accepted for an opt-in pilot. Keep existing policies, historical contracts, Orca and historical results intact.

Phase 9 reached the same final utility as the autoresearch protocol on three of four tasks.
All four first acceptances came later in GPU time. Time spent after the last acceptance accounted
for 69.4% of the four run clocks. That stopping point is only identifiable in hindsight.
Truncating at two consecutive non-improving iterations preserves the recorded acceptances in
Phase 8 and 9. Truncating at one loses a later Phase 8 improvement after BRANCH.

Decisions:

* Use the existing patience counter. Allow one extra directed BRANCH or REVISE at the boundary,
  subject to all other limits. Never extend indefinitely.
* Give statistical-only reviewer concerns an explicit, bounded path to more full measurements
  and fresh review. Never infer consent from text or treat a review failure as approval.
* Let the first proposal go straight to full measurement when configured. Retain full validation.
* Allow an ACP coordinator to request continuation within a run. Always send authoritative state
  and isolate reviewers. Record actual continuation separately from the request.
* Keep each change independently selectable. Reverting to the previous settings disables them
  for new runs. Resume existing runs from their saved configuration.

See the [pilot protocol](phase10/PROTOCOL.md) and [measurements](phase10/RESULTS.md).

## Configuration

Merge the desired keys into an existing YAML configuration. These switches can be evaluated
separately. The pilot also inherits Phase 9's parameter file and automatic clear decisions.

```yaml
agents:
  reuse_coordinator_session: true
budget:
  no_progress_iterations: 2
  directed_grace: true
evidence:
  policy: adaptive_v1
  fidelity:
    full_first: true
  stats:
    min_own_pairs_accept: 2
  routing:
    confirm_statistical_concerns: true
```

**Patience.** The existing counter resets on acceptance. A directed branch or revision with a
new nonempty hint buys one more iteration exactly at the threshold. The hard iteration limit,
resource budgets, targets and repeated-failure stops still apply. With patience disabled, the
grace flag has no effect. The historical replay measures plain patience, without grace.

**Exploration before stopping (separate experiment).** Set `research.diversify_before_stop: true`
to ask the coordinator to consider a different mechanism when one more miss reaches the
patience threshold. After at least one measured candidate, the prompt lists up to eight
unused choices per parameter across the run, even outside the history window. This tracks
individual values in recorded candidate settings. Defaults and untested combinations need
separate judgment. The suggestion adds no calls, changes no limits and carries no oracle data.
An accepted alternative resets patience as usual, so total runtime can increase.

**First measurement.** On iteration one, the real loop omits lower fidelity levels and uses
the normal full evidence policy. Starting with iteration two, the configured ladder is available
again. The trade-off is one fewer calibration example and potentially more work on bad initial
proposals. Enable this when small measurements cost nearly as much as full ones.

**Acceptance.** The minimum number of valid pairs applies even if pooled variance would permit
earlier acceptance. It defaults to one for compatibility. A provisional pass below this floor
requests more full pairs within budget. Set the floor to two or higher for noisy workloads.
The strong-effect shortcut already requires two own pairs. The ordinary pooled test can accept
one pair under historical settings.

The separate first-iteration experiment sets `evidence.stats.strong_effect_min_df: 1` and
`evidence.stats.strong_effect_sigma: 8.0` alongside the two-pair floor. In normal runs the
shortcut applies on every iteration. The pilot limited this arm to a single iteration.

**Review.** With adaptive statistics and routing enabled, the extended review schema accepts
a strict boolean `statistical_only`. Only an explicit true on `concerns` for an otherwise acceptable
candidate can trigger automatic confirmation. Mixed findings, missing flags, invalid output,
review failures and explicit human gates retain their existing behavior. No text classification
is involved. The review prompt receives the field definition via its JSON schema.

Confirmation appends fresh alternating full pairs to the same candidate and reference. It
checks the experiment fingerprint and measured GPU identities, excludes the historical variance
pool, retains the original per-look alpha and counts old pairs against the original cap. The
runtime persists the planned action before measuring so an interrupted pair can finish under
the same experiment IDs. A successful confirmation always needs a new review. Unresolved
statistical concerns at the cap reject the candidate and keep the incumbent. An ordinary
coordinator or human RETRY still starts a separate attempt. The tests cover that distinction.
No campaign-wide error guarantee is claimed across adaptive proposals and independent retries.

**ACP.** Within one run the gateway may pass the last successful coordinator session to the
same harness, working directory, model and effort. Each turn still gets a full authoritative
snapshot. The bridge negotiates resume/load, falls back to a new session if unavailable and
records actual continuation in `external_json.resumed_via`. Each call uses a fresh bridge
process. Session storage and retention depend on the harness. Reviewers and engineers do
not inherit this coordinator context. Orca is unchanged.

For read-only ACP roles, `harnesses.<name>.options.prefer_message_json: true` requests the
structured result in the final message. Existing result-file validation still works. If the
bridge supplies message IDs, only the last message is parsed. History replay during session
setup cannot supply a current result.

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

See [pilot protocol](phase10/PROTOCOL.md).

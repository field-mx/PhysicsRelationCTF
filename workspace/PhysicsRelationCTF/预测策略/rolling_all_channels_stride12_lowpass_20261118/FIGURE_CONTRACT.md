# Full-channel rolling-prediction attachment

Update the existing observations-and-PRCTF attachment from stride24 without
output smoothing to the established stride12 + shared validation-weighted
overlap + causal output lowpass policy. Keep all56targets and all4847testpoints.
No artificial missing observations: the three independent channel-dropout
experiments remain separate. No new training, model changes, seed search or
test-driven parameter choice. Reuse the frozen seed42 lowpass checkpoints'
existing stride12 forecast caches; equation features need not be recomputed
because model inputs are unchanged.

Backend: established Python/Matplotlib only. Style-only adaptation of the earlier
56-page attachment, one channel/page, physical units and full0..4846s timeline,
blue observations and coral PRCTF. Label output lowpass in the legend and the
stride/overlap policy in a small footer. Do not label it fixed96second-ahead
accuracy or attribute visual fit solely to the model without postprocessing.

Fit all channel horizon reliabilities with the exact existing procedure:
validation MSE averaged across CTF and PRCTF, isotonic nondecreasing error vs
lead, inverse(error+1e-8). Preserve the already frozen weights for the three
existing channels and verify that generalization reproduces them numerically.
Weights remain fixed on test. All1..96lead forecasts contribute. Initialize
the shared second-order causal0.05Hz/1HzButterworth output filter at each
model's first prediction; use neither future samples nor truth correction.

Locally retain both models' fused/filtered arrays and metrics for auditing;
publish only the approved finished56pagePDF and updated documentation/provenance.
Old source plots, raw industrial data, manuscript files and weights unchanged.
Back up the previously published attachment locally before replacing its
stable public path. Verify selected channels against the current no-gap
three-channel comparison, causal chunk filtering, all plotted samples, page
labels, source hashes, PDF font size, collisions and visual appearance on all
56pages. A multipage file has one scientific axes per page: per-page alignment
gate records single-panel applicability; do not claim a shared multi-panel grid.

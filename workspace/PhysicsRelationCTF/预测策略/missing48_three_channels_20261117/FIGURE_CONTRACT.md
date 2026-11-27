# Three-channel observation interruption

Question: with the same 48-second observation gaps and prediction-feedback rule,
how do frozen CTF and PRCTF forecasts change relative to their no-gap trajectories?

This is a prespecified stress test of four previously selected illustrative
intervals, not an independent or randomly sampled event benchmark. No advantage
is assumed. Keep negative results. The three selected telemetry channels are
simultaneously unavailable at each of four gap intervals; the remaining 53
channels stay measured. No training, tuning, topology change or seed search.

The existing observations are already causal-lowpass telemetry. Dropout is
simulated after that upstream preprocessing, at the model-input boundary.
There is no hidden sensor data or cached equation feature in the model inputs.
At each gap start, the model's own single raw 96-step forecast supplies the
first 48 missing inputs, in model-standardized units. It does not use the other
model, truth, overlapping averages or output-filtered predictions as feedback.
After resumption, do not backfill hidden past observations with newly revealed
truth. Two nearby gaps can therefore affect subsequent input windows.

Both models retain 96/96 history/horizon, updates every 12 seconds, all leads
1-96, frozen shared validation-derived weights and second-order causal 0.05 Hz
Butterworth output filtering at 1 Hz. Reference truth is never altered.

Figure: three stacked timeline panels, same channel order, blue observation,
gray CTF, coral PRCTF. Display the original test prefix 0-2880 s. Mark all four
48-second gaps on all three channels with subtle blue-gray shading. Preserve
the original a-d case locations. All 4847 test points are retained in source
arrays and full-test metrics. Use common axis limits with the original figure,
expanding only if a new trajectory would otherwise be clipped.

Export PDF, PNG and SVG separately from every old figure. Companion four-case
zoom uses the same simulations, not independently reset and stitched cases.
No bands or error bars: one fixed checkpoint pair, no replication claims.
Preserve plotting source, data, metrics, dropout mask, imputation forecasts,
actual inputs for rerun windows, and audit records. Render alignment/text/
collision checks and inspect every panel before delivery.

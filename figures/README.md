# Finished figure copies

Only author-approved finished figures are exported here. Manuscripts, reviewer
material, draft images, QA files and industrial source arrays are not included.

- `architecture/`: model overview, topology-to-attention mapping and physical
  message construction; unchanged in this update.
- `topology/`: directed industrial topology and attention mappings, expressing
  prior relationships rather than identified causal effects; unchanged.
- `industrial/raw_signal_overview.png`: the approved original-signal overview;
  unchanged.
- `industrial/selected_dynamic_intervals.{png,pdf}`: Figure 1 in the README.
  Byte-identical copies of the author's selected 2-by-2 illustration: four
  single-origin 96-second forecasts across three channels, each preceded by
  its complete 96-second observed history. CTF and PRCTF have identical inputs;
  there is no within-horizon update, overlap fusion, time shift or extra output
  smoothing. Cases (a)-(d) are selected post hoc from the test segment, not an
  event-wide benchmark or independently labeled operating-regime transitions.
  Local MSE reductions are 62.43-88.79%; TDI reductions are 36.16-91.85%.
- `industrial/rolling_prediction_application.{png,pdf}`: Figure 2 in the README.
  PRCTF-only application illustration over test elapsed 0-2880 seconds (2881
  observations), not the whole 4847-point test. History/horizon are 96/96 seconds;
  updates occur every 12 seconds. All lead-1-96-second forecasts are combined
  using inverse isotonic validation-MSE weights shared by the paired models.
  The PRCTF fused output receives second-order causal Butterworth filtering,
  cutoff 0.05 Hz at 1 Hz sampling, initialized from the first prediction.
  Gray/yellow boxes locate the Figure 1 examples; they do not restrict the
  observations available to the rolling model. No comparative claim is made
  from this postprocessed PRCTF-only figure. Its legacy source filename says
  "validation", but the figure actually shows a TEST prefix.
- Both new figures use the separate seed-42 low-pass experiment, whose training,
  validation and test observations were already causally filtered at 0.05 Hz.
  They are separate from the raw-data three-seed paper benchmark and released
  reference checkpoints. The local table applies only to Figure 1.
- `industrial/all_56_channels_truth_PRCTF_full_test.pdf`: UNCHANGED approved
  56-page attachment, one channel per page, all 4847 filtered test observations.
  It uses the earlier 24-second rolling updates and shared monotone inverse
  validation-error weighting over leads 1-96 seconds, without additional output
  filtering. This attachment has a different display policy from Figure 2.
- `industrial/lowpass_test_predictions.*` and
  `industrial/flow_block96_detail_and_full.pdf`: older flow/pressure illustrations
  retained as historical assets; replaced in the README showcase, not deleted.
- `hardware/`: previously approved acquisition-platform photographs; unchanged.

Exact finished-asset sources and hashes are in `manifests/figure_sources.json`.
Only the selected finished images and local aggregate metric table are added;
no industrial time-series arrays, manuscript files or new model weights are
published in this update.

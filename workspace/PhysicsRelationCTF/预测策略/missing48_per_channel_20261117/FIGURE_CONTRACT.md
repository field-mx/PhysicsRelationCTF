# Corrected channel-specific observation interruption

Three separate scenarios, not simultaneous dropout:

1. FT010304 alone: missing [96,144) seconds. All other 55 inputs are observed.
2. TT010403 alone: missing [1824,1872) and [1920,1968) seconds in one continuous
   scenario. All other 55 inputs are observed. The second gap can retain the
   first gap's prediction-filled history; no reset or retrospective truth fill.
3. PIC010306_PV alone: missing [192,240) seconds. All other 55 inputs observed.

Each plotted channel comes from its corresponding independent scenario. The
three displayed trajectories do not represent simultaneous three-channel
dropout. For each scenario and model, fill only its own unavailable input cells
with its raw forecast issued at the gap start, first48of96steps. Preserve all
non-missing inputs exactly. Recompute equation features from these input windows.

No training, tuning, seed selection or model modifications. Keep history/horizon
96/96, updates12seconds, frozen identical validation-derived overlap weights,
all leads1..96 and identical second-order causal Butterworth output filtering at
0.05Hz/1Hz. Truth is retained for scoring but is not visible in hidden inputs.

Use three stacked timeline panels over test0..2880s plus four case detail panels
with preceding96seconds for context. Gap shading appears only at the displayed
channel's designated missing times. Preserve the original plots and the earlier
misinterpreted simultaneous-dropout experiment. Save all4847testpoints, masks,
per-model and per-scenario forecasts, feedback values, metrics, protocol and QA.

The analysis is a single-seed exploratory stress test at four previously
selected intervals. Report unfavorable results and do not infer all-event
robustness or attribute all gains solely to a physical-equation interface.

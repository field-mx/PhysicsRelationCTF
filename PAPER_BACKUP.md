# PRCTF paper experiment backup

Snapshot assembled on 2026-11-27 from the server's PhysicsRelationCTF research
workspace. The reference is the 31-page PRCTF manuscript supplied for the
backup. The [file manifest](manifests/paper_backup_2026-11-27.json) records its
SHA-256, the server-relative source paths, and the checksums of the copied files.
The branch starts from publication commit `fc9011f`, which contains the model,
training and inference entry points, published checkpoints, configurations,
and three-dataset experiment summaries.

| Manuscript item | Archived evidence |
| --- | --- |
| Figure 7 and Table 9, single 96 s forecast | [Final figure](figures/industrial/selected_dynamic_intervals.pdf), [PNG](figures/industrial/selected_dynamic_intervals.png), [four-window rendering script and provenance](workspace/PhysicsRelationCTF/预测策略/four_selected_intervals_20261112), and [interval aggregates](workspace/PhysicsRelationCTF/预测策略/github_showcase_update_20261116/verification.json) |
| Figure 8 and Table 10, per-channel 48 s gaps, 12 s rolling forecasts | [Final figure](figures/industrial/paper_figure_08_missing48_rolling.pdf), [PNG](figures/industrial/paper_figure_08_missing48_rolling.png), [selected-window detail](figures/industrial/paper_figure_08_selected_windows.pdf), and [experiment, rendering and aggregate metrics](workspace/PhysicsRelationCTF/预测策略/missing48_per_channel_20261117) |
| Table 11, directional accuracy | [DA calculation, per-case results and 384-point pooled results](workspace/PhysicsRelationCTF/预测策略/directional_accuracy_20261118). The manuscript uses direction relative to the last observation before each interval. The archived script also computes adjacent-point MDA. |
| Tables 6–10, archived RMSE calculation | [Conversion script, aggregate values and LaTeX](workspace/PaperRewiev/revisions/2026-11-18_rmse_tables). The attached manuscript reports RMSE in Tables 6–8 and MSE in Tables 9–10. The archived conversion also computes RMSE for Tables 9–10. |
| Full 56-channel application attachment | [Finished 56-page figure](figures/industrial/all_56_channels_truth_PRCTF_full_test.pdf) and [12 s fusion and causal low-pass attachment code](workspace/PhysicsRelationCTF/预测策略/rolling_all_channels_stride12_lowpass_20261118). This application plot uses the complete test timeline with no simulated missing observations. |

Supporting scripts retain the original directory structure under
`workspace/PhysicsRelationCTF/`. They include the earlier three-channel dropout
helper, validation and fusion scripts, low-pass training code and rolling
inference code. The [publication reproducibility guide](REPRODUCIBILITY.md)
covers existing model and benchmark entry points. The newer industrial scripts
require the server-side research inputs, seed-42 low-pass checkpoints and
caches referenced in their source, plus the local plotting QA helper for some
renderers. The branch contains source, finished figures and aggregate results.

## Verification

The archived source files were checked against the manifest. The DA script
reproduced the per-case and pooled CSVs byte for byte using the original
server inputs. The RMSE conversion reproduced the archived Tables 6–10
LaTeX byte for byte. All 21 pretrained inference tests passed across the
industrial, LBNL and TEP datasets on CPU.

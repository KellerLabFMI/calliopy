# Errors in calliope that calliopy corrects

calliopy corrects errors of the MATLAB code (calliope r2003), so its results differ from MATLAB in the
cases below. The MATLAB code itself is not changed. Use this list when results of the two are compared,
and to judge older results that were made with MATLAB.

Each entry says what goes wrong in MATLAB and when. New errors are added here in the same pull request
that corrects them. Errors that only made MATLAB stop with a message are in the docstrings
(*Differences from MATLAB*) and in `matlab_map.csv`.

## Corrected

| MATLAB file | What goes wrong in MATLAB, and when | Corrected |
|---|---|---|
| `21_Analysis/register_exp_avgplanes.m` | **Average z-planes:** with four layers the average is `d1 + d2 + d3 + d4/4`, so the fourth layer counts only a quarter, and bright pixels are cut off at the limit of int16. | 2026-12-30 |
| `21_Analysis/register_exp_downsample.m` | **Downsample in time:** if the number of frames is not a multiple of the frames to average, the last frames get no shift. | 2026-12-30 |
| `21_Analysis/register_exp_fixoutliers.m` | **Fix outliers:** with several layers and one channel, the new template is not saved; the adata file keeps the old one. | 2026-12-30 |
| `99_Archive/Behavior/get_lick_times.m` | **Lick times from video:** only the first shutter opening is used, so in an experiment with several stacks the times are wrong from the second stack on. | 2026-12-30 |
| `24_ProjMeta/generate_proj_meta.m` | **Lick with several layers:** each layer gets the values at the frames of all layers instead of its own. | 2026-12-30 |
| `05_LoadData/get_iframe_times.m`, `99_Archive/Behavior/get_lick_times.m` | **Camera image times:** milliseconds are added to aux samples, which is right only if the aux data were recorded at 1000 Hz. | 2026-12-30 |
| `24_ProjMeta/generate_proj_meta.m` | **Eye and tongue video in metafiles:** an experiment without a video gets the values of the experiment before it, without a message. | 2026-12-30 |

## Open: error or intended?

calliopy calculates these as MATLAB does until somebody who knows has decided. The rows of
`matlab_map.csv` whose notes say "suspected bug" are being gone through and will be moved to one of the two lists.

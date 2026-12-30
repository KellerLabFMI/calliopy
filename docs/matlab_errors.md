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
| `04_Calliope/updateScoreSheet.m` | **Late observation warning:** the warning looks at the last two scores and the still empty new column instead of the last three observations, so weekly checks can be allowed after two scores of 0, or never. | 2026-12-30 |
| `04_Calliope/checkScoreSheetMouse.m` | **Weekly score checks:** days without an observation count as days with a score of 0, so a mouse can be on weekly checks although its last scores were not three times 0. | 2026-12-30 |
| `11_TwoPhoton/tpi_adata_check.m` | **Two-photon check, ROI similarity:** with several layers the ROI positions of each layer overwrite those of the layer before, so mostly the last layer is checked and a shift in the others is not found. | 2026-12-30 |
| `11_TwoPhoton/tpi_alignment_visualize.m` | **Two-photon check, figures:** the two figures are swapped: low ROI similarity shows the activity, low activity similarity shows the ROIs. | 2026-12-30 |
| `11_TwoPhoton/online_response.m` | **Online response:** always calculates with four layers, so for any other number of layers the images and times are mixed. | 2026-12-30 |
| `08_RoiQuest/+utils/Roi_wf.m` | **Widefield ROIs from red to green:** ROIs of more than one pixel are moved in the wrong direction between the two channels. | 2026-12-30 |
| `08_RoiQuest/+utils/Roi_wf.m` | **Comparing widefield ROIs:** two ROIs with the same number of pixels count as equal if their pixel numbers have the same sum. | 2026-12-30 |
| `08_RoiQuest/+utils/wfSaveRois.m` | **Saving ROIs of two-channel widefield:** the mark that the activity has to be calculated again is written to variables with a wrong name, so old activity still counts as calculated after the ROIs were changed. | 2026-12-30 |
| `08_RoiQuest/+utils/saveRoisChronic.m` | **New ROIs in a chronic series:** a new ROI that falls outside the image of one recording is left out there, so the ROI numbers no longer match between the recordings. calliopy saves nothing and names the ROI. | 2026-12-30 |
| `08_RoiQuest/+utils/saveRoisChronic.m` | **Check figure of new ROIs:** the panel of the original recording has the title of the last one. | 2026-12-30 |
| `08_RoiQuest/+clbk/autoAdjustRois.m` | **Automatic ROI matching, local only (shift key):** the global shift that should be ignored still decides whether an ROI is outside the image, so ROIs are left where they are. ROIs that touch row or column 0 are not found to be outside. | 2026-12-30 |
| `08_RoiQuest/+clbk/getInfoFromAData.m` | **Valid area in RoiQuest:** the border lost by registration is taken from the first layer and used for all layers. | 2026-12-30 |
| `08_RoiQuest/+gfx/adjustImgContrast.m` | **Custom contrast:** the upper limit is calculated from 0 instead of from the darkest pixel, so the white slider is wrong for images that do not start at 0. | 2026-12-30 |
| `08_RoiQuest/+clbk/contrastSliderChanged.m` | **Contrast sliders:** moving a slider sets the filtered image back to the old filter, and the image of the original recording keeps its contrast. | 2026-12-30 |
| `08_RoiQuest/+utils/Roi.m` | **Colour of ROIs without a type:** they get one label alone and another one, that of type 11, together with other ROIs. | 2026-12-30 |

## Open: error or intended?

calliopy calculates these as MATLAB does until somebody who knows has decided. The rows of
`matlab_map.csv` whose notes say "suspected bug" are being gone through and will be moved to one of the two lists.

| MATLAB file | What it does | Question |
|---|---|---|
| `04_Calliope/checkScoreSheetMouse.m` | **Gaps in a score sheet:** the code that should flag gaps between earlier observations never does, because it subtracts the wrong dates. Only the time since the last observation counts. | If corrected, a mouse with one gap stays flagged for good. Should earlier gaps be flagged? |
| `08_RoiQuest/+utils/saveRoisChronic.m` | **New ROIs of a chronic series in the recording where they were drawn:** they are saved at the automatically matched place, which can differ by some pixels from where they were drawn. | Should they stay where they were drawn? |

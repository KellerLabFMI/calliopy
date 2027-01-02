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
| `12_Widefield/register_wid.m` | **Two-channel widefield, map between the channels:** it is calculated in the wrong direction, so the offset between ch525 and ch610 is doubled instead of removed. It is wrong in every first experiment of a two-channel site that was registered automatically. Adata files that exist keep it until it is calculated again in Check registration. | 2026-12-30 |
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
| `11_TwoPhoton/tpi_adata_check.m` | **Two-photon check, second channel:** activity that was calculated on the second channel is compared with the images of the first, so the check of a good experiment fails. | 2026-12-31 |
| `11_TwoPhoton/tpi_adata_check.m` | **Two-photon check, checking again:** a second check changes the status in ExpLog, but the adata file keeps the result of the first one, so the two can disagree. | 2026-12-31 |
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
| `21_Analysis/WF_corrmat.m`, `WF_corrmat_matrix.m`, `WF_LesioningROIs.m`, `WF_seedcorr.m` | **Median division of widefield activity:** stacks are taken one frame too early from the second stack on, the last frame of the recording is dropped, and the division comes after the choice of frames, so with excluded stacks or frames the stack borders are wrong. | 2026-12-30 |
| `21_Analysis/WF_corrmat.m`, `WF_corrmat_matrix.m`, `WF_LesioningROIs.m`, `WF_seedcorr.m` | **One comment for several stacks:** if a recording has one text for all its stacks, choosing that text takes only the first stack. | 2026-12-30 |
| `21_Analysis/WF_corrmat_ROI_filter.m` | **Leaving out ROIs from correlation matrices:** with matrices of 824 ROIs the ROIs that are left out are two off, and the last six rows are always dropped. | 2026-12-30 |
| `21_Analysis/WF_corrmat_ROI_filter.m`, `WF_corrmat_plot.m` | **Correlation against distance:** when the matrix holds only a selection of the ROIs, the distances of the first ROIs are used instead of those in the matrix. | 2026-12-30 |
| `21_Analysis/WF_corrmat_matrix.m` | **Correlation between regions:** ROIs without an acronym or name are removed before the positions are looked up, so all later ROIs get the activity of another ROI. | 2026-12-30 |
| `21_Analysis/WF_findLowCorrcoef.m` | **Counting low correlations:** the zeros on and above the diagonal are counted too when 0 is in the chosen range, which adds the number of ROIs + 1 to every ROI and timepoint. | 2026-12-30 |
| `21_Analysis/WF_findLowCorrcoef.m` | **Low correlations, chosen timepoints:** the first timepoints are used, whichever were chosen. | 2026-12-30 |
| `21_Analysis/WF_commodore.m` | **Power over time:** with exactly one time window the result has one column per recording instead of their mean; a recording without a timepoint shortens that timepoint for all others; a stack of exactly 401 frames counts a frame that is not in the data. | 2026-12-30 |
| `12_Widefield/calc_widefield_act.m` | **Activity of two-channel widefield:** the mark "activity calculated" is written to a new variable instead of those of the two channels, where other code looks for it. | 2026-12-30 |
| `12_Widefield/get_frame_times_widefield.m` | **Widefield frame times at the end of a month:** a recording that runs over midnight from one month to the next gets frame times that are off by a month. | 2026-12-30 |
| `12_Widefield/ROItemplate_library` | **ROI grid templates:** the grid is moved away from lambda instead of onto it if the closest line lies below lambda. The shipped templates are not affected. | 2026-12-30 |
| `12_Widefield/ROItemplate_library/Build_code/ROItemplate_generate_only_eeg_electrode_positions_lambda_bregma.m` | **EEG electrode template:** only the first electrode ROI gets a type, the others stay empty. | 2026-12-30 |
| `12_Widefield/ROItemplate_library/Build_code/ROItemplate_generate_14ROIs_cortex_lambda_bregma.m`, `ROItemplate_generate_grid_plus_eeg_circles_lambda_bregma.m` | **Texts in ROI templates:** the right anterior cingulate area is described as left, and the templates name another generator as their source. | 2026-12-30 |
| `13_OII/analyzeOII_Fourier.m` | **Intrinsic imaging, min/max normalisation:** it divides before it subtracts and takes the limits per column instead of per frame, so the frames are hardly normalised. | 2026-12-30 |
| `13_OII/analyzeOII_Fourier.m` | **Saving intrinsic imaging maps:** an existing adata file is replaced, and everything else in it is lost. | 2026-12-30 |
| `01_DataManagement/save_adata.m` | **Saving to an existing adata file with save_adata:** it should add to the file but does not find it (it looks without `.mat`) and writes it anew, so all other variables are lost. | 2026-12-30 |
| `24_ProjMeta/pm_expids.m` | **ExpIDs of chosen sites:** the choice of sites is ignored and all sites are returned. | 2026-12-30 |
| `20_MetaData/act2mat.m` | **Spikes and FISSA activity from act2mat:** both are always 0. | 2026-12-30 |
| `24_ProjMeta/preprocess_widefield_activity_for_proj_meta.m` | **Two-channel widefield in metafiles:** of an experiment with several stacks only as many frames as the shortest stack has are kept. | 2026-12-30 |
| `24_ProjMeta/assign_processed_aux.m` | **Triggers extended to 200 ms:** a trigger shortly before the end makes its trace longer than the recording. calliopy no longer makes these traces (see *Short pulses in metafiles*). | 2026-12-30 |
| `24_ProjMeta/generate_proj_meta.m` | **Aux channels that differ between stacks:** this should stop the metafile, but does so only with a single channel; otherwise the channels get the names of the first stack. | 2026-12-30 |
| `24_ProjMeta/generate_proj_meta.m` | **Data of the experiment before in metafiles:** data that an experiment does not have are taken from the experiment before it, without a message. | 2026-12-30 |
| `24_ProjMeta/generate_proj_meta.m` | **One ROI per layer in metafiles:** if every layer has exactly one ROI this counts as "no ROIs", and the activity is left out. | 2026-12-30 |
| `24_ProjMeta/hEEG_proj_meta.m` | **Human EEG metafiles, folder:** the folder of the wrong experiment is used when a site before has several experiments. | 2026-12-30 |
| `24_ProjMeta/hEEG_proj_meta.m` | **Human EEG metafiles, eye tracking only:** after one site with eye tracking only, all later sites are treated the same way. | 2026-12-30 |
| `10_Behavior/find_saccades.m` | **Pupil values of short eye videos:** with fewer frames than pixels per side there is one value per pixel instead of one per frame. | 2026-12-30 |
| `21_Analysis/register_exp_avgplanes.m` | **Average z-planes with a moving average over frames:** each frame gets the shift of a much earlier frame (frame 100 that of frame 25 when averaging 4). | 2026-12-30 |
| `22_Plotting/ROIs2image.m` | **ROI image without a template:** drawing stops after as many ROIs as are selected, so the others are missing. | 2026-12-30 |
| `22_Plotting/cmap_centered.m` | **Centred colormap:** white is not quite white, because the colours are divided by 256 instead of 255. | 2026-12-30 |
| `06_Library/get_stackid.m` | **StackIDs with a leading zero:** the number is read as octal, so 0123 becomes 83. | 2026-12-30 |
| `01_DataManagement/getFiles.m` | **Newest and oldest files together:** the number of newest files is used for both. | 2026-12-30 |
| `05_LoadData/load_exp.m` | **Loading ROIs together with images:** the ROIs (and OWL data) are not returned when two-photon images are loaded too; with a second channel the shifts are missing as well. | 2026-12-30 |
| `02_ExpLog/read_info_from_ExpLog.m` | **Second widefield channel:** only the file of the last stack is listed. | 2026-12-30 |
| `02_ExpLog/qexp.m` | **Searching ExpLog with qexp, values:** shorthands are also replaced in the values searched for, so a search for a value that ends in `proj`, `loc` or `acode` looks for something else. | 2026-12-30 |
| `02_ExpLog/qexp.m` | **Searching ExpLog with qexp, mouse:** a filter on `mouse` is ignored. | 2026-12-30 |
| `02_ExpLog/qexp.m` | **Searching ExpLog with qexp, table output:** the second output marks the rows with long comments instead of the rows found. | 2026-12-30 |
| `21_Analysis/ftfil.m` | **Fourier filter:** data with more rows than columns come back transposed. | 2026-12-30 |
| `20_MetaData/cb_plugin_M1.m` | **Cell browser plugins:** of values with several rows, such as the pupil position, the rows are mixed in the traces. | 2026-12-30 |
| `21_Analysis/WF_commodore.m`, `WF_corrmat_plot.m`, `WF_corrmat_ROI_filter.m`, `WF_corrmat_matrix.m`, `WF_LesioningROIs.m`, `WF_plotCorrChangeInteractive.m` | **Grid of widefield files with 824 ROIs:** rows 3 to 820 are taken as the brain grid, whatever the names in `ROIinfo` say. If the reference points or corners come after the grid, two ROIs of the grid are missing and two others are used instead, and every value belongs to the ROI two places further. | 2026-12-31 |
| `21_Analysis/WF_trimStackFrames.m` | **Trimming stacks, more than 818 ROIs:** the first 818 rows are kept, so if the reference points come first, they stay and the last ROIs of the grid are lost. | 2026-12-31 |
| `21_Analysis/WF_trimStackFrames.m` | **Trimming stacks, other traces:** only the activity and ten named traces are cut. All others (e.g., rewards, optogenetic stimulation) keep their full length and no longer match the activity. | 2026-12-31 |
| `21_Analysis/WF_bandpass.m` | **Band-pass filter of widefield activity:** the frame rate is calculated as if the auxiliary recording always had 10,000 samples/s. With 1,000 a band of 0.2 to 8 Hz is in fact 0.02 to 0.8 Hz. The rate of the first recording is also used for all others. | 2026-12-31 |
| `24_ProjMeta/assign_processed_aux.m` | **Speed in virtual reality and triggers extended to 200 ms:** both assume 1,000 samples/s. At 10,000 the trigger is extended by only 20 ms, and the speed is filtered at 100 Hz instead of 10 Hz and smoothed over 0.1 s instead of 1 s. | 2026-12-31 |
| `24_ProjMeta/generate_proj_meta.m`, `05_LoadData/load_exp.m` | **Sampling rate of several stacks:** the rate of the first stack is used for all stacks of an experiment, without a message if they differ. calliopy makes no file then and names the stacks. Metafiles of MATLAB do not say their sampling rates. | 2026-12-31 |
| `get_vel_ind_from_adata.m`, `pulsed_to_continuous.m`, `get_iframe_times.m`, `get_lick_times.m`, `EEG_check_gratings.m`, `WF_commodore.m`, `wid_show_stack_drift.m`, `online_retinotopy.m` | **Assumed rates:** 1,000 samples/s (`EEG_check_gratings`: 10,000) or 100 images/s are used if no rate is given, or always. For recordings with another rate, filters, windows, and times are off by the same factor. calliopy reads the rate from the files, or asks for it. | 2026-12-31 |
| `24_ProjMeta/lab_note_page_get.m` | **Lab notes in metafiles:** every page whose name contains the mouse ID is taken, so a mouse also gets the pages of another one whose ID begins the same (`_155` and `_1553` of the same day). | 2026-12-31 |
| `24_ProjMeta/generate_proj_meta.m` | **Short pulses in metafiles:** each trace keeps only its value at the time of each frame, so a pulse of a reward, light, or trigger that lies between two frames is lost. How many are lost depends on the frame rate per layer: of pulses of 10 ms, about 85 % at 15 frames/s. In calliopy every pulse covers at least one sample, so it does not make the lengthened traces (`_extended`, `_cont`, envelope of `StimulationPower`). | 2026-12-31 |
| `24_ProjMeta/pm_info.m` | **Number of ROIs in the summary of a metafile:** widefield files with two channels (`act_ch525`, `act_ch610`) are listed with 0 cells, because only `act` is counted. | 2027-01-01 |
| `05_LoadData/readini.m`, `05_LoadData/parse_ach.m` | **Details in `.ach` and `.ini` files:** a line below a tag that has a value itself is lost without a message (`auxrec.channel0.description` below `auxrec.channel0`, `pmt.1.hv.set` below `pmt.1.hv`), and so are names with brackets (`VR_controller.PSduration[s]`). It concerns descriptions and settings; channel names, traces, sampling rates, and the number of layers are read correctly. calliopy keeps these lines in `details`. | 2027-01-01 |
| `21_Analysis/act2spks.m` | **Spikes of cells without activity:** a cell whose activity is only NaN gets a spike rate of 0 instead of NaN. | 2027-01-02 |
| `12_Widefield/calc_widefield_act.m`, `24_ProjMeta/generate_proj_meta.m` | **Two-channel widefield, cameras with different numbers of images:** the stacks of each camera are joined one after the other. If one camera took an image more or less in a stack, the activity of ch610 is shifted by it against ch525 and the auxiliary traces in all later stacks (one image is 10 ms at 100 Hz). To recognize it: the two `.wid` files of a stack that is not the last one have different sizes. In a metafile with several stacks, different lengths of `act_ch525` and `act_ch610` are a sign of it, but equal lengths do not exclude it, because differences can cancel out. Metafiles of calliopy made before this date have the same error; those made since have `filled_frames_ch610`. Adata files are right, each channel for itself. | 2027-01-02 |

## Different on purpose, not an error

- `11_TwoPhoton/tpi_adata_check.m`, `12_Widefield/wid_adata_check.m`: the adata check compares the mean over all ROIs (of a layer) with
  the raw data, as a second approximation with other code than that which calculated the activity. calliopy does the same with code of
  its own (`app/_second_look.py`), and also compares each ROI in 1000 random frames, because one wrong ROI hardly changes the mean.
  So an experiment that passed in MATLAB can fail here (2026-12-31).

## Open: error or intended?

calliopy calculates these as MATLAB does until somebody who knows has decided.

| MATLAB file | What it does | Question |
|---|---|---|
| `04_Calliope/checkScoreSheetMouse.m` | **Gaps in a score sheet:** the code that should flag gaps between earlier observations never does, because it subtracts the wrong dates. Only the time since the last observation counts. | If corrected, a mouse with one gap stays flagged for good. Should earlier gaps be flagged? |
| `08_RoiQuest/+utils/saveRoisChronic.m` | **New ROIs of a chronic series in the recording where they were drawn:** they are saved at the automatically matched place, which can differ by some pixels from where they were drawn. | Should they stay where they were drawn? |
| `10_Behavior/find_saccades.m` | **Movement of the face in eye videos (`facial_mov`):** only pixels that get brighter count, because the video is stored as whole numbers without a sign. | Should pixels that get darker count too? |
| `10_Behavior/find_saccades.m` | **Pupil diameter (`pupil_diam`):** the value is the radius. | Should it be the diameter, twice the value? |
| `21_Analysis/ftfil.m` | **Low-pass filter:** the frequency next to the limit is removed only on one side of the spectrum, so it stays at half its size. The effect is very small, but it is in every filtered running speed. | Correct it, or keep it so that velocities can be compared with MATLAB? |
| `21_Analysis/WF_corrmat_matrix.m` | **Region names:** they match as parts of names, so `SSp` also takes `SSp-bfd` and all other parts of it. | Intended? |
| `24_ProjMeta/generateMetaInfo.m` | **Comment column of the MetaInfo table:** it is filled with the analysis code. | Should it hold the comment? |
| `05_LoadData/load_exp.m` | **Sampling rate from the `.ach` file:** the header of the `.lvd` file has it too, and can differ slightly (2,000 against 2,000.1). | Should the header count for the frame times as well? |
| `21_Analysis/act2spks.m` | **Spike estimation at other frame rates:** the networks are those for 15 frames/s per layer, whatever the recording has. At other rates the size and times of the estimated spikes are less reliable. calliopy says so in the log. | Should recordings with another rate get networks for their rate, or no spikes? |

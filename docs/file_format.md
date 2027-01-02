# The files that calliopy writes

New adata files (`Adata-S1-T<ExpID>.h5`) and metafiles (`<project>_M<number>.h5`, in the window called merged datasets; older ones `<project>_<codes>_meta.h5`) are plain HDF5.
Files made before that are MATLAB v7.3 MAT-files (`.mat`). calliopy reads both and returns the same
values for both. It never converts a MAT-file, and an adata file that exists as `.mat` stays `.mat`
when something is saved into it. If an experiment has both, the `.h5` file is used.

In calliopy, use `load_adata`, `load_metafile`, `load_metafile_records` and `load_mat`. This page is for
everybody who reads the files with something else.

## Layout

| Value | In the file |
|---|---|
| numeric or logical array | dataset with the shape it has in Python: `act` is `[nUnits x nFrames]` |
| single number | scalar dataset |
| text | scalar string dataset (UTF-8) |
| struct | group with one object per field |
| struct array, such as `ROIs`, `meta_info`, `ROIinfo` | group with one column per field |
| cell array | one column, with the attribute `shape` |
| `proj_meta` and `rd` | group with one group per element, named by its 0-based index: `proj_meta/0_1/rd/0_2/act` is MATLAB's `proj_meta(2).rd(1,3).act` |

A column holds one value per element. Its form depends on the values:

- **All of the same type and shape:** one dataset with the elements along the first dimension.
  `ROIs/activity` is `[nROIs x nFrames]`. Dimensions of length 1 are left out; the attribute
  `item_shape` is the full shape of one element.
- **The same type, but different shapes:** a group. Element `i` (from 0) is
  `values[offsets[i]:offsets[i+1]]`, in row-major order, with the shape `shapes[i]`. ROI `indices` are
  stored like this.
- **Anything else:** a group with the elements `0`, `1`, ...

The attribute `kind` says which form it is (`column`, `table`, `ragged`, `list`, `records`, `sparse`), and
`shape` is the size of the struct or cell array; its elements are in row-major order. The attribute
`calliopy_format` of the file is the version of this layout (1). Arrays of 4 kB and more are compressed
with gzip and shuffle, in chunks of up to 32 units x 8192 frames. Both filters are part of HDF5.

**Stored index values are 1-based**, as in the MAT-files: ROI `indices` are MATLAB's linear (column-major)
indices into the image.

The variable `history` of an adata file is a text with one JSON object per line, one for each change: who, when,
with which version, the step, its settings and the variables. `calliopy.io.read_history` reads it.

## What is in a merged dataset

A merged dataset made in the window has two more variables beside `proj_meta`, both text:

- `description`: for people. An optional sentence on what the file is for, then what calliopy worked out: mice, exp group codes, which
  experiments had which treatment at which time point, data, rates, and what is not stated.
- `facts`: the same as JSON, `{path: {value, source, confirmed_by}}`. `confirmed_by` is null, because nobody has confirmed them when the file is
  made. A term that the lab has defined also has `definition`. Paths are, e.g., `groups.<code>`, `conditions.<treatment>`, `variables.act`,
  and `recordings.<ExpID>` with the mouse, site, code, date, channels, and fields of that experiment.

Two-channel widefield recordings (`rd`) have `filled_frames_ch610`: the numbers of the images, starting at 1, that the second camera does not have.
There `act_ch610` has the value of the image before. The other images of the two channels were matched in each stack, by their times, so column `k`
of `act_ch525` and `act_ch610` is the same moment. An adata file has the times of the second camera in `meta_info_ch610`, like those of the first
in `meta_info`. A file without `filled_frames_ch610` was made before this, or the times were not known.

## Sampling rates

Every recording in a metafile (`rd`) says its rates, in Hz. Files made by MATLAB, or by calliopy before 2027, do not have them.

- `aux_rate_hz`: samples/s of the auxiliary recording. `frame_times` and `lickTimes` are numbers of these samples, starting at 1.
- `frame_rate_hz`: images/s of one layer, i.e., of `act`. Only in recordings with images.
- `trace_rate_hz`: samples/s of the traces from the auxiliary channels, e.g., `Running`. With images it is the frame rate.

A pulse in these traces (e.g., rewards, air puffs, optogenetic stimulation) covers at least one sample. If it lies between two samples, it is at the
later one, with its median height. Files made by MATLAB, or by calliopy before 2027, lack such pulses.

These traces have the plain name of their channel. Files made by MATLAB have lengthened ones instead, which calliopy does not write:

| MATLAB | calliopy |
|---|---|
| `<name>_extended` (rewards, air puffs: 200 ms after each onset) | `<name>`, e.g., `Reward` |
| `<name>_cont` (stimulation: one block for each train) | `<name>`; `calliopy.projmeta.pulsed_to_continuous(trace, trace_rate_hz)` makes blocks |
| `StimulationPower` as a line from pulse to pulse (one project) | `StimulationPower`: the height during each pulse, 0 between them |

A new adata file has `aux_rate_hz` and `frame_rate_hz` too, with one value for each stack (`1 x nStacks`). NaN: there is no image file, or no file says
the rate. Adata files that were made before do not get them.

## Reading without calliopy

```python
import h5py

with h5py.File("FILE") as f:
    act = f["proj_meta/0_0/rd/0_0/act"][()]        # units x frames
    trace = f["ROIs/activity"][1]                  # the activity of the second ROI
    at = f["ROIs/indices/offsets"]
    indices = f["ROIs/indices/values"][at[1]:at[2]]  # its pixels
print(act.shape, len(trace), len(indices))
```

MATLAB cannot open the files with `load`. It reads the arrays with `h5read`, with the dimensions in
reverse order: `act = h5read(file, '/proj_meta/0_0/rd/0_0/act')'`.

## Cells that are not there in every recording

All recordings of a two-photon site have the same ROIs in the same order. These fields of `ROIs` are new in
calliopy; a file without them is read as `present` = 1 and `doubtful` = 0.

- `present`: 0 if the cell cannot be seen in this recording. Its `activity` is NaN, and its outline is where it
  would be. In metafiles `ROIinfo` has this field, and `calliopy.projmeta.rois_on_all_days(rd, layer)`
  says which cells are there at all time points.
- `doubtful`: 1 if nobody has checked yet that it is the same cell in this recording.
- `channel`: only in recordings with two channels: 1 or 2, the channel on whose images the ROI was selected. The pixels are for
  both channels. A file without it is read as 1.

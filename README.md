# calliopy

Keller lab core code for data management, preprocessing and analysis: a Python port of calliope.
Currently under porting.

## Install

From a clone of this repository, with [uv](https://docs.astral.sh/uv/):

```
uv sync
```

This creates `.venv` with calliopy (editable) and the dev tools. To use it in another environment:

```
pip install git+https://github.com/KellerLabFMI/calliopy
```

Some packages are needed only by some functions, and are installed as extras:

| Extra | Package | Needed for |
|---|---|---|
| `xlsx` | openpyxl | reading and writing score sheets (`calliopy.twophoton`, the Mice tab of `calliopy.app`) |
| `video` | Pillow | preprocessing overhead-camera videos in Motion-JPEG (`.avi`), for example from the calliopy window |
| `gui` | PySide6-Essentials, pyqtgraph, imageio-ffmpeg | all windows: calliopy, RoiQuest, the viewers and the data viewer, and its videos (MP4) |

`uv sync --all-extras` installs all of them in a clone. In another environment:

```
pip install "calliopy[xlsx,video,gui] @ git+https://github.com/KellerLabFMI/calliopy"
```

## Start the calliopy window

On Windows, double-click `calliopy.bat` in the clone. It needs [uv](https://docs.astral.sh/uv/) and gets the packages at the
first start. `CALLIOPY_RAW_DATA_DIR`, `CALLIOPY_ADATA_DIR` and `CALLIOPY_EXPLOG` say where the data are; so do the options of
`uv run python -m calliopy --help`, which starts the window on other systems.

Windows shows no icon of its own for a `.bat` file. The first start therefore makes a shortcut `calliopy` in the same folder,
which has the symbol of calliopy and starts the same file. The symbol is the wings of a hummingbird (`src/calliopy/symbol.py`):
they open and beat once while the program is loaded, and rise once more and fold at the end. A click ends the animation.

A lab can keep the settings and a log of each person in one folder for all its computers: `Site(user_dir=...)` in `calliopy.app`. The
Log panel then shows what the same person did before.

If the window stops responding or calliopy closes by itself, it keeps what it was doing: the last steps, and where in the code it
was. This goes into the log of the person. The next start says so and offers "Report a problem" with the text filled in, without
folders, people, mice and experiments. Nothing is sent before the person sends it on GitHub.

A lab with its own settings, or with one installation for many accounts, puts a folder `.calliopy` with a file `start.cmd`
beside the clone. `calliopy.bat` then only calls that file, with the same arguments.

## Copy new recordings into the raw data

With `Site(recordings=...)`, the folders of the recording computers, the Data tab begins with Primary backup and Check backup. New
recordings then have the stage "not backed up", and the steps after it are gray until their files are copied. A person starts it.
calliopy looks on all recording computers, names those that it would copy from, and the person says first that nobody is recording there.
Files are only added, each copy is compared, and nothing is replaced. A computer that cannot be reached
is named and holds up nothing.

Check backup answers whether everything on the recording computers is in the raw data. It goes through all recordings there, of all
users, whatever is selected, and lists what is missing or differs, with a button to copy what is missing. Computers that cannot be
reached are named as not checked.

## Look at a recording

Load on the Data tab opens the files of the selected types in the data viewer: the images and the aux traces move together,
text files have a tab of their own. A bar shows how far the opening is, also in the list of jobs.
The viewers close with calliopy. Playback goes on from the beginning at the end. It also opens by itself, with any number of files:

```
uv run --all-extras python -m calliopy.dataviewer S1-T1234.lvd S1-T1234_ch525.bin S1-T1234.eye
```

Playback reads the next two seconds ahead, at most 30 images per second of each file and about 400 MB. If the disk or server is
too slow it leaves images out at regular distances, and the time goes on; what is shown when it stops is the exact image. With the
mouse on "Play" you see how smooth the last playback was.
The space bar plays, the arrow keys step by one frame, with Shift by ten.

- **Registered images:** two-photon images are shown as the registration in the adata file moves them. Load finds that file;
  by hand give `--adata FILE --stacks ID,ID,...`. View > "Show unregistered images" shows them as recorded.
- **Areas:** after "Add area", drag from corner to corner on an image. The mean of the area in every frame is drawn above
  the aux traces, again after each move. The line first goes through some images of the whole recording and gets more exact while the
  others are read; until then the area is called "rough" in the table. At the end every pixel of every image is in it. "Clear areas" removes them all.
- **Contrast:** set once for the whole recording, the same for all layers of a channel. "Contrast" shows the histograms, on
  which it can be changed for each image.
- **Proportions:** two-photon images are shown as squares; View > "Two-photon images as squares" off shows their pixels.
- **View menu:** the average of all frames, and the first against the last frames.
- **Export menu:** the image as shown (PNG), its values (TIFF), the activity of the areas (CSV), and a video (MP4, H.264).

The files of the recording are never changed.

## See what the cells of a merged dataset respond to

"Cell responses" on the Merged datasets tab opens a window with one heat map for each event in the recordings (stimuli, air puffs,
start of running, each grating): a row is the average response of one cell or ROI, in the same order everywhere. It also opens by itself:

```
uv run --all-extras python -m calliopy.responses FILE
```

- **Order:** a click on the name of an event sorts the cells by their response to it. The order comes from one half of the events and
  the heat map from the other half, so that noise does not look like a response.
- **One cell:** a click on a row, or the arrow keys, show its average, each single event, its recording with the behavior, and where it is.
- **Choices:** site, time point, session, running or sitting, and the signal (activity, activity without neuropil, spikes).

"Help" (F1) lists what the keys and the mouse do. The file is only read. Datasets without cells or ROIs (EEG) are not shown.

## Develop

```
uv sync --all-extras # with openpyxl, otherwise the score sheet tests are skipped
uv run pytest        # tests
uv run ruff check .  # lint
```

The version is taken from git tags (e.g. tag `v0.1.0` gives version `0.1.0`).

## Porting progress

Coverage of calliope (MATLAB, revision r2003) by calliopy, counted in `.m` files and computed
from `docs/matlab_map.csv`. Last updated: 2027-01-02.

**Overall: 302 of 382 MATLAB files (79.1 %).**

| Folder | MATLAB files | Ported | Elsewhere | Deferred | Not ported | Not started | Coverage |
|---|---|---|---|---|---|---|---|
| `01_DataManagement` | 30 | 12 | 1 | 1 | 16 | 0 | 43.3 % |
| `02_ExpLog` | 21 | 14 | 2 | 3 | 2 | 0 | 76.2 % |
| `03_Network` | 2 | 1 | 0 | 0 | 1 | 0 | 50.0 % |
| `04_Calliope` | 21 | 17 | 0 | 2 | 2 | 0 | 81.0 % |
| `05_LoadData` | 32 | 26 | 0 | 2 | 4 | 0 | 81.2 % |
| `06_Library` | 21 | 9 | 3 | 1 | 8 | 0 | 57.1 % |
| `07_ViewStack` | 3 | 3 | 0 | 0 | 0 | 0 | 100.0 % |
| `08_RoiQuest` | 90 | 88 | 2 | 0 | 0 | 0 | 100.0 % |
| `09_Plugins` | 4 | 0 | 0 | 0 | 0 | 4 | 0.0 % |
| `10_Behavior` | 4 | 4 | 0 | 0 | 0 | 0 | 100.0 % |
| `11_TwoPhoton` | 8 | 6 | 0 | 2 | 0 | 0 | 75.0 % |
| `12_Widefield` | 40 | 28 | 3 | 5 | 4 | 0 | 77.5 % |
| `13_OII` | 5 | 4 | 0 | 0 | 1 | 0 | 80.0 % |
| `20_MetaData` | 10 | 5 | 0 | 0 | 5 | 0 | 50.0 % |
| `21_Analysis` | 45 | 42 | 1 | 0 | 2 | 0 | 95.6 % |
| `22_Plotting` | 25 | 10 | 9 | 0 | 6 | 0 | 76.0 % |
| `23_Prefs` | 4 | 0 | 0 | 0 | 4 | 0 | 0.0 % |
| `24_ProjMeta` | 15 | 12 | 0 | 2 | 1 | 0 | 80.0 % |
| repository root | 2 | 0 | 0 | 0 | 1 | 1 | 0.0 % |
| **Total** | 382 | 281 | 21 | 18 | 57 | 5 | 79.1 % |

- *Ported*: the computation of the file is available in calliopy. Parts that need ExpLog,
  the database or writing adata files may still be deferred; `docs/matlab_map.csv` says which.
- *Elsewhere*: covered by another calliopy function or by numpy/scipy.
- *Deferred*: waits for something calliopy does not have yet. *Not ported*: obsolete,
  duplicate or third-party files that will not be ported. *Not started*: no row in the map yet.
- Coverage = (ported + elsewhere) / MATLAB files. It counts files, not lines, and says
  nothing about verification against MATLAB output: see the `verified_against_r2003` column
  of the map.

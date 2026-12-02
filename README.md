![logo](docs/logo.jpeg "logo")


## Contents
- [About](#about)
- [Quick Start](#quick-start)
- [Overview and Usage](#overview-and-Usage)
- [AI algorithm 1](#ai-algorithm-1)
- [AI algorithm 2](#ai-algorithm-2)
- [Apple Format Help](#apple-format-help)
- [Troubleshooting](#troubleshooting)

## About

If you're migrating away from Apple and want to keep your Live Photos *alive*, this repo is for you.

When downloading photos from iCloud, all Live Photos (images that move for ~3 seconds) are exported as two separate files: one static image and one short video. If you have thousands of photos, this quickly becomes very annoying.

**apples2droids** converts Apple Live Photos into a single Motion Photo `.jpg` that is compatible with Google Motion Photos and other Android devices. The output is **one file per photo**, not a split image + video pair.

The resulting `.jpg` remains a Motion Photo, but its motion component is only accessible on compatible devices (e.g. Android). Copying or saving the file elsewhere will **not** strip its motion data.

**NOTE**: This tool assumes Live Photos are exported as one image file and one video file with identical names (e.g. `IMG_0001.HEIC` + `IMG_0001.MOV`), which is the standard iCloud export format. If filenames do not match, they will not be paired.



## Quick Start
You need Python. Create a virtual environment, then run:

```bash
pip install -r requirements.txt
```

**NOTE**: ExifTool and ffmpeg are required and must be available in PATH. 
- Download ExifTool here: [Website](https://exiftool.org/).
- Download ffmpeg here: [Website](https://www.ffmpeg.org/download.html)

### Windows:

Download ExifTool directly: [Windows 64](https://sourceforge.net/projects/exiftool/files/exiftool-13.48_64.zip/download), [Windows 32](https://sourceforge.net/projects/exiftool/files/exiftool-13.48_32.zip/download)


```bash
python apples2droids.py
```


### Linux:

**Debian/Ubuntu**:
```bash
sudo apt install exiftool
```

```bash
chmod +x apples2droids.py
./apples2droids.py
```

### macOS

With Homebrew and an existing virtual environment named `pyvenv`:

```bash
brew install ffmpeg exiftool
source pyvenv/bin/activate
python -m pip install -r requirements.txt
python apples2droids.py
```

Python 3.12 or later exposes macOS creation times at full filesystem precision.
Check that your Python installation includes Tkinter with `python -m tkinter`.


# Overview and Usage

### GUI
The code launches a lightweight front-end `tkinter` GUI to choose the input and output folders, and to execute the code.

Choose an output folder outside the source tree. If an output filename already exists, the
app adds a numeric suffix. Candidate pairing uses a matching stem within the same folder.
If there are multiple possible stills or videos for that stem, the files are copied separately.

### Metadata and other images

- Unchanged files are byte-for-byte copies, including embedded metadata. On macOS the app
  also copies extended attributes and resource forks.
- Motion Photos inherit the still's writable EXIF, IPTC, and XMP metadata, including its capture
  date, subseconds, and time-zone offset when present. The embedded MP4 keeps the video's
  creation timestamp when available. The app remuxes H.264 video and AAC audio when possible
  and converts other codecs as needed.
- On macOS both copies and Motion Photos preserve Finder **Date Created**. A Motion Photo uses
  the still's file creation date. The app verifies that date on the destination volume and
  reports a failure if the volume cannot retain it. On Linux and Windows the app preserves file
  access and modification times along with embedded capture metadata.

## AI algorithm 1

The HEIC/JPEG decoder applies the source orientation while writing the still. If the app has
to convert the still with FFmpeg instead, it can use the existing orientation model and a
pixel-comparison fallback. Rotation happens before metadata and the video are attached.

## AI algorithm 2

This machine learning algorithm scans both the image and the video which are identified as a Live Photo combo, and confirms if the matching is correct. This is primarily for those who believe their file names are inaccurate. For example, unrelated images + videos having the same name.

#### Info

- This can be toggled on/off. By default, this is toggled off.
- Keep this toggled on if you do not want any accidental merges of random files, and are concerned this could happen.
  - All my personal photos were from standard ICloud export, but this AI detected file naming issues with my photos (which were correct and I hadn't realised, and saved them from being combined).
  - Therefore, there is no harm keeping this on even in standard photo downloading cases (the photo naming problems could have arised through using multiple device, or other ways).

#### Training Process

- This algorithm has been trained on 10000 real Live Photos.
  - The video-half of the Live Photo was split into ~7 screenshots, which was then compared against the image-half of the Live Photo.
- The AI makes a judgement given the analysis of the 7 photos as to if it was correctly identified as a Live Photo duo.

#### Reviewing pairs

By default one review window shows all candidate pairs in pages, with a still and sampled
video frames on each row. Every merge checkbox starts checked. Uncheck the pairs to keep
separate, then select **Apply choices**. Closing the window keeps the reviewed pairs separate.

**Use AI Algorithm 2** adds a match score. With **Review every candidate pair before merging**
turned off, confident matches (70% or higher) merge automatically and strong mismatches
(below 40%) are copied separately. Choose whether to review the remaining pairs or keep them
separate. Pairs that the model could not check follow the same setting as ambiguous pairs.

The app uses the included `.keras` files.

## Apple Format Help

```
          Era                             Image	          Video
--------------------------------------------------------------------------
       2015–2017	                       .jpg	          .mov
2017–present (High Efficiency)	        .heic	          .mov
2017–present (Most Compatible)	        .jpg	          .mp4
```

Choose the still and video extensions that are present in your export. The app uses
filenames and the selected formats to find candidates.


## Troubleshooting

- If the GUI stalls during processing, check system memory and CPU usage (`htop`, `free -m`).  
  You may need to close other applications or reduce concurrency via `PER_WORKER_MEM_MB`.
- If AI inference is unavailable, check that the model files are present:
  - `ML_algorithm_1/relative_rotation_alignment_model.keras`
  - `ML_algorithm_2/live_photo_verifier_model.keras`

### Low-memory systems

If your machine has limited RAM (e.g. <8 GB), you can reduce concurrency manually:

```bash
export PER_WORKER_MEM_MB=900
./apples2droids.py
```

## Performance & Stability Notes

- The app limits parallel media workers based on available memory. Each Keras model is shared
  across workers and receives batches of float32 inputs.
- Verification samples video in one FFmpeg pass and holds the sampled frames in memory.
- Files are staged before publication. If a merge fails, the app attempts to copy the originals
  separately and reports any copy failures.

Run the metadata, model, and review checks with FFmpeg and ExifTool on your PATH:

```bash
python -m unittest discover -s tests -v
```

The review check needs a Tk display. Run the checks on macOS to exercise Finder creation times.

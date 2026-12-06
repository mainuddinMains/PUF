# SIFT Speckle Authentication for Optical PUFs

Project notes covering what the code does, the technology it uses, the dataset, how it relates to the published paper, and the results of a local run.

- **Paper:** G. E. Lio, M. D. L. Bruno, F. Riboli, S. Nocentini, A. Ferraro, *Fast and Robust Speckle Pattern Authentication by Scale Invariant Feature Transform algorithm in Physical Unclonable Functions*, arXiv:2504.21041 (v1, 28 Apr 2025). <https://arxiv.org/abs/2504.21041>
- **Code author:** Giuseppe Emanuele Lio
- **License:** GNU GPL v3

---

## Contents

1. [What the project does](#1-what-the-project-does)
2. [Background: PUFs, challenge–response pairs and keys](#2-background-pufs-challengeresponse-pairs-and-keys)
3. [Technology used](#3-technology-used)
4. [How the algorithm works](#4-how-the-algorithm-works)
5. [The dataset](#5-the-dataset)
6. [Project files](#6-project-files)
7. [How to run it](#7-how-to-run-it)
8. [Local run results](#8-local-run-results)
9. [Hardware comparison: paper vs. local run](#9-hardware-comparison-paper-vs-local-run)
10. [Differences between the paper and the code](#10-differences-between-the-paper-and-the-code)
11. [Known issues in the code](#11-known-issues-in-the-code)

---

## 1. What the project does

The project checks whether a laser speckle image (the "response" of an optical PUF) matches one stored in a database. It uses the **SIFT** (Scale-Invariant Feature Transform) algorithm to find distinctive points in each image and counts how many points match between two images. A high count means the two images came from the same PUF and challenge. A count near zero means they did not.

There are two scripts:

| Script | What it compares | Output |
|---|---|---|
| `SIFT_Single_multi_CPU_1_VS_Database.py` | One speckle image against every image in the database (400) | Scatter plot of match counts |
| `SIFT_multiCPU_DB1_vs_DB2.py` | 20 images against 20 images, every pair | 20 × 20 match-count matrix (heatmap) |

---

## 2. Background: PUFs, challenge–response pairs and keys

### Physical Unclonable Function (PUF)

A PUF is a physical object whose internal structure is random and practically impossible to copy, even by its manufacturer. In an **optical PUF**, that object is a disordered material that scatters light. Shining laser light through it produces a **speckle pattern**: a grainy pattern of bright and dark spots that depends on the exact microscopic structure of the material.

### Challenge–Response Pairs (CRPs)

- **Challenge:** the input sent to the PUF. In the paper, challenges are patterns shown on a DMD (digital micromirror device) that shape the laser beam before it reaches the PUF.
- **Response:** the speckle image recorded by a camera for that challenge.
- **CRP:** one challenge together with its response.

The same PUF gives a different speckle for each challenge, so one physical device can produce many CRPs.

### Speckle images as keys

Each speckle response works as a **key** or fingerprint:

1. **Enrollment:** record the responses of a genuine PUF and store them in a database.
2. **Verification:** apply a challenge to the device being checked, record its response, and compare it with the database.
3. **Decision:** if the number of SIFT matches is above a chosen threshold, the device is accepted as genuine.

Because the speckle comes from the material's physical structure, a cloned device would produce a different speckle and get almost no matches.

> **Note:** the scripts compute match counts but do not set an accept/reject threshold. Choosing one is left to the user.

### Example PUF keys from the dataset

These are the first eight keys in `400_CRPs_SL.npz`. Each one is the speckle response of the same Single Layer PUF to a different challenge.

![Eight PUF keys: speckle responses 0 to 7](results/puf_keys.png)

| Property of one key | Value |
|---|---|
| Location in the data | `IS[:, :, k]` for key number `k` (0–399) |
| Size | 276 × 360 pixels |
| Format | 8-bit grayscale (`uint8`), 99,360 bytes per key |
| Brightness (keys #0–#2) | values 0 to 104–124, mean about 7–9 (mostly dark, with bright speckle grains) |

To the human eye the keys look alike, but their grain patterns are completely different. SIFT turns each key into a set of distinctive points that can be compared. Key #2, for example, gives **1771 keypoints**, each described by 128 numbers:

![SIFT keypoints detected on key #2](results/sift_keypoints_key2.png)

*Key #2 after the 100 px black border and normalisation used by the scripts. Each green marker is one SIFT keypoint; circle size shows the scale at which it was found.*

### Optical setup in the paper

| Component | Specification |
|---|---|
| Laser | HeNe, 633 nm, 55 mW |
| Challenge generator | DMD (digital micromirror device) |
| Camera | CCD, 270 × 360 px, 40 FPS |
| PUF type in this dataset | Single Layer (SL) |

---

## 3. Technology used

| Area | Technology |
|---|---|
| Language | Python 3 |
| Feature detection | OpenCV `cv2.SIFT_create()` (SIFT keypoints + 128-value descriptors) |
| Matching | OpenCV `cv2.BFMatcher` (brute force), `knnMatch` with k = 2 |
| Match filtering | Lowe's ratio test |
| Parallelism | `concurrent.futures.ThreadPoolExecutor` with 4 worker threads, plus OpenCV's internal threading |
| Arrays and data | NumPy (`.npz` / `.npy` files) |
| Plots | Matplotlib |
| CPU detection | psutil |
| Code style | Spyder / IPython cells (`#%%`) |

**Hardware use**

- **CPU only.** There is no GPU code (no CUDA, `cv2.cuda`, PyTorch, etc.), and the paper does not mention GPUs.
- **Single machine.** The "multi-CPU" mode means several threads on one computer. There is no MPI, Slurm or other cluster framework. The paper did run the script on one HPC node (see [section 9](#9-hardware-comparison-paper-vs-local-run)), but the work was not split across several nodes.
- `multiprocessing.Pool` and `shared_memory` are imported but never used.

---

## 4. How the algorithm works

```
 Speckle images (uint8, 276×360)
            │
            ▼
 1. Add 100 px black border on every side   →  476×560
            │
            ▼
 2. Min–max normalise to 0–255 (uint8)
            │
            ▼
 3. SIFT: detect keypoints + compute descriptors
            │
            ▼
 4. Brute-force kNN match (k = 2) query ↔ database image
            │
            ▼
 5. Ratio test: keep match m if  m.distance < ratio × n.distance
            │
            ▼
 6. Score = number of "good" matches
```

**Why add a border?** SIFT cannot place keypoints right at the edge of an image. The black border lets features near the edge of the speckle be detected, and it leaves room for rotated images (a `rotate_image` helper exists but is not used).

**What is the ratio test?** For each keypoint, the matcher finds its two closest candidates in the other image. If the best one is clearly closer than the second best, the match is reliable. If the two are about equally close, the match is ambiguous and is discarded.

### SIFT parameters

| Parameter | Paper | Set in the code | Actually used when the code runs |
|---|---|---|---|
| `nfeatures` | 0 (no limit) | 0 | 0 (default) |
| `nOctaveLayers` | 4 | 4 | **3** (default) |
| `contrastThreshold` | 0.04 | 0.04 | 0.04 (default) |
| `edgeThreshold` | 5 | 5 | **10** (default) |
| `sigma` | 1.6 | 1.6 | 1.6 (default) |
| Ratio threshold | 0.7 | 0.7 (DB vs DB), **0.4** (single vs DB) | same as set |

The tuned SIFT object is overwritten by a default `cv2.SIFT_create()` before matching (see [section 11](#11-known-issues-in-the-code)).

---

## 5. The dataset

| Property | Value |
|---|---|
| File | `400_CRPs_SL.npz` (23.2 MB, compressed) |
| Contents | one array named `IS` |
| Shape | `(276, 360, 400)`: height × width × number of images |
| Data type | `uint8` (grayscale, 0–255) |
| Memory order | Fortran (column-major) |
| Uncompressed size | 39.7 MB |
| Number of CRPs | 400 speckle responses |
| PUF | Single Layer (SL) |

- Each slice `IS[:, :, k]` is one speckle image, the response to challenge *k*.
- `400_CRPs_SL/IS.npy` is the same array already extracted from the `.npz`. It is a duplicate and is not used by the scripts.
- The dataset contains **responses only**. The challenge (DMD) patterns are not included.
- The images are 276 × 360 px, slightly different from the 270 × 360 px camera resolution given in the paper.
- The paper's speed test used a database of 1000 responses. Only 400 are included here.

---

## 6. Project files

```
SIFT_algorithm/
├── README.md                                 Short description and paper link
├── LICENSE                                   GNU GPL v3
├── SIFT_Single_multi_CPU_1_VS_Database.py    One image vs. the whole database
├── SIFT_multiCPU_DB1_vs_DB2.py               20 × 20 pairwise comparison
├── 400_CRPs_SL.npz                           Dataset (400 speckle responses)
├── 400_CRPs_SL/IS.npy                        Same data, extracted (duplicate)
├── results/                                  Images used in this document
│   ├── puf_keys.png                          Eight example PUF keys
│   ├── sift_keypoints_key2.png               SIFT keypoints on key #2
│   ├── single_vs_db.png                      Run 1 plot
│   └── db_matrix.png                         Run 2 heatmap
└── SIFT_algorithm.md                         This document
```

---

## 7. How to run it

Run these commands from the project folder.

**1. One-time setup**

```bash
python3 -m venv .venv
.venv/bin/pip install numpy "opencv-python-headless<5" matplotlib psutil tqdm
```

> OpenCV **4.x is required**. OpenCV 5 allows at most 128 channels per image, and the scripts normalise all 400 images at once as a 400-channel image, which fails with:
> `src unable to wrap channels, invalid count (400, must be in [1, 128])`

**2. Set the data path**

Both scripts contain the placeholder path `/the_path_where_your_CRPs_are_stored` on line 42. Replace it with `.` (the current folder):

```bash
sed -i 's#/the_path_where_your_CRPs_are_stored#.#' \
    SIFT_Single_multi_CPU_1_VS_Database.py SIFT_multiCPU_DB1_vs_DB2.py
```

**3. Run**

```bash
.venv/bin/python SIFT_Single_multi_CPU_1_VS_Database.py
.venv/bin/python SIFT_multiCPU_DB1_vs_DB2.py
```

- The first script prints its timing, then opens a plot window. It ends when the window is closed.
- The second script prints only the score ranges. It draws the heatmap but never calls `plt.show()`, so no window appears when it runs from the terminal.
- Each run creates an empty folder `YOUR_SELECTED_DIRECTORY/`. This is expected: saving results is commented out in the code.

---

## 8. Local run results

### Test environment

| Item | Value |
|---|---|
| CPU | Intel Core i7-12700 (12th gen), 12 cores / 20 threads |
| RAM | 62 GB |
| OS | Ubuntu 24.04.3 LTS, Linux 6.14 |
| Python | 3.12.3 |
| OpenCV | 4.14.0 (`opencv-python-headless`) |
| NumPy | 2.5.5 |
| Matplotlib | 3.11.2 |
| Date | 6 December 2026 |

The scripts were run unchanged except for three things: the data path was set, plots were saved to PNG instead of opened in a window, and a few lines were added to print the results.

### Run 1: one image vs. the database (400 images)

Query: image #2. Ratio threshold: 0.4.

```
['IS']
Shape of IS_data1: (276, 360, 400)
Shape of combined_IS_data: (476, 560, 400)
Detected 12 physical CPU cores.
Processing completed in 3.69 seconds
Top 5 matches (index: good matches): [(2, 557), (0, 0), (1, 0), (3, 0), (4, 0)]
Median match count: 0
```

| Measure | Value |
|---|---|
| Matching time (400 comparisons) | **3.69 s** |
| Total script time | 5.69 s |
| Peak memory | ~2.0 GB |
| Match with itself (image #2) | **557** good matches |
| Match with every other image | **0** |

![Single image vs database](results/single_vs_db.png)

The single point at the top is image #2 matching itself. Every other image scores 0.

### Run 2: 20 × 20 pairwise matrix

Images 0–19 compared with images 0–19. Ratio threshold: 0.7.

```
['IS']
Shape of IS_data1: (276, 360, 400)
Shape of combined_IS_data: (476, 560, 20)
Pos range: 918 to 1309
Neg range: 0 to 6
```

| Measure | Value |
|---|---|
| Total script time (400 comparisons) | **3.03 s** |
| Peak memory | ~0.9 GB |
| Same image (diagonal) | **918 – 1309** good matches (mean 1075) |
| Different images (off-diagonal) | **0 – 6** good matches |

![20 x 20 match matrix](results/db_matrix.png)

<details>
<summary>Full 20 × 20 match matrix</summary>

```
[[1244    1    2    1    6    3    0    1    0    4    0    3    0    4    5    4    3    1    1    1]
 [   2  975    1    0    1    0    0    3    2    1    2    1    1    1    0    1    1    0    1    1]
 [   1    1 1037    2    2    2    1    2    1    1    2    2    1    2    0    2    0    1    4    2]
 [   1    1    2 1066    1    2    0    1    2    1    2    2    2    0    2    1    0    1    3    2]
 [   1    1    3    2  957    3    3    0    0    3    2    2    1    0    1    1    1    0    2    2]
 [   0    1    1    2    2 1144    1    2    1    1    0    2    1    0    2    1    1    1    2    2]
 [   0    0    0    1    0    0 1153    1    4    0    2    1    0    0    3    3    1    1    0    2]
 [   1    0    4    0    0    0    0 1035    0    2    0    1    1    0    3    1    0    0    2    2]
 [   0    1    0    2    1    1    1    1  990    0    0    1    0    2    2    1    0    1    1    0]
 [   1    2    1    2    1    1    0    0    0 1174    0    0    1    3    1    1    2    0    2    1]
 [   1    0    1    2    0    1    0    1    1    2 1121    0    1    1    0    3    1    0    1    1]
 [   2    1    0    1    2    1    3    3    1    3    0 1173    1    1    3    2    1    0    1    1]
 [   1    1    1    4    0    2    0    0    0    2    4    0  918    2    1    1    1    1    1    0]
 [   0    3    1    0    4    2    0    3    1    3    1    1    3 1309    0    0    0    1    1    1]
 [   6    2    0    4    1    1    3    0    0    2    0    2    0    2 1163    2    0    0    1    3]
 [   1    2    3    1    2    2    3    0    0    1    3    1    1    0    4  918    3    2    3    3]
 [   0    1    1    1    0    1    3    1    2    3    1    3    2    1    0    3 1075    2    1    0]
 [   1    1    2    3    4    1    1    3    2    0    1    1    0    1    1    2    2 1039    1    2]
 [   0    0    2    1    2    0    1    2    1    2    1    2    1    1    1    2    3    0  980    3]
 [   2    0    1    4    0    0    2    3    2    1    0    0    4    2    2    3    1    0    1 1033]]
```

</details>

### How to read these results

- **Different speckles are clearly distinct.** Different responses share at most 6 matches, so SIFT does not confuse one speckle with another.
- **The "same image" scores are a best case.** In both scripts the query images are taken from the database itself, so each one is compared with an identical copy. A real verification would compare a **new recording** of the same PUF and challenge, which would contain some noise and drift and would score lower. This dataset does not include repeated recordings, so that case could not be tested here.

---

## 9. Hardware comparison: paper vs. local run

The paper's only speed benchmark compares **one speckle against a database of 1000 responses**:

| CPU | CPUs | RAM | Single core | Multi core | Speed-up |
|---|---|---|---|---|---|
| Intel Xeon E5 (workstation) | 4 | 64 GB | 83 s | 30 s | 2.8× |
| Apple Silicon M1 | 8 | 16 GB | 40 s | 15 s | 2.7× |
| Apple Silicon M3 / M4 | 11 / 10 | 18 / 16 GB | 19 / 18 s | 7 / 7 s | 2.6× |
| Intel i7-10700 | 8 | 80 GB | 45 s | 21 s | 2.1× |
| Intel Xeon Platinum 8358 (HPC Leonardo, Cineca) | 32 | 512 GB | 106 s | **5 s** | 21× |
| **Local run: Intel i7-12700** | 12 cores / 20 threads | 62 GB | not run | 3.69 s for 400 images (≈ 9 s for 1000, estimated) | — |

- The HPC system is **Leonardo**, provided by **Cineca** (Italy) under ISCRA award HP10C1D8RJ.
- The paper gives **no software versions** (Python, OpenCV, NumPy).
- The local 1000-image figure is a straight-line estimate from the 400-image run, not a measurement.
- At about 9 s per 1000 images, the local machine falls between the paper's workstation results and its HPC result.

---

## 10. Differences between the paper and the code

| Topic | Paper | Code |
|---|---|---|
| SIFT parameters | 4 octave layers, edge threshold 5 | Defaults (3 layers, edge threshold 10) are what actually run |
| Ratio threshold | 0.7 | 0.7 in one script, 0.4 in the other |
| Database size | 1000 responses | 400 responses provided |
| Parallelism | "multiple processors"; method not described | 4 threads on one machine |
| Speed per check | "5 microseconds" | The paper's own numbers give 5 s / 1000 = **5 milliseconds**, 1000× slower than stated |
| HPC speed-up | 21× on 32 CPUs | The released code uses 4 worker threads, which fits the ~2–3× speed-ups on laptops but does not clearly explain 21× |

---

## 11. Known issues in the code

**Affecting results**

1. **Tuned SIFT settings are discarded.** A default `cv2.SIFT_create()` replaces the configured detector before matching (`SIFT_multiCPU_DB1_vs_DB2.py:121`, `SIFT_Single_multi_CPU_1_VS_Database.py:188`).
2. **"DB1 vs DB2" compares DB1 with itself.** No second dataset is loaded. Query and database are both `IS[:, :, :20]`.
3. **Different normalisation on each side.** Database images are normalised across the whole stack, query images one at a time, so the same image can get slightly different pixel values on each side (`SIFT_multiCPU_DB1_vs_DB2.py:100` vs `:140`).
4. **Ratio threshold differs** between the scripts (0.4 vs 0.7).

**Reliability and performance**

5. **Keypoints drawn on the wrong image.** Match drawings use the unpadded image with padded keypoints, so markers are shifted by 100 px (`SIFT_multiCPU_DB1_vs_DB2.py:158`).
6. **Hard-coded count of 20** for the query images does not follow `N`. Changing the slice size breaks the loop.
7. **Crash if an image has only one descriptor.** The line `for m, n in matches` expects two neighbours for every keypoint.
8. **High memory use.** The padded stack is `float64` (~850 MB for 400 images), and every match drawing (~1.6 MB each) is kept but never used.
9. **OpenCV 5 incompatible.** Normalising the stack as one multi-channel image is limited to 128 channels in OpenCV 5 (512 in OpenCV 4).
10. **Thread oversubscription.** OpenCV is set to use every physical core while 4 worker threads also run.

**Housekeeping**

11. Placeholder data path, so the scripts do not run without editing.
12. Unused imports (`tqdm`, `Pool`, `shared_memory`, and `psutil` / `time` in one script) and unused code (`rotate_image`, `extra_image` in the DB-vs-DB script).
13. No `requirements.txt`, and no fixed package versions.
14. Spelling mistakes in `README.md` ("Invariate", "spekcle", "avaialable").

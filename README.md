# PUF: Ternary Keys from Microscope Spot Patterns

A Physically Unclonable Function (PUF) is a tag with a random spot pattern that cannot be copied, so it
works like a fingerprint. This project turns a microscope photo of such a tag into a **20 × 20 key of
digits 0 / 1 / 2** and measures how good those keys are (uniqueness, reliability, randomness).

The heavy image processing can run on the **CPU (OpenCV)** or on an **NVIDIA GPU (CuPy)**.
Both give exactly the same keys.

For a full explanation of every step, setting and output, see **[explanation.md](explanation.md)**.

## Pipeline

```
photo → find circle, crop, resize → denoise → smooth → enhance spots → threshold
      → detect spots → 20 × 20 grid → spot size → 0 / 1 / 2 key → metrics + graphs
```

## Quick start

```bash
pip install numpy opencv-python matplotlib
# GPU mode only (NVIDIA GPU, CUDA 13):
pip install cupy-cuda13x
```

1. Put the microscope images in `input img/` (png, jpg, bmp, tif, webp; any number, any name).
2. Run:

```bash
python run_all.py            # CPU
python run_all.py --gpu      # GPU, same results
python run_all.py --fast     # skip the intra-HD simulation (quicker check)
```

3. Results are written to `PUF_최종결과/`.

## Run on CPU (1 thread / all threads) or GPU

Run these from the project folder. All of them write the same results; only the hardware used differs.
The commands are for Linux / macOS.

```bash
# CPU, 1 thread
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -c "import cv2; cv2.setNumThreads(1); import run_all; run_all.main()"

# CPU, all threads (OpenCV uses every CPU thread by default)
python run_all.py

# CPU, a chosen number of threads (e.g. 20)
python -c "import cv2; cv2.setNumThreads(20); import run_all; run_all.main()"

# GPU (needs an NVIDIA GPU and cupy-cuda13x)
python run_all.py --gpu
```

To time all three one after another, run the benchmark script (1 warm-up + 3 timed runs each):

```bash
nohup bash benchmark.sh &        # keeps running if the terminal closes
tail -f benchmark_log.txt        # watch progress; the median times and speed-ups are printed at the end
```

The program's own output goes to `run_output.txt`. Note: the script overwrites `benchmark_log.txt`
and `run_output.txt`, so copy them first if you want to keep the previous results.

## Files

| File | What it does |
|---|---|
| [run_all.py](run_all.py) | Runs everything: extract keys → metrics → graphs |
| [puf_extract.py](puf_extract.py) | Image → key. Holds the pipeline and all settings |
| [puf_extract_gpu.py](puf_extract_gpu.py) | GPU (CUDA) versions of the heavy steps: denoise, blur, close/open |
| [puf_metrics.py](puf_metrics.py) | Grades the keys: entropy, bit balance, inter-/intra-HD, Pearson |
| [puf_plots.py](puf_plots.py) | Draws the graphs |
| [verify_gpu.py](verify_gpu.py) | Checks that the GPU gives exactly the CPU result, step by step |
| [benchmark.sh](benchmark.sh) | Times CPU 1 thread, CPU all threads and GPU |
| `*_english.py` | English-commented copies of the main files |

## Output (`PUF_최종결과/`)

| File | Content |
|---|---|
| `<name>_key.csv` | The 20 × 20 key (digits 0 / 1 / 2) |
| `<name>_tricolor.png` | The key as a colour grid |
| `<name>_spots.png` | The photo with the detected spots marked |
| `metrics.json` | All metric values |
| `FIG_*.png` | Graphs: entropy, bit balance, Hamming distances |

## Results (4 tags)

| Metric | Result | Ideal |
|---|---|---|
| Entropy Ex / Ey | 0.952 / 0.896 | 1.0 |
| Bit balance 0 / 1 / 2 | 33.2 / 33.4 / 33.3 % | 33.3 % |
| Inter-HD (uniqueness) | 0.663 ± 0.027 | 0.667 |
| Pearson | 0.016 | 0 |
| Intra-HD (reliability, simulated) | 0.278 ± 0.117 | 0 |

## CPU vs GPU

Full pipeline, median of 3 runs (20-thread CPU, NVIDIA RTX 3060):

| Run | Time | Speed-up |
|---|---|---|
| CPU, 1 thread | 2660 s | 1.0× |
| CPU, 20 threads | 402 s | 6.6× |
| GPU | 61 s | 43.4× |

The GPU code copies OpenCV's integer arithmetic, so keys, metrics and graphs are identical.
To check this on your machine: `python verify_gpu.py`.

## More

- [explanation.md](explanation.md): how the pipeline, settings, metrics and outputs work
- [paper_browsing.md](paper_browsing.md): notes on the reference papers and setup
- [SIFT_algorithm/](SIFT_algorithm/SIFT_algorithm.md): SIFT-based speckle authentication notes

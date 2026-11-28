# Random fractal-enabled physical unclonable functions with dynamic AI authentication
 https://www.nature.com/articles/s41467-023-37588-5

Code_GitHub  
https://github.com/Seven-year-promise/PUF_authentication
   
 * A PUF (Physical Unclonable Function) is a physical pattern, here a random fractal, that can't be copied. Each one acts as a unique fingerprint. The code photographs these patterns and checks whether a new photo matches a registered PUF, and which one. It works in two stages

In the code base author did not add the .pth file so to run the code or get the output it require training the from beginning  

To run this code I needed to add/update these 

# Changes I made before starting  
Image paths: the training list pointed at the authors' computer (/srv/yanke/...). I added a small helper, local_path in config.py, and Dataloader.py now uses it to load images from your data/ folder.  
Separate output folder: I added a --save_dir option to train_class_only_init.py, so your results go to results/class_init_mine/ and the authors' saved files stay untouched.  
Faster image loading: I added a --num_workers option so images are prepared on 12 CPU cores instead of 1.  
Python environment: I created a Python 3.9 environment in .venv/ with PyTorch 1.12.1 for GPU. To make it, I installed a tool called uv into ~/.local/share/uv-tool/.  
# What to expect
About 8–10 hours for 2500 epochs, at roughly 10 seconds per epoch. I stopped at 2500 because the authors reached about 99% accuracy by then.
A .pth file is saved every 100 epochs in results/class_init_mine/.  
Accuracy will sit near 0% for the first couple of hundred epochs. That's normal: the authors' log shows only about 9% at epoch 239, 55% at epoch 489, and 99% around epoch 2000–2500.  
It keeps running even if you close VS Code. It stops if the computer shuts down, sleeps or restarts, so keep it powered on.   


## My training results

| Epoch | 239 | 489 | 739 | 989 | 1489 | 1989 | 2489 |
|---|---|---|---|---|---|---|---|
| **My accuracy** | 6% | 30% | 56% | 75% | 88% | 91% | **97.8%** |
| Authors' accuracy | 9% | 56% | 77% | 83% | 96% | 99% | 99.4% |

- **Final accuracy:** about 98% on training images and about 90% on the validation check. The authors got about 99% on both. My model learned a bit more slowly, but it reached a similar level.
- **Trained model:** 25 `.pth` files saved in `results/class_init_mine/`, one every 100 epochs. The final one is `class_init_2500.pth`.

# What it does

A **PUF (Physical Unclonable Function)** is a physical pattern, here a random fractal, that can't be copied. Each one acts as a unique fingerprint. The code photographs these patterns and checks whether a new photo matches a registered PUF, and which one. It works in two stages:

1. **Classification:** a ResNet50 classifier predicts which of about 1300 registered PUFs an image belongs to, and gives its top‑k candidates.
2. **Verification:** each candidate is compared to the query pixel by pixel using FSIM (a feature-similarity score), with the image rotated through 360°. This confirms the match and helps catch fakes.

The "dynamic" part of the paper's title means new PUFs can be added later without retraining the whole network. The backbone is frozen and only the final classifier layer is retrained on stored CNN features.

## Pipeline and key files
| Step | File | Purpose |
|---|---|---|
| Preprocess | `render_bg.py`, `util.py` | Removes the background, normalizes brightness, finds the circle center and edges |
| Data loading | `Dataloader.py` | Datasets for training, feature-based adding and testing, plus augmentation |
| Model | `classification.py` | ResNet18/50 and CNN classifier definitions |
| Initial training | `train_class_only_init.py` | Trains the base model |
| Adding PUFs | `train_class_only_add.py` | Adds new classes one at a time, retraining only the classifier head until validation accuracy reaches `--acc_thre` |
| Test set | `generate_test_set.py` | Makes test images with rotation and brightness changes (blur, noise and resolution code is present but switched off) |
| Testing | `test_all_pipeline.py` | Runs top‑k classification, then FSIM re-ranking |
| Similarity | `PixelWiseSim.py`, `class_by_similarity.py`, `compare_img.py` | Similarity metrics |
| Analysis | `im_histgram.py`, `draw_epoch.py` | Histograms and loss curves |
| Paths | `config.py` | All data and result paths in one place |

## Data and results
- **`data/`** has 1850 PUF images in four versions: `all_rgb` (original color), `all` (grayscale), `all_no_bg` (background removed) and `all_render_bg` (fully preprocessed), plus JSON annotations.
- **`results/`** has training and validation loss CSVs and the test-result CSVs (top‑1 to top‑5, with and without FSIM). No trained model weights (`.pth`) are included.

  ## The data

### What is a PUF image?
Each PUF is a **circle filled with random blobs**. No two PUFs have the same blob pattern, so the pattern works like a **fingerprint**.

There are **1850 PUFs** in total. Each one is a 768×768 image named by its number, e.g. `5.jpg` is PUF #5.

### 4 versions of every image
Every PUF is saved 4 times, from raw to cleaned:

| Folder | Looks like | Used for |
|---|---|---|
| `data/all_rgb/` | Original color photo | Making test images |
| `data/all/` | Black & white | **Training the model** |
| `data/all_no_bg/` | Black & white, background removed | Not used |
| `data/all_render_bg/` | Background removed + brightness fixed | **Checking matches (FSIM)** |

### 3 groups of PUFs
| Group | PUF numbers | How many | Role |
|---|---|---|---|
| **Train** | 0 – 1099 | 1100 | The model **learns** these |
| **Candidate** | 1100 – 1299 | 200 | **Added later** without full retraining |
| **Fake** | 1650 – 2199 | 550 | **Never registered.** The system should reject them |

The highest number is 2199, but the 350 numbers from 1300 to 1649 have no images. I checked the data/all/ folder: files go from 0.jpg to 1299.jpg, then jump straight to 1650.jpg. So the numbers are names, not a count.  
<img width="267" height="146" alt="image" src="https://github.com/user-attachments/assets/755c0c1f-47b7-43e6-9c1a-f07695d856b5" />

The list of which PUF belongs to which group is in `data/annotations/` (`train.json`, `candidate.json`, `fake.json`).

### In one line
1100 PUFs to learn, 200 to add later, and 550 fakes to reject.

# Let's understand how the model gets trained 

1. Prepared the computer  
Created a Python 3.9 environment in .venv/, because the project needs older package versions than your system's Python 3.12.  
Installed PyTorch 1.12.1 with GPU support, so training on your RTX 3060.

  ## How the model is trained

The script `train_class_only_init.py` teaches the model to recognize 1100 PUFs.  
Training uses **5 files**. `train_class_only_init.py` is the main one and calls the others.  
```text
train_class_only_init.py   ← the "boss": runs everything
 ├── config.py             ← where files are
 ├── Dataloader.py         ← loads and prepares images
 │    └── render_bg.py     ← cleans each image
 └── classification.py     ← builds the model
```
### 1. Start with a pre-trained model
The model is **ResNet50**, which already knows basic shapes and edges from millions of everyday photos.
The authors add new layers on top so it outputs **1100 scores, one per PUF**.

### 2. Prepare the images
Each time an image is used, it is:
- **rotated** (0°, 30°, 60° … 330°). Why: in real life a PUF can be photographed at any angle. If the model only ever saw PUFs upright, it would fail on a tilted photo.  
- given **random noise**
- **cleaned** (background removed, brightness fixed)
- resized to **448×448**. The image shrinks from 768×768 to 448×448 pixels and smaller images make training faster.  

This teaches the model to recognize a PUF from any angle, not memorize one photo.

### 3. Learn: guess → check → adjust
Images are given to the model in groups of 32. For each group:

| Step | Code | What happens |
|---|---|---|
| Guess | `pre = classNet(imgs)` | Model gives 1100 scores per image |
| Check | `loss = criterion(pre, labels)` | Measures how wrong the guesses are |
| Adjust | `loss.backward()` + `optimizer.step()` | Slightly changes the model's numbers to be less wrong |

This repeats **about 85,000 times** (2500 epochs × 34 groups).
The adjustments get slightly smaller each epoch, so learning becomes more careful over time.

### 4. Check and save
- Every **10 epochs**: measure accuracy and save it to a CSV file.
- Every **100 epochs**: save the model as a `.pth` file.

### Result of my run
- Loss: **7.0 → 0.4** (lower = better)
- Accuracy: **0% → 98%**
- Time: about **8.3 hours** on an RTX 3060
- Final model: `results/class_init_mine/class_init_2500.pth`


## Which code does what (training from the beginning)

### 1. `config.py`: where files are
| Code_Lines | What it does |
|---|---|
| 8 | `TRAIN_PATH`: where `train.json` is (list of 1100 training PUFs) |
| 17 | `ORI_SAVE_ALL`: the image folder `data/all/` |
| 26 | `MODEL_SAVE_CLASS_INIT`: default folder for saving results |
| 33 | `local_path`: fixes the authors' `/srv/yanke/...` image paths (added by me) |

### 2. `Dataloader.py`: loads and prepares images
Done by the class `CLassOnlyDataset` (line 363).

| Code_Lines | What it does |
|---|---|
| 365-388 | Reads `train.json`: each PUF's image path and label (its number) |
| 390-399 | Rotation angles: training 0°, 30° … 330°, validation 1°, 3°, 5° … |
| 411-443 | Prepares one image: **load → rotate → add noise → clean → resize** |

### 3. `render_bg.py`: cleans each image
| Code-Lines | What it does |
|---|---|
| 15-33 | `processing`: gray background → black, blobs → bright white |

### 4. `classification.py`: builds the model
| Code_Lines | What it does |
|---|---|
| 90-137 | `Bottleneck`: one building block of ResNet50 |
| 139-216 | `ResNet`: the full model made from those blocks |
| 218-226 | `modify`: the authors' changes, adding `conv0`, `fc` and `classifier` (1100 outputs) |
| 243-275 | `_forward_impl`: path of an image through the model → 1100 scores |
| 414-434 | `Resnet50`: **the class actually used**, which loads ImageNet weights then calls `modify` |

> Note: the training script imports `Resnet50` under the name `Classification`, so `Classification` there means `Resnet50`.

### 5. `train_class_only_init.py`: runs everything
| Code_Lines | What it does |
|---|---|
| 28-51 | Reads settings (`--num_epochs`, `--batch_size`, …) |
| 81-104 | Creates the datasets and splits them into batches of 32 |
| 112 | Builds the model |
| 130-131 | Sets up the optimizer (Adam) and learning-rate scheduler |
| 137-149 | Epoch loop; every 10th epoch is validation only |
| 154-176 | **Learning:** guess → check loss → `backward()` → `step()` |
| 185 | Lowers the learning rate slightly |
| 197-258 | Measures accuracy and writes it to CSV files |
| 261-265 | Saves the model as `.pth` every 100 epochs |

### One training step
1. `train_class_only_init.py` asks for 32 images.
2. `Dataloader.py` loads, rotates, adds noise, cleans (`render_bg.py`) and resizes them.
3. `classification.py` turns each image into 1100 scores.
4. `train_class_only_init.py` checks how wrong the scores are and adjusts the model.
5. Repeat about 85,000 times.  
   
## How they work together during one step
train_class_only_init.py asks for a batch of 32 images.  
Dataloader.py loads each image (finding it via config.py), rotates it, adds noise, cleans it with render_bg.py, and resizes it.    
classification.py runs the batch through the model and returns 1100 scores per image.  
train_class_only_init.py checks how wrong the scores are and adjusts the model.  
Repeat about 85,000 times.  

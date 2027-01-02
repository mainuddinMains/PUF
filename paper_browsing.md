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


# My run of the PUF authentication project
## My training results

| Epoch | 239 | 489 | 739 | 989 | 1489 | 1989 | 2489 |
|---|---|---|---|---|---|---|---|
| **My accuracy** | 6% | 30% | 56% | 75% | 88% | 91% | **97.8%** |
| Authors' accuracy | 9% | 56% | 77% | 83% | 96% | 99% | 99.4% |

- **Final accuracy:** about 98% on training images and about 90% on the validation check. The authors got about 99% on both. My model learned a bit more slowly, but it reached a similar level.
- **Trained model:** 25 `.pth` files saved in `results/class_init_mine/`, one every 100 epochs. The final one is `class_init_2500.pth`.

## Setup
- GPU: RTX 3060 (12 GB)
- Python 3.9 virtual environment in `.venv/` (made with `uv`)
- torch 1.12.1 + CUDA 11.3

## Step 1: Train the base model (1100 PUFs)

```bash
python train_class_only_init.py --num_epochs 2500 --batch_size 32 --num_workers 12 --save_dir results/class_init_mine
```

- Took about 8 hours (~10 s per epoch)
- Result: **~98% train accuracy, ~90% validation accuracy**
- Final model: `results/class_init_mine/class_init_2500.pth`

**Problem I hit:** the first attempt got stuck (loss flat at ~7.00 for 650 epochs).
The images are divided by 255 twice, so the input values are very small (0 to 0.004).
Restarting the training fixed it.

## Step 2: Generate a test set

```bash
python generate_test_set.py --n_real 20 --n_fake 5 --out_dir data/all_test_mine
```

- 20 real PUFs + 5 fake PUFs, 20 images each (10 rotated, 10 brightness-changed)
- 500 test images in total

## Step 3: Test the base model

```bash
python test_all_pipeline.py --load_model results/class_init_mine/class_init_2500.pth --num_classes 1100 --result_csv results/test_mine/test_results.csv
```

| Measure | Result |
|---|---|
| Model's 1st guess correct | 92.5% |
| Correct PUF in top 5 guesses | 99.75% |
| FSIM pick (from top 5) correct | 99.75% |

**Detecting fakes:**
- Using model confidence (> 0.7) only rejected **33%** of fakes
- Using FSIM similarity with a cutoff of **0.5** separated real from fake **perfectly**
  - real PUFs: lowest FSIM = 0.554
  - fake PUFs: highest FSIM = 0.474

## Step 4: Add 200 new PUFs without full retraining

The big network is frozen; only the last layer is retrained for each new PUF.

```bash
python extract_features.py
python train_class_only_add.py --a_n_classes 200 --lr 0.001 --acc_thre 95 --new_thre 90 --num_epochs 300 --batch_size 2000 --save_dir results/class_add_mine
```

- Feature extraction: ~30 minutes (one-time)
- Adding 200 PUFs one by one: ~4.5 hours (~80 s per PUF on average)
- Final model: `results/class_add_mine/class_add_1300.pth` (knows 1300 PUFs)

| PUFs | Accuracy on unseen angles |
|---|---|
| Original 1100 PUFs | 97.5% |
| New 200 PUFs | 87.0% |

**Problems I fixed compared to the original code:**
1. **New PUF won every image:** the original starting weights (0.01) made the new PUF
   beat every old PUF, and accuracy dropped to 1%. Fixed by starting the new PUF at
   the average of the old PUFs' weights.
2. **New PUF was ignored:** a new PUF has only 12 training images vs 180 for each
   old PUF, so it stayed at 0%. Fixed by repeating its images 15 times.
3. **Stopping rule:** the original rule only checks overall accuracy, which can pass
   even if the new PUF is never recognized. Added a check on the new PUF itself.

**Why new PUFs are weaker (87%):** each new PUF is trained on only 12 angles
(every 30°), so it is less accurate at angles in between.

## Next steps
- [ ] Test the 1300-PUF model with test images of the new PUFs
- [ ] Try training new PUFs with more angles (e.g. 36 instead of 12)

### Why I test a sample, not every PUF
Each test photo takes about **7 seconds**, mostly for the FSIM step.
Testing photos of every PUF would take much longer:

| Test | Photos | Time |
|---|---|---|
| My test (sample of 25 PUFs) | 500 | ~1 hour |
| 1 photo of every PUF (all 1300) | 1,300 | ~2½ hours |
| 20 photos of every PUF (all 1300) | 26,000 | ~50 hours |
| Authors' full test (1,850 PUFs incl. fakes × 20 photos) | 37,000 | ~72 hours |

- **Photos** = number of PUFs × photos per PUF
- **Time** = photos × 7 seconds
- The time per photo does **not** grow when more PUFs are registered, because FSIM only checks the model's **top 5** guesses.
- Each photo is still compared against **all** registered PUFs, so a random sample gives a fair estimate of how well the whole model works.

The authors' `generate_test_set.py` makes test photos for **every** PUF. I added `--n_real` and `--n_fake` to pick a random sample instead, so the test finishes in about 1 hour.

# What it does

A **PUF (Physical Unclonable Function)** is a physical pattern, here a random fractal, that can't be copied. Each one acts as a unique fingerprint. The code photographs these patterns and checks whether a new photo matches a registered PUF, and which one. It works in two stages:

1. **Classification:** a ResNet50 classifier predicts which registered PUF an image belongs to (1100 after initial training, 1300 after adding 200 new PUFs), and gives its top‑k candidates.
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

* When you read this section for better undustading open `GitHub` you can check the code lines
 
https://github.com/Seven-year-promise/PUF_authentication  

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
   
## How they work together during one step
1. `train_class_only_init.py` asks for a batch of 32 images.  
2. `Dataloader.py` loads each image (finding it via config.py), rotates it, adds noise, cleans it with render_bg.py, and resizes it.    
3. `classification.py` runs the batch through the model and returns 1100 scores per image.  
4. `train_class_only_init.py` checks how wrong the scores are and adjusts the model.  
5. Repeat about 85,000 times.  


## Testing the model

To see the model's output, we need a **test set**: new images plus an answer key.
Testing on the training images would be too easy, because the model has already seen them.

### Step 4: make the test set (`generate_test_set.py`)
For each chosen PUF, it creates **20 altered copies** of the original photo:
- **10 rotated** to angles the model never trained on
- **10 brightness-changed** (darker or lighter)
### Which code creates the test images? (`generate_test_set.py`)

All of it is in the `generate()` function. It goes through every PUF photo in `data/all_rgb/` and makes 20 copies.

#### Rotation angles (lines 22-36)
```python
rotation_angles = np.arange(180) * (360/180)          # 0°, 2°, 4° … 358°
rotation_angles = rotation_angles[1:15] + rotation_angles[16:30] + ...
```
Makes a list of angles in 2° steps, then **removes 0°, 30°, 60° … 330°**, the angles used in training.
So the test only uses angles the model never trained on.

#### 10 rotated copies (lines 70-92)
```python
slected_angles = random.sample(rotation_angles, 10)                  # pick 10 random angles
for angle in slected_angles:
    im_rgb_rotated = transform.rotate(im_rgb_copy, angle, mode="edge")  # rotate the photo
    annotations[im_cnt]["label"] = label                              # write the answer
    io.imsave(im_rotated_path, im_rgb_rotated)                        # save into rotation/
```

#### 10 brightness copies (lines 94-115)
```python
for i in range(10):
    gamma = np.random.uniform(0.5, 1.5)                               # random brightness amount
    im_rgb_brightness = adjust_gamma(im_rgb_copy, gamma)              # make it lighter or darker
    annotations[im_cnt]["label"] = label                              # write the answer
    io.imsave(im_brightness_path, im_rgb_brightness)                  # save into brightness/
```
`gamma` below 1 makes the image **lighter**, above 1 makes it **darker**, and 1 leaves it unchanged.


#### The answer key
- **Lines 62-65:** set the correct answer (`label`). PUFs 0–1299 keep their own number; fakes (over 1299) get **−1** = "not registered".
- Every copy's path and label is saved in `test_smaller.json` (line 185).
It also writes an **answer key** (`test_smaller.json`) saying which PUF each test image really is.

### Step 5: run the test (`test_all_pipeline.py`)
For each test image:
1. **Model:** gives its **top 5 guesses** (which PUF it thinks it is).
2. **FSIM check:** compares the photo with the stored image of each guess, rotated through 360°, and picks the best match.
3. **Record:** saves the true PUF, the guesses and the similarity scores to a CSV file.

At the end it prints the **accuracy**: how many test images were recognized correctly.

### Which code runs the test? (`test_all_pipeline.py`)

#### 1. Settings
```python
38  parser.add_argument('--load_model', ...)                   # which .pth file to test
40  parser.add_argument('--num_classes', default=1300, ...)    # how many PUFs the model knows
41  parser.add_argument('--top_k', default=5, ...)             # how many guesses to take
```

#### 2. Load the test images
```python
53  test_root = TEST_PATH / "test_smaller.json"                # the answer key from step 4
...
63  dataset = CLassOnlyTestDataset(first_classes=args.num_classes,   # create the test dataset
64                                 anno_path=test_root,               # using the answer key
65                                 transform=transform_train,         # resize to 448×448
66                                 im_type="PUF_render_bg")           # which image path to read
...
75  loader = DataLoader(dataset, batch_size=batch_size, ...)  # split into batches of 32
```

#### 3. Load the trained model
```python
78  classNet = Classification(num_class=args.num_classes)      # build an empty model
...
91  classNet.load_state_dict(torch.load(args.load_model))      # fill it with the .pth file
...
95  classNet.eval()                                            # test mode (no learning)
```

#### 4. Model gives its top 5 guesses
```python
107  predictions = classNet(im_batch)                          # 1100 scores per image
108  outputs = sm(predictions)                                 # scores → probabilities
109  probs, predictions = torch.max(outputs, 1)                # best guess + confidence
110  probs_k, predictions_k = torch.topk(outputs, args.top_k)  # top 5 guesses
```

#### 5. FSIM check on each guess
```python
152  for p_k in prediction_k:                                              # for each of the 5 guesses
153      data_base_im = io.imread(str(RENDER_BG_SAVE_ALL / (str(p_k) + ".jpg")))   # load its stored clean image
154      data_base_im = transform.resize(data_base_im, (448, 448))         # resize to 448×448
...
163      _, similarity = fsim_360(im=input_im, target=data_base_im, angle_thre=5)  # FSIM, rotating every 5°
164      sims.append(similarity)                                           # keep the score
165  sim_ind = np.argmax(sims)                                             # guess with the best FSIM score
```

#### 6. Record the result
```python
186  with open(RESULT_PATH / "test_result_new_fsim_tesst.csv", "a+") as f:   # open the results file
...
189      valwriter.writerow([label, prediction, prediction_k.tolist(), p, sims])   # true PUF, guess, top 5, confidence, FSIM scores
```

#### 7. Accuracy
```python
192  if label == prediction:                                   # model's guess is right
193      if p>0.7:                                             # and it is more than 70% confident
194          correct_pred += 1                                 # count as correct
...
198  accuracy = (correct_pred * 100.0) / total_pred            # % of correct answers
199  print("train accuracy is: %", accuracy)                   # show the result
```

> Notes:
> - Lines 118-132 and 167-182 are inside `"""` quotes, so they are switched off (old code).
> - The printed accuracy uses only the **model's first guess** (line 192). The FSIM choice (line 165) is saved in the CSV but not used for accuracy, because line 166 (`#prediction = predictions_k[sim_ind]`) is commented out.
>

### In short
| Step | Like… | Output |
|---|---|---|
| 4. Make test set | Writing the exam | Test images + answer key |
| 5. Run test | Taking the exam | Guesses, scores and accuracy |

# Output

<img width="550" height="217" alt="image" src="https://github.com/user-attachments/assets/66aac60b-c667-4f12-b5b6-72841d34cfbe" />

## My test results

Tested with 500 photos: **400 real PUFs** (20 PUFs × 20 photos) and **100 fake PUFs** (5 fakes × 20 photos).
Step 5 took about **1 hour** on an RTX 3060.

### Output
```
========== SUMMARY ==========
Registered PUF images tested: 400
  model 1st guess correct:                  92.50 %
  model 1st guess correct and >70% sure:    84.75 %
  correct PUF somewhere in top 5:           99.75 %
  FSIM pick (from top 5) correct:           99.75 %
Fake PUF images tested: 100
  model <=70% sure (could be rejected):     33.00 %
Per-image results saved to: results/test_mine/test_results.csv
```

### What each line means
| Line | Result | Meaning |
|---|---|---|
| Registered PUF images tested | 400 | Photos of real PUFs tested |
| model 1st guess correct | **92.50%** | The model's first guess was right (about 9 out of 10) |
| model 1st guess correct and >70% sure | 84.75% | Right **and** confident; sometimes it was right but unsure |
| correct PUF somewhere in top 5 | 99.75% | The right PUF was among the model's 5 guesses |
| FSIM pick (from top 5) correct | **99.75%** | FSIM picked the right one = **the system's final answer** |
| Fake PUF images tested | 100 | Photos of fake PUFs tested |
| model <=70% sure | 33.00% | The model was unsure for only 33% of fakes, so **the model alone can't spot most fakes** |
| Per-image results saved to | – | Detailed result for every photo (one row per photo) |


Speed-up from rotating once: 2.14 times

### What it shows
- **Model alone:** 92.5% correct
- **Model + FSIM:** 99.75% correct, because FSIM fixes most of the model's mistakes
- **Fakes:** the model can't tell they're fake, but **FSIM can**. Real PUFs score about **0.9**, fakes score **below 0.5**.

> The authors' line `train accuracy is: % 67.8` counts every fake as wrong, so it looks lower. The summary above gives a clearer picture.

## Technologies used

This project combines **deep learning** and **image processing**, all written in **Python**.

### Main technologies
| Technology | What it is | Used for |
|---|---|---|
| **Python** (3.9) | Programming language | All the code |
| **PyTorch** | Deep learning library | Building, training and running the model |
| **torchvision** | PyTorch's image add-on | Resizing images, ResNet50 pre-trained weights |
| **CUDA** (NVIDIA GPU) | Lets PyTorch run on the graphics card | Fast training and testing (I used RTX 3060)|
| **scikit-image** | Image processing library | Loading, rotating, adding noise, brightness changes |
| **OpenCV** (`cv2`) | Image processing library | Brightness histogram in the cleanup step |
| **NumPy** | Math with arrays of numbers | Images are handled as number arrays |
| **piq** | Image quality library | Computing **FSIM** similarity |
| **Pillow** (PIL) | Image library | Converting images for PyTorch |
| **Matplotlib / pandas** | Charts and tables | Plotting results |
| **JSON / CSV** | File formats | Answer keys (`.json`) and results (`.csv`) |

### Machine learning techniques
| Technique | Meaning in this project |
|---|---|
| **CNN** (Convolutional Neural Network) | The type of model that learns patterns in images |
| **ResNet50** | The specific CNN design used, 50 layers deep |
| **Transfer learning** | Starting from a model already trained on everyday photos (ImageNet) |
| **Data augmentation** | Randomly rotating and adding noise to images during training |
| **Cross-entropy loss + Adam optimizer** | How the model measures its mistakes and adjusts itself |
| **Top-k classification** | Taking the model's 5 best guesses |
| **FSIM** | Checking a match by comparing image structure |
| **Incremental learning** | Adding new PUFs by retraining only the last layer |

### Tools used for setup in the lab machine
| Tool | Used for |
|---|---|
| **uv** + **venv** | Creating the separate Python 3.9 environment (`.venv/`) |
| **git** | Tracking changes to the code |
| **VS Code** | Editing and running the code |

**In one line:** Python + PyTorch for deep learning, scikit-image + OpenCV for image processing, and piq for the FSIM check, all running on an NVIDIA GPU.

# What was missing and change 
## Changes made to the original code

Code was changed in **6 files** (about 80 lines added, 19 changed).
The **model and the training method are unchanged**.

| File | What was changed | Changes the results? |
|---|---|---|
| `train_class_only_init.py` | Added `--save_dir` and `--num_workers` | No: only where files are saved, and speed |
| `config.py` | Added `local_path`, which fixes the authors' `/srv/yanke/...` paths | No: only where images are found |
| `PixelWiseSim.py` | The missing `SimISSM` import no longer crashes the script | No: that code wasn't used |
| `generate_test_set.py` | Options to pick a sample of PUFs, create folders, and save rotated images correctly | No: same kinds of test images, just fewer |
| `test_all_pipeline.py` | Removed missing imports, read `"PUF"` from the answer key, added `--result_csv` and a summary | No: the authors' accuracy line is still there; the summary is extra |
| `Dataloader.py` (test images only) | Test images are converted to black & white and cleaned before the model sees them | **Yes**: the one real behavior change |

### About the one real change
The authors' test code fed **color, uncleaned** images into a model trained on **black & white, cleaned** images, and it crashed.
The test images now go through the same cleanup as training.
The authors' real test setup was probably slightly different, but this is the closest match to how the model was trained.

### How to see or undo the changes
- See every changed line: `git diff`
- Undo everything: `git checkout -- .` (training and testing would then stop working again)

## 01/01/2027
# rotation and the image comparission
```text
Warm-up photo done. Timing 20 photos...
  photo 1: original 6.89 s, rotate once 3.24 s
  photo 2: original 6.89 s, rotate once 3.22 s
  photo 3: original 6.87 s, rotate once 3.21 s
  photo 4: original 6.99 s, rotate once 3.31 s
  photo 5: original 6.92 s, rotate once 3.23 s
  photo 6: original 6.99 s, rotate once 3.23 s
  photo 7: original 6.88 s, rotate once 3.24 s
  photo 8: original 6.90 s, rotate once 3.24 s
  photo 9: original 6.89 s, rotate once 3.23 s
  photo 10: original 6.87 s, rotate once 3.23 s
  photo 11: original 6.84 s, rotate once 3.22 s
  photo 12: original 6.87 s, rotate once 3.23 s
  photo 13: original 6.89 s, rotate once 3.24 s
  photo 14: original 6.87 s, rotate once 3.22 s
  photo 15: original 6.89 s, rotate once 3.23 s
  photo 16: original 6.88 s, rotate once 3.21 s
  photo 17: original 7.16 s, rotate once 3.23 s
  photo 18: original 6.87 s, rotate once 3.23 s
  photo 19: original 6.89 s, rotate once 3.24 s
  photo 20: original 6.92 s, rotate once 3.24 s

Average seconds per photo (20 photos)
step             original   share   rotate once
load photo          0.033      0%         0.033
network             0.004      0%         0.004
load stored         0.045      1%         0.045
rotate photo        4.234     61%         0.846
copy to GPU         0.384      6%         0.098
FSIM                2.207     32%         2.207
total               6.908    100%         3.234
```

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

# Let's understand how the model gets trained 


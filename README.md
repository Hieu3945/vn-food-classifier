---
title: Vietnamese Food Classifier
emoji: 🍜
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.33.0
python_version: "3.10"
app_file: app.py
pinned: false
short_description: Recognise 30 Vietnamese dishes from a photo
---

# Vietnamese Food Classifier

[![Tests](https://github.com/Hieu3945/vn-food-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/Hieu3945/vn-food-classifier/actions/workflows/tests.yml)

Recognise 30 popular Vietnamese dishes (phở, bánh mì, cơm tấm, bún bò Huế...) from a single
photo, using transfer learning on a pretrained EfficientNet-B0. Comes with a web demo, a REST
API and an honest evaluation on photos the model never saw.

**Live demo:** _coming soon (Hugging Face Spaces)_

<!-- Add a short screen recording or screenshot here: ![demo](assets/demo.gif) -->

## The problem

Restaurant, delivery and food-logging apps want users to snap a photo instead of typing a
dish name. Generic image models know "soup" or "sandwich", not *bún bò Huế* vs *phở*. This
project fine-tunes a pretrained model on 25,000+ labelled photos of Vietnamese food, measures
it honestly on images it never saw during training, shows where and why it still makes
mistakes, and serves it as a web demo and an API that an app can call.

## Results

<!-- Fill this table with your real numbers: `python -m scripts.results_table` prints it. -->

| Experiment | Trainable params | Epochs | Val acc | Test acc | Top-3 acc | Macro F1 | Train time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `efficientnet_b0`, baseline (frozen backbone) | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ |
| `efficientnet_b0`, full fine-tune + augmentation | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ |
| `convnext_tiny`, full fine-tune + augmentation (optional) | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ |

- **Test** numbers come from the held-out test split with `src/evaluate.py` (see
  [Evaluation](#evaluation)); **val** accuracy is the best epoch chosen during training.
- Train time is measured on a free Kaggle GPU (Tesla P100 or T4).
- **Decision:** _which model is deployed and why (accuracy vs. size and speed on a CPU)._

### Error analysis

<!-- After training, copy the images from runs/efficientnet_b0-finetune/eval-test/ into
assets/ and remove the comment markers around them.
![Confusion matrix](assets/confusion_matrix.png)
![Most confident mistakes](assets/mistakes.png)
![Grad-CAM](assets/gradcam.png)
-->

_To be written from the real results:_

- **Most confused dishes:** _the top pairs from `confused_pairs.csv`, e.g. two noodle soups,
  and why they look alike._
- **Most confident mistakes:** _what the photos in `mistakes.png` have in common (wrong label
  in the dataset, several dishes in one photo, unusual angle)._
- **Grad-CAM:** _does the model look at the food, or at plates, tables and watermarks?_
- **Next improvement:** _what would fix the main error (more photos of a class, cleaner
  labels, higher resolution...)._

## How it works

```mermaid
flowchart LR
    A[Kaggle download] --> B["prepare_data.py<br/>train / val / test folders"]
    B --> C["train.py<br/>fine-tune EfficientNet-B0"]
    C --> D["evaluate.py<br/>report, confusion matrix, Grad-CAM"]
    C --> E["best.pt"]
    E --> F["app.py<br/>Gradio demo"]
    E --> G["api.py<br/>FastAPI POST /predict"]
```

1. **Prepare** - split the photos into train / val / test folders, one sub-folder per dish
   (see [Dataset](#dataset))
2. **Train** - start from an EfficientNet-B0 pretrained on ImageNet (`timm`), first train only
   the last layer as a baseline, then fine-tune the whole network with augmentation, keeping
   the checkpoint with the best validation accuracy (see [Training](#training))
3. **Evaluate** - per-class precision / recall, confusion matrix, the most confident mistakes,
   and Grad-CAM heatmaps that show which part of the photo the model looked at (see
   [Evaluation](#evaluation))
4. **Serve** - one `FoodClassifier` class (`src/predict.py`) loads the checkpoint once and is
   shared by a Gradio web demo and a FastAPI endpoint, so both always give the same answer
   (see [Web demo](#web-demo-gradio) and [REST API](#rest-api-fastapi))

## Project structure

```text
vn-food-classifier/
├── app.py                    # Gradio web demo (also the Hugging Face Space entry point)
├── api.py                    # FastAPI: GET /health, POST /predict
├── src/
│   ├── train.py              # fine-tune a timm model, save best checkpoint + metrics
│   ├── evaluate.py           # test-set report, confusion matrix, mistakes, Grad-CAM
│   └── predict.py            # FoodClassifier: load best.pt once, top-k dishes for a photo
├── scripts/
│   ├── prepare_data.py       # download folder -> data/train|val|test/<class>/
│   ├── results_table.py      # prints the Results table from runs/
│   └── deploy_space.py       # uploads the demo + checkpoint to a Hugging Face Space
├── notebooks/
│   └── train_kaggle.ipynb    # prepare, train and evaluate on a free Kaggle GPU
├── tests/                    # pytest suite, runs without the dataset or a GPU
├── requirements.txt          # runtime dependencies
└── requirements-dev.txt      # + pytest, ruff, httpx, huggingface_hub
```

## Tech stack

Python 3.10+, PyTorch, timm, torchvision, scikit-learn, pytorch-grad-cam, Gradio, FastAPI,
Hugging Face Spaces, pytest, ruff, GitHub Actions. Training runs on a free Kaggle GPU;
evaluation, the demo and the API run on a normal laptop CPU.

## Dataset

This project uses **30VNFoods** (Vietnamese Foods): 25,136 photos of 30 popular Vietnamese
dishes, collected and labelled by Quan Dang and co-authors.

- Download: [kaggle.com/quandang/vietnamese-foods](https://www.kaggle.com/quandang/vietnamese-foods)
- Project and labelling guideline: [github.com/ds4v/30VNFoods](https://github.com/ds4v/30VNFoods)
- Paper: [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/9530774)

**Licence and use.** The images are *not* included in this repository and are not
redistributed here; you download them yourself from Kaggle. Read the licence shown on the
Kaggle dataset page before using the data, and credit the authors as above. This repository
uses the dataset for education and a non-commercial portfolio demo only. A model trained on
it should not be used commercially unless the dataset licence allows it.

### 1. Download

**Option A - website (easiest):** sign in to Kaggle, open the dataset page, click
**Download**, and unzip the file into a `downloads/vietnamese-foods` folder inside this repo
(the `downloads/` and `data/` folders are git-ignored).

```bat
mkdir downloads\vietnamese-foods
tar -xf %USERPROFILE%\Downloads\archive.zip -C downloads\vietnamese-foods
```

(`tar` is built into Windows 10 and 11. Use the name of the zip you actually downloaded.)

**Option B - Kaggle CLI:** create an API token in Kaggle *Settings -> API*, then:

```bash
pip install kaggle
kaggle datasets download -d quandang/vietnamese-foods -p downloads/vietnamese-foods --unzip
```

### 2. Prepare train / val / test folders

```bash
python -m scripts.prepare_data --src downloads/vietnamese-foods --dst data --check-images
```

The script:

- finds the real dataset folder even if the zip adds wrapper folders (`Images/...`)
- keeps the dataset's own split if it already has `Train` / `Validate` / `Test` folders (any
  common spelling, any case), and carves a missing val or test split out of train
- otherwise splits **each class on its own** (stratified, 70 / 15 / 15 by default, fixed seed
  `42`), so every split has the same class balance and the split is reproducible
- with `--check-images`, opens every file and skips broken downloads that would crash training
- writes `data/class_counts.csv` and prints a count table, with a warning if some classes have
  far fewer images than others
- never overwrites prepared data unless you pass `--overwrite`

Result, in the layout that `torchvision.datasets.ImageFolder` expects:

```text
data/
├── train/<dish>/*.jpg
├── val/<dish>/*.jpg
├── test/<dish>/*.jpg
└── class_counts.csv
```

Tip: `--max-per-class 20 --dst data_small` makes a tiny copy of the dataset, useful to check
that training code runs on a laptop CPU before using a GPU.

## Training

Training needs a GPU. The easiest free option is the Kaggle notebook
[`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb): import it on Kaggle, add the
dataset as input, turn on the GPU and click *Run All*. It prepares the data, runs both
experiments below and plots them side by side.

The same script runs anywhere:

```bash
# 1. Baseline: freeze the pretrained backbone, train only the new 30-class layer
python -m src.train --data-dir data --baseline --epochs 5 --lr 1e-3

# 2. Fine-tune the whole network with augmentation
python -m src.train --data-dir data --epochs 10 --lr 3e-4

# Quick check on a laptop CPU with the tiny dataset (accuracy means nothing here)
python -m src.train --data-dir data_small --epochs 1 --img-size 128 --batch-size 16
```

What the script does:

- loads a [timm](https://huggingface.co/docs/timm) model pretrained on ImageNet
  (`--model efficientnet_b0` by default, any timm name works) and replaces its last layer
  with one output per dish
- **baseline mode** (`--baseline`): only the last layer learns (about 38k of 4M parameters);
  the backbone also keeps its pretrained BatchNorm statistics
- **fine-tune mode**: every layer learns; training images get random crops, flips and colour
  changes (augmentation) so the model does not memorise the training photos
- AdamW optimiser, cosine learning-rate schedule, label smoothing `0.1`, mixed precision on GPU
- after every epoch, measures validation accuracy and keeps only the best checkpoint

Each run writes to `runs/<model>-<baseline|finetune>/` (git-ignored):

| File | Content |
| --- | --- |
| `best.pt` | weights of the best epoch + class list, model name and image size |
| `metrics.csv` | one row per epoch: train / val loss and accuracy, learning rate, time |
| `summary.json` | best epoch, best val accuracy, training time - used for the Results table |

Main options (`python -m src.train --help` lists all): `--model`, `--epochs`, `--lr`,
`--batch-size`, `--img-size`, `--baseline`, `--output-dir`, `--seed`, `--num-workers`.

## Evaluation

The test split is only used here, once training is finished: the model never saw these photos,
and they were not used to pick the best epoch either, so the numbers are an honest estimate.

```bash
python -m src.evaluate --checkpoint runs/efficientnet_b0-finetune/best.pt --data-dir data
python -m src.evaluate --checkpoint runs/efficientnet_b0-baseline/best.pt --data-dir data
```

The Kaggle notebook runs both commands for you after training (step 6). Evaluation also works
on a laptop CPU: a few thousand test photos take a few minutes.

When both runs are evaluated, print the [Results](#results) table with your real numbers and
paste it into this README:

```bash
python -m scripts.results_table
```

Results go to `runs/<run>/eval-test/` (`--output-dir` to change, `--split val` for the
validation set):

| File | Content |
| --- | --- |
| `metrics.json` | accuracy, top-3 accuracy, macro and weighted F1 - for the Results table |
| `report.txt` | precision, recall and F1 of every dish (scikit-learn `classification_report`) |
| `confusion_matrix.png` | which dish is predicted for which; rows normalised, so the diagonal is recall |
| `confused_pairs.csv` | the most frequent "true -> predicted" mistakes, with counts |
| `mistakes.csv` / `mistakes.png` | every wrong prediction, the most confident ones first, as a table and a photo grid |
| `gradcam.png` | Grad-CAM heatmaps for some correct and some wrong predictions |

How to read them:

- **Macro F1** averages the F1 score of the 30 dishes with equal weight, so a dish the model
  is bad at pulls the score down even if it has few photos. Accuracy alone can hide that.
- **Top-3 accuracy** is the share of photos where the right dish is among the 3 best guesses:
  useful for an app that shows the user a short list to pick from.
- **Most confident mistakes** are where to look first: often a wrong label in the dataset, a
  photo with several dishes, or two dishes that really look alike.
- **Grad-CAM** ([pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam)) uses the
  gradients of the predicted class at the last convolutional block (`model.blocks[-1]` for
  EfficientNet) to colour the parts of the photo that drove the decision. Red on the food is
  good; red on the plate, the table or a watermark means the model learned a shortcut.

## Web demo (Gradio)

```bash
python app.py
```

Open <http://127.0.0.1:7860>, upload a photo or take one with the webcam, and the 3 most
likely dishes appear with their probabilities. When the best guess is below 50%, the page
says the model is not sure: the photo may show several dishes, or a dish outside the 30 it
knows (a classifier always picks one of its classes, so saying "not sure" matters).

- The model is loaded from `runs/efficientnet_b0-finetune/best.pt`. Use another one with the
  `MODEL_PATH` environment variable (Windows: `set MODEL_PATH=runs\efficientnet_b0-baseline\best.pt`,
  macOS/Linux: `export MODEL_PATH=...`).
- Put a few photos **you took yourself** in an `examples/` folder and they appear under the
  demo as one-click examples (dataset photos are not redistributed here, see
  [Dataset](#dataset)).
- Phone photos are rotated the right way up from their EXIF tag before prediction, and PNGs
  with transparency or greyscale photos are converted to RGB, like the training images.

From the command line, without the web page:

```bash
python -m src.predict path/to/photo.jpg
# 1. Pho                   93.4%
# 2. Bun bo Hue             3.1%
# 3. Hu tieu                1.2%
```

## REST API (FastAPI)

The same model behind an HTTP endpoint, for a mobile app or another backend:

```bash
uvicorn api:app --port 8000
```

| Endpoint | What it does |
| --- | --- |
| `GET /health` | `{"status": "ok", "model_loaded": true, "num_classes": 30}` |
| `POST /predict?top_k=3` | multipart upload with a field named `file`; returns the top-k dishes |
| `GET /docs` | interactive documentation (Swagger UI) where you can try the endpoints |

```bash
curl -F "file=@photo.jpg" "http://127.0.0.1:8000/predict?top_k=3"
```

`label` is the class name (the dataset's folder name for the dish). `curl` is built into
Windows 10 and 11, so the same command works in Command Prompt.

```json
{
  "filename": "photo.jpg",
  "predictions": [
    {"label": "Pho", "probability": 0.9342},
    {"label": "Bun bo Hue", "probability": 0.0311},
    {"label": "Hu tieu", "probability": 0.0118}
  ]
}
```

From Python:

```python
import requests

with open("photo.jpg", "rb") as f:
    response = requests.post("http://127.0.0.1:8000/predict", files={"file": f}, timeout=30)
print(response.json()["predictions"][0])
```

Errors are plain HTTP status codes with a `detail` message:

| Status | When |
| --- | --- |
| `400` | the file is empty or is not an image |
| `413` | the file is larger than 10 MB |
| `422` | no `file` field, or `top_k` outside 1-10 |
| `503` | no model loaded (checkpoint not found at startup; `/health` shows `model_loaded: false`) |

The model is loaded once when the server starts, not for every request. `/predict` is a
normal (not `async`) function, so FastAPI runs each prediction in a worker thread and a slow
request does not block the others.

## Deploy to Hugging Face Spaces

[Hugging Face Spaces](https://huggingface.co/spaces) hosts Gradio apps for free on a CPU. The
Space settings are in the YAML block at the top of this README (Gradio SDK, Python 3.10,
`app.py`). The model weights are never pushed to GitHub (`*.pt` is git-ignored); the deploy
script uploads them straight to the Space, which stores them with Git LFS.

1. Create a Hugging Face account and an access token with **Write** permission
   (*Settings -> Access Tokens*), then log in once: `hf auth login`.
2. Put the trained model at `runs/efficientnet_b0-finetune/best.pt` (downloaded from Kaggle,
   see [Training](#training)).
3. Check what will be uploaded, then deploy:

   ```bash
   python -m scripts.deploy_space --dry-run
   python -m scripts.deploy_space --space <your-hf-username>/vn-food-classifier
   ```

   Only `README.md`, `app.py`, `requirements.txt`, `src/`, `examples/` and the checkpoint are
   uploaded. The Space is created if it does not exist.
4. Open `https://huggingface.co/spaces/<your-hf-username>/vn-food-classifier`. The first
   build takes a few minutes (it installs PyTorch). Put this link at the top of the README.

Run the same command again after changing the code or retraining. Things to know about the
free Space: it runs on a CPU (about a second per photo), and it goes to sleep after a while
without visitors, so the first visit after that takes longer.

## Run locally

Python 3.10 or newer. Tests build tiny fake images on the fly and train, evaluate and serve a
model with random weights, so they need no dataset, GPU, internet or trained checkpoint. CI
runs `ruff` and `pytest` on Python 3.10 and 3.12 for every push.

**Windows (Command Prompt):**

```bat
git clone https://github.com/Hieu3945/vn-food-classifier.git
cd vn-food-classifier
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

**macOS / Linux:**

```bash
git clone https://github.com/Hieu3945/vn-food-classifier.git
cd vn-food-classifier
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
```

## Limitations

- Photos come from the web: real user photos (bad light, half-eaten dishes, several dishes on
  one tray) will be harder; the test set does not fully show this.
- Some dishes look alike (different noodle soups), so per-class recall matters more than the
  overall accuracy.
- The model only knows 30 dishes and always answers with one of them; the low-confidence
  message is a simple guard, not a real "unknown dish" detector.
- The dataset licence limits use to non-commercial projects unless it says otherwise (see
  [Dataset](#dataset)).

## What I would add for production

- **Smaller, faster model:** export to ONNX (or quantise to int8) to cut CPU latency and the
  Docker image size, and measure latency per photo next to accuracy.
- **"None of these" handling:** train with a background / non-food class, or calibrate the
  confidence threshold on a validation set, instead of a fixed 50%.
- **Real-user data loop:** log the photos users correct (with consent), relabel them and
  retrain; web photos are cleaner than real phone photos.
- **API hardening:** API keys and rate limiting, a Dockerfile, request logging and
  monitoring of the prediction distribution to notice drift.

## Author

Built by [Phạm Trung Hiếu](https://github.com/Hieu3945) - Python and AI developer
(LLM apps, RAG, computer vision, automation). Open to freelance projects.

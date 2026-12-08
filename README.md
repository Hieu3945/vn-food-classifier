# Vietnamese Food Classifier

Recognise 30 popular Vietnamese dishes (phở, bánh mì, cơm tấm, bún bò Huế...) from a single
photo, using transfer learning on a pretrained EfficientNet-B0.

**Live demo:** _coming soon (Hugging Face Spaces)_

<!-- Add a short screen recording or screenshot here: ![demo](assets/demo.gif) -->

## The problem

Restaurant, delivery and food-logging apps want users to snap a photo instead of typing a
dish name. Generic image models know "soup" or "sandwich", not *bún bò Huế* vs *phở*. This
project fine-tunes a pretrained model on 25,000+ labelled photos of Vietnamese food, measures
it honestly on images it never saw during training, and shows where and why it still makes
mistakes.

## Results

| Experiment | Test accuracy | Macro F1 | Train time |
| --- | --- | --- | --- |
| Baseline: frozen backbone, train the last layer only | _coming soon_ | _coming soon_ | _coming soon_ |
| Fine-tune the whole EfficientNet-B0 + augmentation | _coming soon_ | _coming soon_ | _coming soon_ |

All numbers are measured on the held-out **test** split with `src/evaluate.py` (see
[Evaluation](#evaluation)). Confusion matrix, most frequent mistakes and Grad-CAM heatmaps
will be added here after training.

## How it works

```mermaid
flowchart LR
    A[Kaggle download] --> B["prepare_data.py<br/>train / val / test folders"]
    B --> C["train.py<br/>fine-tune EfficientNet-B0"]
    C --> D["evaluate.py<br/>report, confusion matrix, Grad-CAM"]
    C --> E["app.py (Gradio demo)<br/>api.py (FastAPI)"]
```

1. **Prepare** - split the photos into train / val / test folders, one sub-folder per dish
   (done, see [Dataset](#dataset))
2. **Train** - start from an EfficientNet-B0 pretrained on ImageNet (`timm`), first train only
   the last layer as a baseline, then fine-tune the whole network with augmentation, keeping
   the checkpoint with the best validation accuracy (done, see [Training](#training))
3. **Evaluate** - per-class precision / recall, confusion matrix, the most confident mistakes,
   and Grad-CAM heatmaps that show which part of the photo the model looked at (done, see
   [Evaluation](#evaluation))
4. **Serve** - a Gradio web demo and a FastAPI `POST /predict` endpoint (planned)

## Tech stack

Python, PyTorch, timm, torchvision, scikit-learn, pytorch-grad-cam, Gradio, FastAPI.
Training runs on a free Kaggle GPU; everything else runs on a normal laptop.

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

## Run locally

```bash
git clone https://github.com/Hieu3945/vn-food-classifier.git
cd vn-food-classifier
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests build tiny fake images on the fly and train and evaluate a model with random weights,
so they need no dataset, GPU or internet.

## Project structure

```text
vn-food-classifier/
├── scripts/prepare_data.py   # download folder -> data/train|val|test/<class>/
├── src/train.py              # fine-tune a timm model, save best checkpoint + metrics
├── src/evaluate.py           # test-set report, confusion matrix, mistakes, Grad-CAM
├── notebooks/
│   └── train_kaggle.ipynb    # run the training on a free Kaggle GPU
├── tests/                    # pytest suite, runs without the dataset or a GPU
├── requirements.txt          # runtime dependencies
└── requirements-dev.txt      # + pytest and ruff
```

## Limitations and next steps

- Photos come from the web: real user photos (bad light, half-eaten dishes, several dishes on
  one tray) will be harder; the test set does not fully show this.
- Some dishes look alike (different noodle soups), so per-class recall matters more than the
  overall accuracy.
- Planned: Gradio demo on Hugging Face Spaces and a FastAPI endpoint.

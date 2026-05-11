# AI Deepfake Image Detection System

A lightweight Python system for screening uploaded images for possible deepfake
or manipulation signals. The project includes:

- An explainable image-forensics detector that produces a risk score, label,
  confidence level, feature breakdown, and plain-language explanations.
- A Flask web interface for uploading JPG, PNG, or WEBP images.
- A command-line interface for batch-friendly local analysis.
- Automated tests for detector behavior and upload validation.

> This is a demo baseline, not a court-ready authenticity verdict. For
> production use, pair the forensic features with a validated model trained on a
> representative dataset and human review.

## How it works

The detector resizes each image and combines five forensic indicators when
Pillow is installed. In minimal environments it falls back to deterministic
byte-level image-container signals so the CLI and tests remain usable:

1. Error-level or byte-distribution variance.
2. High-frequency residual noise.
3. RGB channel or byte-pair disagreement.
4. Container and compression artifacts.
5. Edge or transition sharpness inconsistency.

These signals are weighted into a 0–100 risk score and mapped to one of three
labels: `Low deepfake risk`, `Needs review`, or `High deepfake risk`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

## Run the web app

```bash
flask --app app run
```

Open <http://127.0.0.1:5000>, upload an image, and review the risk score and
forensic explanations.

## Run the CLI

```bash
deepfake-detect path/to/image.jpg
```

For JSON output:

```bash
deepfake-detect path/to/image.jpg --json
```

## Test

```bash
pytest
```

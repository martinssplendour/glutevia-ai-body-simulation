# Glutevia AI Body Simulation

Glutevia AI Body Simulation is a Flask-based prototype for body-image transformation and 3D visualisation workflows. It combines a Pix2Pix-style image transformation pipeline, region masks, optional shape adjustment, 3D model viewing routes, and AI-assisted generation hooks.

## What This Project Does

The app explores a sensitive aesthetic/medical-adjacent workflow: taking a pre-operative or source body image, applying a learned image-to-image model, adjusting body-shape parameters, and presenting image/3D outputs through a web interface.

This cleaned repository is based on `Downloads\Glutevia`, which is the most complete Glutevia app. Older Pictures-folder copies contain research notebooks, checkpoints, generated outputs, zip archives, and Gradio flagged data; those are not included here.

## Work Included

- Flask backend for upload, prediction, masks, temporary output routing, and 3D asset serving.
- Pix2Pix-style U-Net generator definition with attention blocks.
- Mask-based input pipeline for region-of-interest transformations.
- Body shape adjustment logic for waist and buttocks parameters.
- Optional 3D model generation/serving flow.
- HTML templates and safe static UI assets.
- Public-safe handling for excluded model checkpoints.

## Important Model Note

The original local project contained large private `.pth` model checkpoint files. They are intentionally excluded from this public repository. The app now starts without the checkpoint and explains that real inference requires placing a compatible file at:

```text
checkpoints/3best_pix2pix.pth
```

## Project Structure

```text
backend.py
serve_frontend.py
requirements.txt
templates/
static/
mask/
3dserver/
docs/
.env.example
.gitignore
README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python backend.py
```

## Public Repo Notes

This cleaned version excludes `.env`, virtualenvs, uploads, temp images, generated videos, generated 3D models, private checkpoints, raw datasets, Gradio flagged data, and body-image archives.

## Ethics And Safety

This is a research/portfolio prototype only. It is not a clinical tool, not surgical planning software, not a medical device, and not suitable for decision-making without consent controls, clinical validation, risk review, and regulatory oversight.

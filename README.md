# LeafNet Plant Disease Detection

Flask-based web app for plant leaf disease detection using a trained PyTorch model.

## Project Structure

- `app.py` — Flask backend + inference API
- `model2_leafnet_best_v2 (2).pt` — trained model weights
- `prescriptions.json` — treatment/prescription data
- `static/` — frontend files (`index.html`, `styles.css`, `script.js`)

## Requirements

Install dependencies (example):

```bash
pip install flask flask-cors torch timm numpy pillow
```

## Run Locally

```bash
cd /Users/priyanshusharma/major_project_backend
/usr/bin/python3 app.py
```

Open in browser:

- http://127.0.0.1:5001

## API

- `POST /predict`
  - Form-data key: `image`
  - Returns prediction, confidence, severity, and prescription details.

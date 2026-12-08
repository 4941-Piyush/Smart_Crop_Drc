# LeafNet Plant Disease Detection

LeafNet is a web application that analyzes plant leaf images to identify diseases and estimate their severity. It combines a Flask backend, a trained PyTorch model, and a browser-based interface to present predictions and treatment information.

## Features

- Upload leaf images for disease detection and healthy-leaf identification.
- View prediction probabilities and estimated disease severity.
- Access disease descriptions, treatment information, and prevention tips.
- Run inference on a CUDA-enabled GPU when available, with CPU support as a fallback.

## Technology Stack

- **Backend:** Python, Flask, Flask-CORS
- **Machine learning:** PyTorch, timm, LeafNetV2 (EfficientNet-B0 with CBAM)
- **Image processing:** Pillow, NumPy
- **Frontend:** HTML, CSS, JavaScript

## Project Structure

```text
.
├── Backend/
│   ├── app.py                          # Flask application and prediction API
│   ├── model/
│   │   └── model2_leafnet_best_v2 (2).pt # Trained model weights
│   ├── prescriptions.json              # Treatment and prevention data
│   └── requirment.txt                  # Python dependencies
├── Frontend/
│   ├── index.html
│   ├── styles.css
│   └── script.js
└── README.md
```

## Getting Started

Install Python and pip before proceeding. Run the following commands from the repository root.

### 1. Install Dependencies

```bash
python -m pip install -r Backend/requirment.txt
```

### 2. Start the Application

Ensure the trained model file shown in the project structure is present, then run:

```bash
python Backend/app.py
```

### 3. Open the Interface

Visit [http://localhost:5001](http://localhost:5001) in your browser. The Flask application serves both the frontend and the prediction API.

Upload a leaf image to view the predicted disease, confidence scores, severity estimate, and related treatment information.

## Deploy on Render

Push this repository, including the trained model in `Backend/model/`, to GitHub, GitLab, or Bitbucket. In Render, create a **Web Service** and connect the repository.

Use these settings:

| Setting | Value |
| --- | --- |
| Language | Python 3 |
| Root Directory | Leave empty (repository root) |
| Build Command | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install -r Backend/requirment.txt` |
| Start Command | `gunicorn --chdir Backend app:app --bind 0.0.0.0:$PORT --workers 1 --worker-class gthread --threads 2 --timeout 120` |
| Health Check Path | `/health` |

Render supplies the `PORT` environment variable. Gunicorn uses one worker with two threads so health checks can respond during prediction, with a 120-second worker timeout. The application accepts one prediction at a time; overlapping predictions receive HTTP 503 with a retry message. PyTorch defaults to one CPU thread, configurable with `TORCH_NUM_THREADS`. Gunicorn is installed on Render's Linux runtime; it is skipped during native Windows installation.

The build command installs CPU-only PyTorch to avoid unnecessary CUDA packages. If updating an existing service, save both commands in Render and clear the build cache when switching from CUDA packages.

The same service hosts the frontend and API. Once deployment completes, open the service's Render URL to use the application.

PyTorch and model inference can require more memory than a free instance provides. Check deployment logs and memory usage, and select a larger instance if the service runs out of memory. Free services also spin down after inactivity, so the first request after an idle period can take longer.

See the [Render Flask deployment guide](https://render.com/docs/deploy-flask) and [free-service limitations](https://render.com/docs/free) for platform details.

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the web interface. |
| `GET` | `/health` | Returns service status, model name, and inference device. |
| `POST` | `/predict` | Analyzes an uploaded leaf image. |

### Prediction Request

Send a `multipart/form-data` request to `/predict` with the image file in the `image` field.

The response includes the primary disease, prediction probabilities, estimated severity, disease description, treatment information, and prescription details.

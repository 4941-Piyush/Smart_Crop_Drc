import os
import io
import json
import threading
import torch
import torch.nn as nn
import timm
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS


# ─── App Setup ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "Frontend"))

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)

# Keep CPU inference from oversubscribing small hosting instances.
torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
prediction_lock = threading.Lock()


# ─── Constants ────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(
    BASE_DIR, "model", "model2_leafnet_best_v2 (2).pt"
)
IMG_SIZE = 224
THRESHOLD = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "healthy", "Leaf blight", "alternaria leaf spot", "anthracnose",
    "bacterial blight", "bacterial spot", "bacterial wilt", "black measles",
    "black rot", "blast", "brown spot", "brown streak disease", "citrus greening",
    "common rust", "downy mildew", "early blight", "gray leaf spot", "gray spot",
    "green mottle", "late blight", "leaf blight", "leaf curl", "leaf mold",
    "leaf scorch", "leafroll virus", "mosaic disease", "mosaic virus", "nematode",
    "northern leaf blight", "pests", "phytophthora", "powdery mildew",
    "red spider mite", "rust", "scab", "septoria leaf spot", "slug sawfly",
    "spider mites", "target spot", "tungro",
]
NUM_CLASSES = len(CLASS_NAMES)

DISEASE_INFO = {
    "healthy": {
        "description": "The leaf appears perfectly healthy with no signs of disease or infection.",
        "treatment": "No treatment needed. Continue regular watering, fertilization, and care.",
        "color": "#22c55e",
    },
    "Leaf blight": {
        "description": "A destructive disease causing rapid death and browning of plant tissue.",
        "treatment": "Apply copper-based fungicides and remove all infected leaves promptly.",
        "color": "#ef4444",
    },
    "alternaria leaf spot": {
        "description": "Fungal disease producing dark circular spots with concentric rings.",
        "treatment": "Apply mancozeb or chlorothalonil fungicide; improve air circulation.",
        "color": "#f97316",
    },
    "anthracnose": {
        "description": "Fungal disease causing dark, sunken, water-soaked lesions on leaves.",
        "treatment": "Use copper-based sprays; prune infected parts and improve drainage.",
        "color": "#f97316",
    },
    "bacterial blight": {
        "description": "Bacteria cause water-soaked spots that turn brown and kill leaf tissue.",
        "treatment": "Apply copper bactericide; avoid overhead irrigation.",
        "color": "#ef4444",
    },
    "bacterial spot": {
        "description": "Small water-soaked spots with yellow halos on leaf surface.",
        "treatment": "Copper hydroxide sprays; practice crop rotation.",
        "color": "#f97316",
    },
    "bacterial wilt": {
        "description": "Bacteria block water movement in vessels, causing rapid wilting.",
        "treatment": "Remove infected plants immediately; control insect vectors.",
        "color": "#dc2626",
    },
    "black measles": {
        "description": "Fungal infection causing dark spots on berries, leaves, and canes.",
        "treatment": "Bordeaux mixture treatment; prune and destroy infected canes.",
        "color": "#7c3aed",
    },
    "black rot": {
        "description": "Fungal disease causing black rotting of fruit and dark leaf spots.",
        "treatment": "Remove mummified fruit; apply captan or mancozeb fungicide.",
        "color": "#7c3aed",
    },
    "blast": {
        "description": "Serious rice fungal disease causing grey-green water-soaked lesions.",
        "treatment": "Apply tricyclazole or isoprothiolane fungicide; use resistant varieties.",
        "color": "#dc2626",
    },
    "brown spot": {
        "description": "Circular brown spots with yellow halos, often nutrient-related.",
        "treatment": "Improve soil fertility; apply mancozeb or zineb fungicide.",
        "color": "#a16207",
    },
    "brown streak disease": {
        "description": "Cassava viral disease causing brown streaks on stems and chlorosis.",
        "treatment": "Use virus-free planting material; control whitefly vectors.",
        "color": "#dc2626",
    },
    "citrus greening": {
        "description": "Bacterial disease causing asymmetric yellowing and bitter, misshapen fruit.",
        "treatment": "Control Asian citrus psyllid vectors; remove and destroy infected trees.",
        "color": "#eab308",
    },
    "common rust": {
        "description": "Fungal disease forming orange-brown rust pustules on leaf surfaces.",
        "treatment": "Apply triazole fungicide; use resistant corn varieties.",
        "color": "#f97316",
    },
    "downy mildew": {
        "description": "Water mold causing yellow angular patches with white fluffy mold beneath.",
        "treatment": "Reduce humidity; apply mancozeb or metalaxyl fungicide.",
        "color": "#84cc16",
    },
    "early blight": {
        "description": "Fungal spots with distinctive concentric rings forming a target pattern.",
        "treatment": "Crop rotation; apply chlorothalonil or mancozeb fungicide.",
        "color": "#f97316",
    },
    "gray leaf spot": {
        "description": "Rectangular gray-brown lesions running parallel to leaf veins.",
        "treatment": "Apply foliar fungicide; plant resistant varieties.",
        "color": "#6b7280",
    },
    "gray spot": {
        "description": "Circular gray spots with darker borders on leaf surface.",
        "treatment": "Apply fungicide; ensure proper plant spacing for airflow.",
        "color": "#6b7280",
    },
    "green mottle": {
        "description": "Viral disease causing green mottling and mosaic-like patterns.",
        "treatment": "Control aphid vectors; use certified virus-free planting material.",
        "color": "#22c55e",
    },
    "late blight": {
        "description": "Destructive water mold causing dark lesions with white mold at margins.",
        "treatment": "Apply mancozeb or metalaxyl; destroy all infected plant material.",
        "color": "#dc2626",
    },
    "leaf blight": {
        "description": "Fungal or bacterial pathogen causing rapid browning and death of leaves.",
        "treatment": "Apply copper bactericide; remove and burn infected leaves.",
        "color": "#ef4444",
    },
    "leaf curl": {
        "description": "Viral disease transmitted by whiteflies causing leaf curling and yellowing.",
        "treatment": "Control whitefly with imidacloprid; use reflective mulches.",
        "color": "#f97316",
    },
    "leaf mold": {
        "description": "Fungal disease causing pale green to yellow spots with gray-green mold.",
        "treatment": "Reduce humidity; apply chlorothalonil or copper fungicide.",
        "color": "#84cc16",
    },
    "leaf scorch": {
        "description": "Bacterial or environmental stress causing brown scorching at leaf margins.",
        "treatment": "Ensure adequate irrigation; apply copper-based bactericide.",
        "color": "#f97316",
    },
    "leafroll virus": {
        "description": "Potato virus causing leaf rolling upward and purple discoloration.",
        "treatment": "Control aphid vectors; use certified virus-free seed tubers.",
        "color": "#eab308",
    },
    "mosaic disease": {
        "description": "Cassava viral disease causing yellow-green mosaic and leaf distortion.",
        "treatment": "Use resistant varieties; control whitefly vector populations.",
        "color": "#eab308",
    },
    "mosaic virus": {
        "description": "Viral infection causing irregular yellow-green mosaic discoloration.",
        "treatment": "Remove infected plants; control aphid and whitefly vectors.",
        "color": "#eab308",
    },
    "nematode": {
        "description": "Root-knot nematodes feeding on roots causing stunted, yellowed growth.",
        "treatment": "Apply nematicide; use solarization or biological nematode control.",
        "color": "#a16207",
    },
    "northern leaf blight": {
        "description": "Fungal disease causing large, cigar-shaped gray-green lesions.",
        "treatment": "Apply propiconazole or azoxystrobin; plant resistant varieties.",
        "color": "#dc2626",
    },
    "pests": {
        "description": "Insect pest feeding damage causing holes, notching, or stippling.",
        "treatment": "Apply appropriate insecticide; introduce beneficial biological controls.",
        "color": "#f97316",
    },
    "phytophthora": {
        "description": "Water mold causing crown and root rot with dark brown lesions.",
        "treatment": "Apply metalaxyl; improve soil drainage significantly.",
        "color": "#dc2626",
    },
    "powdery mildew": {
        "description": "Fungal disease producing distinctive white powdery coating on leaves.",
        "treatment": "Apply sulfur or potassium bicarbonate; improve air circulation.",
        "color": "#d1d5db",
    },
    "red spider mite": {
        "description": "Tiny mites causing characteristic bronzing, stippling, and fine webbing.",
        "treatment": "Apply miticide or neem oil; increase ambient humidity.",
        "color": "#ef4444",
    },
    "rust": {
        "description": "Fungal disease forming orange-brown powdery pustules on leaf undersides.",
        "treatment": "Apply triazole fungicide; remove and destroy infected plant material.",
        "color": "#f97316",
    },
    "scab": {
        "description": "Fungal disease causing rough, corky, scab-like lesions on leaves and fruit.",
        "treatment": "Apply captan or mancozeb; improve orchard sanitation.",
        "color": "#a16207",
    },
    "septoria leaf spot": {
        "description": "Fungal disease causing small circular spots with dark brown borders.",
        "treatment": "Apply chlorothalonil; practice strict crop rotation.",
        "color": "#7c3aed",
    },
    "slug sawfly": {
        "description": "Sawfly larvae skeletonizing leaf tissue, leaving transparent patches.",
        "treatment": "Apply carbaryl or pyrethrin insecticide; hand-pick larvae.",
        "color": "#8b5cf6",
    },
    "spider mites": {
        "description": "Tiny arachnids causing yellowing, stippling, and characteristic fine webbing.",
        "treatment": "Apply miticide or insecticidal soap; increase humidity levels.",
        "color": "#ef4444",
    },
    "target spot": {
        "description": "Fungal disease creating circular bull's-eye target-like ring lesions.",
        "treatment": "Apply foliar fungicide; remove infected plant debris.",
        "color": "#f97316",
    },
    "tungro": {
        "description": "Rice viral disease causing yellow-orange leaf discoloration and stunting.",
        "treatment": "Control green leafhopper vectors; plant tungro-resistant rice varieties.",
        "color": "#eab308",
    },
}


# ─── Model Architecture ───────────────────────────────────────────────────────
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg = self.fc(self.avg_pool(x).view(b, c))
        mx = self.fc(self.max_pool(x).view(b, c))
        return x * self.sigmoid(avg + mx).view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx, _ = x.max(dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.sa(self.ca(x))


class LeafNetV2(nn.Module):
    def __init__(self, num_classes=40):
        super().__init__()

        self.backbone = timm.create_model(
            "efficientnet_b0", pretrained=False
        )
        num_features = self.backbone.num_features  # 1280

        self.backbone.classifier = nn.Identity()
        self.backbone.global_pool = nn.Identity()

        self.cbam = CBAM(num_features)
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.disease_head = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

        self.severity_head = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        f = self.backbone(x)
        f = self.cbam(f)
        f = self.pool(f).flatten(1)
        return self.disease_head(f), self.severity_head(f)


# ─── Load Prescriptions ──────────────────────────────────────────────────────
PRESCRIPTIONS_PATH = os.path.join(BASE_DIR, "prescriptions.json")

try:
    with open(PRESCRIPTIONS_PATH, "r") as f:
        PRESCRIPTIONS = json.load(f)
    print(
        f"[LeafNet] Prescriptions loaded ✓ ({len(PRESCRIPTIONS)} entries)"
    )
except Exception as e:
    print(f"[LeafNet] Warning: could not load prescriptions.json — {e}")
    PRESCRIPTIONS = {}


# ─── Load Model ──────────────────────────────────────────────────────────────
print(f"[LeafNet] Loading model on {DEVICE}...")

model = LeafNetV2(num_classes=NUM_CLASSES)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False,
)

if isinstance(checkpoint, dict):
    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get(
            "state_dict",
            checkpoint.get("model", checkpoint),
        ),
    )
else:
    state_dict = checkpoint

model.load_state_dict(state_dict, strict=False)
model.to(DEVICE)
model.eval()

# Release checkpoint tensors after copying weights into the inference model.
del state_dict, checkpoint

print("[LeafNet] Model loaded ✓")


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)

    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD

    tensor = (
        torch.from_numpy(arr)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
    )
    return tensor.to(DEVICE)


# ─── Routes ──────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Reserve the other server thread for health checks and lightweight requests.
    if not prediction_lock.acquire(blocking=False):
        return jsonify({
            "error": "Another image is being analyzed. Please try again shortly."
        }), 503

    try:
        tensor = preprocess(file.read())

        with torch.no_grad():
            logits, sev_raw = model(tensor)
            probs = torch.sigmoid(logits).cpu().numpy()[0]
            sev_val = float(sev_raw.cpu().numpy()[0][0])

        scores = sorted(
            [
                {
                    "name": CLASS_NAMES[i],
                    "probability": float(probs[i]),
                }
                for i in range(NUM_CLASSES)
            ],
            key=lambda x: x["probability"],
            reverse=True,
        )

        detected = [
            c for c in scores
            if c["probability"] >= THRESHOLD
            and c["name"] != "healthy"
        ]

        healthy_prob = float(probs[0])
        is_healthy = healthy_prob >= THRESHOLD and len(detected) == 0

        if sev_val < 0.2:
            sev_label, sev_color = "Minimal", "#22c55e"
        elif sev_val < 0.45:
            sev_label, sev_color = "Mild", "#eab308"
        elif sev_val < 0.7:
            sev_label, sev_color = "Moderate", "#f97316"
        else:
            sev_label, sev_color = "Severe", "#ef4444"

        if is_healthy:
            sev_label, sev_color = "None", "#22c55e"

        primary = (
            "healthy"
            if is_healthy
            else (
                detected[0]["name"]
                if detected
                else scores[0]["name"]
            )
        )

        info = DISEASE_INFO.get(
            primary,
            {
                "description": f"Detected: {primary}",
                "treatment": "Consult a plant expert.",
                "color": "#ef4444",
            },
        )

        # Prescription lookup (case-insensitive key match)
        rx_key = primary.lower()
        rx = PRESCRIPTIONS.get(
            rx_key,
            PRESCRIPTIONS.get(primary, {}),
        )

        if not rx:
            for k, v in PRESCRIPTIONS.items():
                if k.lower() == rx_key:
                    rx = v
                    break

        # Severity-aware note from prescription
        sev_note = ""
        if rx and "severity_note" in rx:
            sev_note = rx["severity_note"].get(
                sev_label.lower(), ""
            )

        return jsonify({
            "is_healthy": is_healthy,
            "primary_disease": primary,
            "healthy_probability": round(healthy_prob * 100, 1),
            "severity_score": round(sev_val * 100, 1),
            "severity_label": sev_label,
            "severity_color": sev_color,
            "detected_diseases": [
                {
                    "name": d["name"],
                    "probability": round(d["probability"] * 100, 1),
                    "color": DISEASE_INFO.get(
                        d["name"], {}
                    ).get("color", "#ef4444"),
                }
                for d in detected
            ],
            "top_predictions": [
                {
                    "name": c["name"],
                    "probability": round(c["probability"] * 100, 1),
                    "color": DISEASE_INFO.get(
                        c["name"], {}
                    ).get("color", "#6b7280"),
                }
                for c in scores[:8]
            ],
            "description": info.get("description", ""),
            "treatment": info.get("treatment", ""),
            "result_color": (
                "#22c55e"
                if is_healthy
                else info.get("color", "#ef4444")
            ),
            "threshold": THRESHOLD,
            "model_info": {
                "name": "LeafNetV2",
                "backbone": "EfficientNet-B0 + CBAM",
                "num_classes": NUM_CLASSES,
                "val_macro_f1": 0.9092,
            },
            "prescription": {
                "immediate_action": rx.get("immediate_action", ""),
                "chemical_treatment": rx.get("chemical_treatment", []),
                "organic_alternatives": rx.get("organic_alternatives", []),
                "prevention_tips": rx.get("prevention_tips", []),
                "severity_note": sev_note,
            },
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    finally:
        prediction_lock.release()


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model": "LeafNetV2",
        "device": str(DEVICE),
    })


if __name__ == "__main__":
    app.run(
        debug=False,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5001")),
    )

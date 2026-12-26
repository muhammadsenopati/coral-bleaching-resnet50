import os
import ssl
import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

ssl._create_default_https_context = (
    lambda: ssl.create_default_context(cafile=certifi.where())
)

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2


MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
LABELS = ["CORAL", "CORAL_BL"]


def _load_checkpoint(path):
    """Membaca checkpoint pada CPU."""
    return torch.load(path, map_location="cpu", weights_only=False)


def load_checkpoint_metadata(path):
    """Mengambil informasi konfigurasi dari checkpoint."""
    ckpt = _load_checkpoint(path)

    if not isinstance(ckpt, dict):
        return {
            "scenario": "-",
            "loss": "-",
            "seed": "-",
            "best_epoch": "-",
        }

    return {
        key: ckpt.get(key, "-")
        for key in ["scenario", "loss", "seed", "best_epoch"]
    }


def _extract_state_dict(ckpt):
    """
    Mengambil state dict dari beberapa format checkpoint umum.
    Mendukung key: state, state_dict, model_state_dict, atau model.
    """
    if not isinstance(ckpt, dict):
        raise ValueError("Checkpoint harus berupa dictionary.")

    for key in ["state", "state_dict", "model_state_dict", "model"]:
        candidate = ckpt.get(key)
        if isinstance(candidate, dict) and candidate:
            return candidate

    # Checkpoint mungkin langsung berisi pasangan nama bobot dan tensor.
    if ckpt and all(torch.is_tensor(value) for value in ckpt.values()):
        return ckpt

    raise ValueError(
        "Bobot model tidak ditemukan. Key checkpoint yang tersedia: "
        f"{list(ckpt.keys())}"
    )


def _clean_state_dict(state):
    """
    Menghapus prefix umum dari nama bobot, misalnya:
    module.layer4.0.conv1.weight -> layer4.0.conv1.weight
    model.fc.weight -> fc.weight
    """
    cleaned = {}

    for key, value in state.items():
        if not torch.is_tensor(value):
            continue

        new_key = key

        # Ulangi karena checkpoint bisa punya lebih dari satu prefix.
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "model.", "network.", "net."):
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
                    changed = True

        cleaned[new_key] = value

    return cleaned


def _clahe_pil(image):
    """Menerapkan CLAHE pada kanal luminance dalam ruang warna LAB."""
    rgb = np.array(image.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    enhanced_lab = cv2.merge(
        (clahe.apply(l_channel), a_channel, b_channel)
    )
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

    return Image.fromarray(enhanced_rgb)


def _make_transform(scenario):
    operations = [transforms.Resize((224, 224))]

    if scenario == "S3_CLAHE_AUG":
        operations.append(transforms.Lambda(_clahe_pil))

    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )

    return transforms.Compose(operations)


def _load_research_weights(model, state):
    """
    Memuat bobot layer4 dan fc dari checkpoint penelitian.
    Bobot backbone lainnya tetap memakai inisialisasi ImageNet.
    """
    model_state = model.state_dict()

    # Ambil hanya bobot layer4 dan fc yang namanya ada di model
    # dan bentuk tensor-nya cocok.
    compatible = {}
    shape_mismatches = []

    for key, value in state.items():
        if not key.startswith(("layer4.", "fc.")):
            continue

        if key not in model_state:
            continue

        if tuple(value.shape) != tuple(model_state[key].shape):
            shape_mismatches.append(
                f"{key}: checkpoint {tuple(value.shape)} "
                f"vs model {tuple(model_state[key].shape)}"
            )
            continue

        compatible[key] = value

    required_keys = {
        key
        for key in model_state
        if key.startswith(("layer4.", "fc."))
    }
    missing_required = sorted(required_keys - set(compatible))

    if missing_required:
        details = [
            "Checkpoint tidak menyediakan bobot layer4 dan fc yang lengkap."
        ]

        if shape_mismatches:
            details.append(
                "Bentuk bobot berbeda: " + "; ".join(shape_mismatches[:8])
            )

        details.append(
            "Contoh bobot yang tidak ditemukan: "
            + ", ".join(missing_required[:12])
        )

        raise RuntimeError(" ".join(details))

    # Muat bobot yang cocok. Backbone lainnya tetap dari ImageNet.
    model.load_state_dict(compatible, strict=False)


def predict_image(image, checkpoint_path):
    """Memprediksi gambar sebagai CORAL atau CORAL_BL."""
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Menggunakan backbone ResNet-50 pretrained ImageNet.
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    # Model penelitian melakukan fine-tuning pada layer4 dan fc.
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    model.fc = nn.Linear(model.fc.in_features, len(LABELS))

    ckpt = _load_checkpoint(checkpoint_path)
    state = _clean_state_dict(_extract_state_dict(ckpt))

    _load_research_weights(model, state)

    model = model.to(device)
    model.eval()

    scenario = ckpt.get("scenario", "S1_ORIGINAL")
    image_tensor = (
        _make_transform(scenario)(image.convert("RGB"))
        .unsqueeze(0)
        .to(device)
    )

    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

    predicted_index = int(np.argmax(probabilities))

    return {
        "label": LABELS[predicted_index],
        "confidence": float(probabilities[predicted_index] * 100),
        "probabilities": [
            round(float(probability * 100), 2)
            for probability in probabilities
        ],
    }
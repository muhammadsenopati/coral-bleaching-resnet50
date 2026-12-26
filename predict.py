from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2

MEAN=[0.485,0.456,0.406]
STD=[0.229,0.224,0.225]
LABELS=["CORAL","CORAL_BL"]

def load_checkpoint_metadata(path):
    ckpt=torch.load(path,map_location="cpu",weights_only=False)
    return {k:ckpt.get(k,"-") for k in ["scenario","loss","seed","best_epoch"]}

def _clahe_pil(image):
    rgb=np.array(image.convert("RGB"))
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    l,a,b=cv2.split(lab)
    op=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
    lab2=cv2.merge((op.apply(l),a,b))
    result=cv2.cvtColor(lab2,cv2.COLOR_LAB2RGB)
    return Image.fromarray(result)

def _make_transform(scenario):
    ops=[transforms.Resize((224,224))]
    # Training used CLAHE for both training and evaluation transforms in S3.
    if scenario=="S3_CLAHE_AUG":
        ops.append(transforms.Lambda(_clahe_pil))
    ops.extend([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    return transforms.Compose(ops)

def predict_image(image,checkpoint_path):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Critical: checkpoints contain only layer4 and fc; restore frozen layers
    # from the same ImageNet-pretrained ResNet-50 initialization used in training.
    model=models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    for p in model.parameters(): p.requires_grad=False
    for p in model.layer4.parameters(): p.requires_grad=True
    model.fc=nn.Linear(model.fc.in_features,2)
    ckpt=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    if "state" not in ckpt: raise ValueError("Checkpoint tidak memiliki key 'state'.")
    state=ckpt["state"]
    missing,unexpected=model.load_state_dict(state,strict=False)
    expected_missing=[k for k in model.state_dict() if not k.startswith(("layer4.","fc."))]
    if set(missing)!=set(expected_missing) or unexpected:
        raise RuntimeError("Struktur bobot checkpoint tidak sesuai dengan model penelitian.")
    model.to(device).eval()
    scenario=ckpt.get("scenario","S1_ORIGINAL")
    x=_make_transform(scenario)(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs=torch.softmax(model(x),dim=1)[0].cpu().numpy()
    idx=int(np.argmax(probs))
    return {"label":LABELS[idx],"confidence":float(probs[idx]*100),
            "probabilities":[round(float(p*100),2) for p in probs]}

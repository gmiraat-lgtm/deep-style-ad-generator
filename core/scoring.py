"""CV Scoring Module with NIMA"""
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import cv2
from torchvision import transforms, models

class NIMAModel(nn.Module):
    def __init__(self):
        super(NIMAModel, self).__init__()
        self.base_model = models.mobilenet_v2(pretrained=True)
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(1280, 10),
            nn.Softmax(dim=1)
        )
    def forward(self, x):
        return self.base_model(x)

def load_nima_model(model_path=None, device='cuda'):
    model = NIMAModel().to(device)
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return model, transform

def calculate_blur_score(image):
    if isinstance(image, Image.Image):
        image = np.array(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    score = min(laplacian_var / 500, 1.0)
    return score

def calculate_exposure_score(image):
    if isinstance(image, Image.Image):
        image = np.array(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mean_brightness = np.mean(gray)
    if mean_brightness < 128:
        score = mean_brightness / 128
    else:
        score = (255 - mean_brightness) / 127
    return max(0, min(score, 1.0))

def calculate_aesthetic_score(image, model, transform, device='cuda'):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        scores = model(img_tensor)
    weights = torch.arange(1, 11, dtype=torch.float32).to(device)
    weighted_score = (scores * weights).sum(dim=1)
    normalized = (weighted_score.item() - 1) / 9
    return normalized

def calculate_cv_score(image, nima_model, nima_transform, device='cuda', weights={'aesthetic': 0.5, 'blur': 0.3, 'exposure': 0.2}):
    scores = {}
    scores['aesthetic'] = calculate_aesthetic_score(image, nima_model, nima_transform, device)
    scores['blur'] = calculate_blur_score(image)
    scores['exposure'] = calculate_exposure_score(image)
    scores['final'] = (
        weights['aesthetic'] * scores['aesthetic'] +
        weights['blur'] * scores['blur'] +
        weights['exposure'] * scores['exposure']
    )
    return scores

def passes_quality_gate(scores, thresholds={'aesthetic': 0.4, 'blur': 0.3, 'exposure': 0.3}):
    return (scores['aesthetic'] >= thresholds['aesthetic'] and
            scores['blur'] >= thresholds['blur'] and
            scores['exposure'] >= thresholds['exposure'])

"""StyleGAN2 Background Generation Module"""
import pickle
import torch
import numpy as np
from PIL import Image

STYLE_CONFIGS = {
    'minimal': {'truncation_psi': 0.3, 'description': 'Clean, simple backgrounds'},
    'luxury': {'truncation_psi': 0.5, 'description': 'Elegant, sophisticated backgrounds'},
    'vibrant': {'truncation_psi': 0.7, 'description': 'Bold, colorful backgrounds'},
    'experimental': {'truncation_psi': 1.0, 'description': 'Wild, creative backgrounds'}
}

def load_stylegan(model_path, device='cuda'):
    with open(model_path, 'rb') as f:
        G = pickle.load(f)['G_ema'].to(device)
    G.eval()
    return G

def generate_image(G, seed, truncation_psi=0.7, device='cuda'):
    z = torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim)).to(device)
    with torch.no_grad():
        img = G(z, None, truncation_psi=truncation_psi)
    img = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)
    img = img[0].cpu().numpy()
    return Image.fromarray(img)

def generate_backgrounds(G, num_images, truncation_psi=0.7, seed_start=0, device='cuda'):
    images = []
    for i in range(num_images):
        img = generate_image(G, seed_start + i, truncation_psi, device)
        images.append(img)
    return images

def generate_styled_background(G, style='minimal', seed=None, device='cuda'):
    if seed is None:
        seed = np.random.randint(0, 100000)
    config = STYLE_CONFIGS.get(style, STYLE_CONFIGS['minimal'])
    truncation_psi = config['truncation_psi']
    img = generate_image(G, seed, truncation_psi, device)
    return img, seed

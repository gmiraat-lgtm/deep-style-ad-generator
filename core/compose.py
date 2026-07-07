"""Image Compositing Module for Ad Generation"""
from PIL import Image, ImageEnhance
from rembg import remove
import io

THEME_PRESETS = {
    'neutral': {'brightness': 1.0, 'contrast': 1.0, 'saturation': 1.0, 'description': 'No adjustments'},
    'bright': {'brightness': 1.2, 'contrast': 1.1, 'saturation': 1.1, 'description': 'Bright and vivid'},
    'dark': {'brightness': 0.8, 'contrast': 1.2, 'saturation': 0.9, 'description': 'Dark and moody'},
    'warm': {'brightness': 1.05, 'contrast': 1.0, 'saturation': 1.2, 'description': 'Warm and inviting'},
    'minimal': {'brightness': 1.1, 'contrast': 0.9, 'saturation': 0.8, 'description': 'Clean and minimal'}
}
POSITION_OPTIONS = ['center', 'bottom', 'left', 'right']

def remove_background(image):
    img_bytes = io.BytesIO()
    image.save(img_bytes, format='PNG')
    img_bytes = img_bytes.getvalue()
    output_bytes = remove(img_bytes)
    output_image = Image.open(io.BytesIO(output_bytes)).convert('RGBA')
    return output_image

def composite_product(product_img, background_img, position='center', scale=0.5):
    bg = background_img.convert('RGB').copy()
    bg_width, bg_height = bg.size
    if product_img.mode != 'RGBA':
        product_img = product_img.convert('RGBA')
    prod_width, prod_height = product_img.size
    new_width = int(bg_width * scale)
    new_height = int(prod_height * (new_width / prod_width))
    if new_height > bg_height * 0.8:
        new_height = int(bg_height * 0.8)
        new_width = int(prod_width * (new_height / prod_height))
    product_resized = product_img.resize((new_width, new_height), Image.LANCZOS)
    if position == 'center':
        x = (bg_width - new_width) // 2
        y = (bg_height - new_height) // 2
    elif position == 'bottom':
        x = (bg_width - new_width) // 2
        y = bg_height - new_height - int(bg_height * 0.05)
    elif position == 'left':
        x = int(bg_width * 0.1)
        y = (bg_height - new_height) // 2
    elif position == 'right':
        x = bg_width - new_width - int(bg_width * 0.1)
        y = (bg_height - new_height) // 2
    else:
        x = (bg_width - new_width) // 2
        y = (bg_height - new_height) // 2
    bg.paste(product_resized, (x, y), product_resized)
    return bg

def apply_theme(image, brightness=1.0, contrast=1.0, saturation=1.0):
    img = image.copy()
    if brightness != 1.0:
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(brightness)
    if contrast != 1.0:
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(contrast)
    if saturation != 1.0:
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(saturation)
    return img

def apply_theme_preset(image, theme='neutral'):
    preset = THEME_PRESETS[theme]
    return apply_theme(image, brightness=preset['brightness'], contrast=preset['contrast'], saturation=preset['saturation'])

def generate_ad_variant(product_path, background_path, position='center', scale=0.5, theme='neutral', remove_bg=True):
    product = Image.open(product_path).convert('RGB')
    background = Image.open(background_path).convert('RGB')
    if remove_bg:
        product = remove_background(product)
    else:
        product = product.convert('RGBA')
    ad = composite_product(product, background, position=position, scale=scale)
    ad = apply_theme_preset(ad, theme=theme)
    return ad

def generate_ad_variants(product_path, background_paths, positions=['center'], scales=[0.5], themes=['neutral'], remove_bg=True):
    variants = []
    product = Image.open(product_path).convert('RGB')
    if remove_bg:
        product = remove_background(product)
    else:
        product = product.convert('RGBA')
    for bg_path in background_paths:
        background = Image.open(bg_path).convert('RGB')
        for position in positions:
            for scale in scales:
                for theme in themes:
                    ad = composite_product(product, background, position=position, scale=scale)
                    ad = apply_theme_preset(ad, theme=theme)
                    config = {'background': bg_path, 'position': position, 'scale': scale, 'theme': theme}
                    variants.append((ad, config))
    return variants

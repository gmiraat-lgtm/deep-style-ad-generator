"""NLP Module for Ad Copy Generation and Scoring"""
import random
import numpy as np
from sentence_transformers import SentenceTransformer

USER_PROFILES = {
    'minimal': {
        'keywords': ['clean', 'simple', 'minimal', 'elegant', 'modern', 'sleek', 'refined', 'understated'],
        'tone': 'understated and refined',
        'description': 'Prefers clean, simple designs'
    },
    'luxury': {
        'keywords': ['premium', 'luxury', 'exclusive', 'sophisticated', 'elite', 'exquisite', 'opulent', 'prestigious'],
        'tone': 'sophisticated and exclusive',
        'description': 'Prefers high-end, premium products'
    },
    'vibrant': {
        'keywords': ['bold', 'vibrant', 'colorful', 'energetic', 'dynamic', 'exciting', 'fun', 'lively'],
        'tone': 'energetic and exciting',
        'description': 'Prefers bold, colorful styles'
    }
}

AD_TEMPLATES = {
    'minimal': [
        "Simplicity meets style. {title}.",
        "{title}. Less is more.",
        "Clean design. Pure elegance. {title}.",
        "Essential style. {title}.",
        "{title}. Refined simplicity."
    ],
    'luxury': [
        "Indulge in excellence. {title}.",
        "{title}. For the discerning few.",
        "Elevate your style. {title}.",
        "Luxury redefined. {title}.",
        "{title}. Exclusively yours."
    ],
    'vibrant': [
        "Stand out with {title}!",
        "{title}. Bold. Bright. Beautiful.",
        "Make a statement. {title}.",
        "Unleash your style! {title}.",
        "{title}. Life's too short for boring."
    ],
    'general': [
        "Discover {title}. Shop now.",
        "{title}. Quality you can trust.",
        "New arrival: {title}.",
        "{title}. Style for every occasion.",
        "Get yours today. {title}."
    ]
}

def load_sbert_model(model_name='all-MiniLM-L6-v2'):
    return SentenceTransformer(model_name)

def generate_ad_copy(product_title, profile='general', num_copies=5):
    templates = AD_TEMPLATES.get(profile, AD_TEMPLATES['general'])
    selected = random.sample(templates, min(num_copies, len(templates)))
    copies = [template.format(title=product_title) for template in selected]
    return copies

def calculate_text_similarity(text1, text2, model):
    embeddings = model.encode([text1, text2])
    similarity = np.dot(embeddings[0], embeddings[1]) / (np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1]))
    normalized = (similarity + 1) / 2
    return normalized

def calculate_profile_match(ad_copy, profile, model):
    if profile not in USER_PROFILES:
        return 0.5
    profile_config = USER_PROFILES[profile]
    keywords = profile_config['keywords']
    profile_text = f"{profile_config['tone']} style with {', '.join(keywords[:4])} aesthetic"
    similarity = calculate_text_similarity(ad_copy, profile_text, model)
    return similarity

def calculate_nlp_score(ad_copy, product_text, profile, model, weights={'relevance': 0.6, 'profile_match': 0.4}):
    scores = {}
    scores['relevance'] = calculate_text_similarity(ad_copy, product_text, model)
    scores['profile_match'] = calculate_profile_match(ad_copy, profile, model)
    scores['final'] = weights['relevance'] * scores['relevance'] + weights['profile_match'] * scores['profile_match']
    return scores

def generate_and_score_copies(product_title, product_description, profile, model, num_copies=5):
    copies = generate_ad_copy(product_title, profile=profile, num_copies=num_copies)
    general_copies = generate_ad_copy(product_title, profile='general', num_copies=2)
    all_copies = copies + general_copies
    results = []
    product_text = f"{product_title}. {product_description}" if product_description else product_title
    for copy in all_copies:
        scores = calculate_nlp_score(copy, product_text, profile, model)
        results.append((copy, scores))
    results.sort(key=lambda x: x[1]['final'], reverse=True)
    return results

def get_best_copy(product_title, product_description, profile, model, num_candidates=5):
    results = generate_and_score_copies(product_title, product_description, profile, model, num_candidates)
    return results[0]

"""
Deep-Style Interactive Ad Generator
Streamlit Web Application

Run with: streamlit run app.py
"""

import streamlit as st
import sys
import os

# Add project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

# For Colab, use this path instead:
# PROJECT_ROOT = '/content/drive/MyDrive/deep_style_project'
# sys.path.append(PROJECT_ROOT)
# sys.path.append(f'{PROJECT_ROOT}/stylegan2-ada-pytorch')

import torch
import numpy as np
import pandas as pd
from PIL import Image
import random
import io

# Import our modules
from core.config import *
from core.compose import (
    remove_background,
    composite_product,
    apply_theme_preset,
    THEME_PRESETS,
    POSITION_OPTIONS
)
from core.scoring import (
    load_nima_model,
    calculate_cv_score
)
from core.nlp import (
    load_sbert_model,
    get_best_copy,
    USER_PROFILES
)
from core.bandit import (
    generate_action_space,
    calculate_reward,
    calculate_profile_action_match,
    AdBandit
)

# Page config
st.set_page_config(
    page_title="Deep-Style Ad Generator",
    page_icon="🎨",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .score-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .best-badge {
        background-color: #4CAF50;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 0.3rem;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load all models (cached)."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load NIMA
    nima_model, nima_transform = load_nima_model(NIMA_MODEL_PATH, device=device)
    
    # Load SBERT
    sbert_model = load_sbert_model()
    
    # Initialize bandit
    action_space = generate_action_space()
    bandit = AdBandit(action_space, algorithm='epsilon_greedy', epsilon=0.2)
    
    return {
        'device': device,
        'nima_model': nima_model,
        'nima_transform': nima_transform,
        'sbert_model': sbert_model,
        'bandit': bandit,
        'action_space': action_space
    }


@st.cache_data
def load_product_data():
    """Load product data (cached)."""
    df = pd.read_csv(CSV_PATH)
    return df


@st.cache_data
def get_background_images():
    """Get list of background image paths."""
    bg_images = []
    for root, dirs, files in os.walk(BACKGROUNDS_EXTRACTED):
        for f in files:
            if f.endswith(('.jpg', '.jpeg', '.png')):
                bg_images.append(os.path.join(root, f))
    return bg_images


def generate_single_ad(product_path, product_title, product_desc, profile, action, models, bg_images):
    """Generate a single ad variant."""
    device = models['device']
    
    # Load and process product image
    product_img = Image.open(product_path).convert('RGB')
    product_nobg = remove_background(product_img)
    
    # Get random background
    bg_path = random.choice(bg_images)
    background = Image.open(bg_path).convert('RGB')
    
    # Composite
    composite = composite_product(
        product_nobg,
        background,
        position=action['position'],
        scale=0.5
    )
    
    # Apply theme
    themed_ad = apply_theme_preset(composite, theme=action['theme'])
    
    # Score image (CV)
    cv_scores = calculate_cv_score(
        themed_ad,
        models['nima_model'],
        models['nima_transform'],
        device=device
    )
    
    # Generate and score ad copy (NLP)
    best_copy, nlp_scores = get_best_copy(
        product_title,
        product_desc,
        profile,
        models['sbert_model']
    )
    
    # Calculate profile match
    profile_match = calculate_profile_action_match(action, profile)
    
    # Calculate final reward
    final_reward = calculate_reward(
        cv_score=cv_scores['final'],
        nlp_score=nlp_scores['final'],
        profile_match=profile_match
    )
    
    return {
        'image': themed_ad,
        'copy': best_copy,
        'cv_scores': cv_scores,
        'nlp_scores': nlp_scores,
        'profile_match': profile_match,
        'final_reward': final_reward,
        'action': action
    }


def main():
    # Header
    st.markdown('<div class="main-header">🎨 Deep-Style Ad Generator</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Advertisement Creation with GAN + CV + NLP + RL</div>', unsafe_allow_html=True)
    
    # Load models
    with st.spinner("Loading AI models..."):
        models = load_models()
        df = load_product_data()
        bg_images = get_background_images()
    
    st.success(f"✅ Models loaded! | Device: {models['device']} | Products: {len(df)} | Backgrounds: {len(bg_images)}")
    
    # Sidebar
    st.sidebar.header("⚙️ Settings")
    
    # Profile selection
    profile = st.sidebar.selectbox(
        "👤 User Profile",
        options=['minimal', 'luxury', 'vibrant'],
        help="Select the target user profile for personalized ads"
    )
    
    # Show profile description
    profile_desc = USER_PROFILES[profile]['description']
    st.sidebar.info(f"**{profile.title()}**: {profile_desc}")
    
    # Number of variants
    num_variants = st.sidebar.slider(
        "🔢 Number of Variants",
        min_value=1,
        max_value=8,
        value=4
    )
    
    # Algorithm selection
    algorithm = st.sidebar.selectbox(
        "🤖 RL Algorithm",
        options=['epsilon_greedy', 'ucb'],
        help="Select the bandit algorithm"
    )
    
    # Update bandit algorithm if changed
    if algorithm != models['bandit'].algorithm:
        models['bandit'] = AdBandit(
            models['action_space'],
            algorithm=algorithm,
            epsilon=0.2 if algorithm == 'epsilon_greedy' else None,
            c=2.0 if algorithm == 'ucb' else None
        )
    
    st.sidebar.markdown("---")
    
    # Product selection
    st.header("📦 Select Product")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        # Product selection method
        selection_method = st.radio(
            "Selection Method",
            ["Random Product", "Choose from List", "Upload Image"]
        )
    
    with col2:
        product_title = None
        product_desc = None
        product_path = None
        
        if selection_method == "Random Product":
            if st.button("🎲 Get Random Product"):
                idx = random.randint(0, len(df) - 1)
                st.session_state['selected_idx'] = idx
            
            if 'selected_idx' in st.session_state:
                idx = st.session_state['selected_idx']
                row = df.iloc[idx]
                product_title = row.get('display name', row.get('title', 'Product'))
                product_desc = row.get('description', product_title)
                image_name = row.get('image', '')
                product_path = os.path.join(IMAGES_FOLDER, image_name)
                
                st.write(f"**Title:** {product_title}")
                st.write(f"**Category:** {row.get('category', 'N/A')}")
        
        elif selection_method == "Choose from List":
            # Get unique categories
            categories = df['category'].dropna().unique().tolist()[:20]
            selected_cat = st.selectbox("Filter by Category", ["All"] + categories)
            
            if selected_cat != "All":
                filtered_df = df[df['category'] == selected_cat]
            else:
                filtered_df = df
            
            # Product dropdown
            product_options = filtered_df['display name'].dropna().head(50).tolist()
            if product_options:
                selected_product = st.selectbox("Select Product", product_options)
                row = filtered_df[filtered_df['display name'] == selected_product].iloc[0]
                product_title = row['display name']
                product_desc = row.get('description', product_title)
                image_name = row.get('image', '')
                product_path = os.path.join(IMAGES_FOLDER, image_name)
        
        elif selection_method == "Upload Image":
            uploaded_file = st.file_uploader("Upload Product Image", type=['jpg', 'jpeg', 'png'])
            if uploaded_file:
                # Save temporarily
                temp_path = "/tmp/uploaded_product.jpg"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                product_path = temp_path
                
                product_title = st.text_input("Product Title", "My Product")
                product_desc = st.text_area("Product Description", product_title)
    
    # Show selected product image
    if product_path and os.path.exists(product_path):
        st.image(product_path, caption="Selected Product", width=200)
    
    st.markdown("---")
    
    # Generate button
    if st.button("🚀 Generate Ad Variants", type="primary", disabled=product_path is None):
        if product_path and os.path.exists(product_path):
            st.header("🎨 Generated Ads")
            
            variants = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i in range(num_variants):
                status_text.text(f"Generating variant {i+1}/{num_variants}...")
                
                # Get action from bandit
                action, explored = models['bandit'].select_action(profile)
                
                # Generate ad
                result = generate_single_ad(
                    product_path,
                    product_title,
                    product_desc,
                    profile,
                    action,
                    models,
                    bg_images
                )
                
                variants.append(result)
                progress_bar.progress((i + 1) / num_variants)
            
            status_text.text("Ranking variants...")
            
            # Sort by reward
            variants.sort(key=lambda x: x['final_reward'], reverse=True)
            
            progress_bar.empty()
            status_text.empty()
            
            # Display variants in grid
            cols_per_row = min(num_variants, 4)
            rows = (num_variants + cols_per_row - 1) // cols_per_row
            
            for row_idx in range(rows):
                cols = st.columns(cols_per_row)
                for col_idx, col in enumerate(cols):
                    variant_idx = row_idx * cols_per_row + col_idx
                    if variant_idx < len(variants):
                        variant = variants[variant_idx]
                        
                        with col:
                            # Badge for best
                            if variant_idx == 0:
                                st.markdown('<span class="best-badge">🏆 BEST</span>', unsafe_allow_html=True)
                            
                            # Image
                            st.image(variant['image'], use_column_width=True)
                            
                            # Scores
                            st.markdown(f"**Rank #{variant_idx + 1}** | Score: `{variant['final_reward']:.3f}`")
                            st.caption(f"Style: {variant['action']['style']} | Theme: {variant['action']['theme']}")
                            
                            # Feedback button
                            if st.button(f"👍 Select #{variant_idx + 1}", key=f"select_{variant_idx}"):
                                # Update bandit with positive reward
                                models['bandit'].update(profile, variant['action'], variant['final_reward'] + 0.1)
                                st.success(f"Feedback recorded! Bandit updated.")
            
            # Best ad details
            st.markdown("---")
            st.header("🏆 Best Ad Details")
            
            best = variants[0]
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.image(best['image'], caption="Best Generated Ad", use_column_width=True)
            
            with col2:
                st.subheader("📝 Ad Copy")
                st.info(best['copy'])
                
                st.subheader("📊 Scores")
                
                st.markdown('<div class="score-card">', unsafe_allow_html=True)
                st.write(f"**CV (Image Quality):** {best['cv_scores']['final']:.3f}")
                st.caption(f"Aesthetic: {best['cv_scores']['aesthetic']:.3f} | Sharpness: {best['cv_scores']['blur']:.3f} | Exposure: {best['cv_scores']['exposure']:.3f}")
                st.markdown('</div>', unsafe_allow_html=True)
                
                st.markdown('<div class="score-card">', unsafe_allow_html=True)
                st.write(f"**NLP (Text Relevance):** {best['nlp_scores']['final']:.3f}")
                st.caption(f"Relevance: {best['nlp_scores']['relevance']:.3f} | Profile Match: {best['nlp_scores']['profile_match']:.3f}")
                st.markdown('</div>', unsafe_allow_html=True)
                
                st.markdown('<div class="score-card">', unsafe_allow_html=True)
                st.write(f"**Profile-Action Match:** {best['profile_match']:.3f}")
                st.markdown('</div>', unsafe_allow_html=True)
                
                st.markdown('<div class="score-card">', unsafe_allow_html=True)
                st.write(f"**🎯 Final CTR Proxy:** {best['final_reward']:.3f}")
                st.markdown('</div>', unsafe_allow_html=True)
                
                st.subheader("🎬 Action Used")
                st.write(f"**Style:** {best['action']['style']}")
                st.write(f"**Theme:** {best['action']['theme']}")
                st.write(f"**Position:** {best['action']['position']}")
        else:
            st.error("Please select a product first!")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #888;">
        <p>Deep-Style Interactive Ad Generator | GAN + CV + NLP + RL</p>
        <p>Built with Streamlit | Powered by StyleGAN2, NIMA, SBERT</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

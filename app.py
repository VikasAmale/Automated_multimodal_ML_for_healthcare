# app.py
import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import pandas as pd
import tensorflow as tf
import json
import plotly.express as px
import plotly.graph_objects as go
import time
import os

# --- 🎯 PAGE CONFIG ---
st.set_page_config(
    page_title="DermAI Ensemble",
    page_icon="🧬",
    layout="wide"
)

# --- 💅 ADVANCED CSS STYLING ---
st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
<style>
    /* Base & Font */
    :root {
        --primary-color: #007BFF;      /* Classic Blue */
        --secondary-color: #0056b3;    /* Darker Blue */
        --dark-bg: #1A1A2E;
        --card-bg: #2B2B45;
        --text-color-light: #E0E0E0;
        --border-color: #40405A;
        --font-family: 'Segoe UI', 'Roboto', sans-serif;
    }
    
    /* Hide the Sidebar */
    [data-testid="stSidebar"] {
        display: none;
    }

    body {
        font-family: var(--font-family);
        color: var(--text-color-light);
        background-color: var(--dark-bg);
    }
    .block-container { padding: 2rem 3rem; }
    header { visibility: hidden; }
    footer { visibility: hidden; }

    /* Hero Section */
    .hero {
        padding: 3rem 2rem; border-radius: 1rem;
        background: linear-gradient(135deg, var(--primary-color) 0%, var(--secondary-color) 100%);
        color: white; text-align: center; position: relative; overflow: hidden;
    }
    .hero::before {
        content: ""; position: absolute; top: 0; left: 0; right: 0; bottom: 0;
        background-image: url("https://images.unsplash.com/photo-1532187643623-dbf2f5a73b19?q=80&w=3732&auto=format&fit=crop");
        background-size: cover; background-position: center; opacity: 0.15; z-index: 0;
    }
    .hero > * { position: relative; z-index: 1; }
    .hero h1 { font-size: 3rem; font-weight: 700; margin-bottom: 0.5rem; }
    .hero p { font-size: 1.1rem; margin-bottom: 2rem; }

    /* General Cards/Containers */
    div[data-testid="stVerticalBlock"] div[data-testid="stHorizontalBlock"] div[data-testid="stContainer"] {
        background-color: var(--card-bg); border: 1px solid var(--border-color);
        border-radius: 0.75rem; box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        padding: 1.5rem; margin-bottom: 1.5rem;
    }

    /* Classic Blue Button Style */
    .stButton>button {
        background-color: var(--primary-color); color: white; border: none;
        padding: 0.75rem 1.5rem; border-radius: 0.5rem; transition: all 0.2s ease-in-out;
        box-shadow: 0 4px 15px rgba(0, 123, 255, 0.2);
    }
    .stButton>button:hover {
        background-color: var(--secondary-color); transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 123, 255, 0.3);
    }
    .stButton>button:active { transform: translateY(0); }
    
    /* Metric Grid on Dashboard */
    .metric-grid {
        display: grid; grid-template-columns: repeat(4, 1fr);
        gap: 1.5rem; margin-top: 2rem;
    }
    .metric-card {
        background: var(--card-bg); padding: 2rem; border-radius: 1rem;
        border: 1px solid var(--border-color); text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.15);
    }
    .metric-card i { font-size: 3rem; color: var(--primary-color); margin-bottom: 1rem; }
    .metric-card h3 { font-size: 1.5rem; margin: 0; color: var(--text-color-light); }
    .metric-card p { font-size: 1rem; margin: 0; opacity: 0.7; color: var(--text-color-light); }

</style>
""", unsafe_allow_html=True)

# --- 💾 HISTORY MANAGEMENT ---
HISTORY_FILE = "history.json"

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            try: return json.load(f)
            except json.JSONDecodeError: return []
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=4)

# --- 🧠 MODEL & DATA LOADING ---
@st.cache_resource
def load_models():
    try:
        validator_model = tf.keras.models.load_model("validator_model.h5")
        classifier_model = tf.keras.models.load_model("classifier_model_best.h5")
        return validator_model, classifier_model
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

@st.cache_data
def load_class_names():
    try:
        with open("class_names.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        st.error("Fatal Error: 'class_names.json' not found.")
        return None

validator_model, classifier_model = load_models()
CLASS_NAMES = load_class_names()

# --- 🛠️ HELPER FUNCTIONS ---
def preprocess_image(image, target_size):
    img = ImageOps.fit(image, target_size, Image.Resampling.LANCZOS)
    img_array = np.array(img)
    if img_array.shape[-1] == 4: img_array = img_array[..., :3]
    return np.expand_dims(img_array, 0) / 255.0

def change_page(page_name):
    st.session_state.page = page_name

# --- 🔄 SESSION STATE INITIALIZATION ---
if 'page' not in st.session_state:
    st.session_state.page = "Dashboard"
if 'history' not in st.session_state:
    st.session_state.history = load_history()

# --- ✅ NEW: PERSISTENT NAVIGATION BAR ---
def render_navbar():
    col1, col2, col3, col4 = st.columns([2, 2, 2, 3])
    with col1:
        st.markdown("### 🧬 DermAI Ensemble")
    with col2:
        st.button("Dashboard", on_click=change_page, args=("Dashboard",), use_container_width=True)
    with col3:
        st.button("About", on_click=change_page, args=("About",), use_container_width=True)
    with col4:
        st.button("Start AI Diagnosis", on_click=change_page, args=("Upload & Diagnose",), type="primary", use_container_width=True)
    st.markdown("<hr>", unsafe_allow_html=True)

render_navbar()

# --- 🏠 PAGE 1: Dashboard ---
def dashboard_page():
    with st.container():
        st.markdown("""
        <div class="hero">
            <h1>Welcome to DermAI Ensemble</h1>
            <p>Revolutionary AI-powered analysis for skin lesion classification, combining deep learning with explainable insights.</p>
        </div>
        """, unsafe_allow_html=True)
    # Redundant button removed from here, navbar is the primary way to start.
    
    with st.container():
        st.markdown("""
        <div class="metric-grid">
            <div class="metric-card"><i class="fa-solid fa-microscope"></i><h3>AI-Powered</h3><p>Advanced Deep Learning</p></div>
            <div class="metric-card"><i class="fa-solid fa-chart-pie"></i><h3>Explainable</h3><p>Transparent Predictions</p></div>
            <div class="metric-card"><i class="fa-solid fa-rocket"></i><h3>Fast</h3><p>Rapid Analysis</p></div>
            <div class="metric-card"><i class="fa-solid fa-shield-halved"></i><h3>Reliable</h3><p>Validated Models</p></div>
        </div>
        """, unsafe_allow_html=True)

# --- 📤 PAGE 2: Upload & Diagnose ---
def upload_page():
    st.header("Upload Medical Image for Analysis")
    st.markdown("Upload a clear, well-lit image of a single skin lesion for analysis.")
    
    with st.container(border=True):
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        
        if uploaded_file:
            if 'analysis_complete' in st.session_state:
                del st.session_state.analysis_complete
            if 'results' in st.session_state:
                del st.session_state.results

            image = Image.open(uploaded_file)
            st.session_state.original_image = image
            resized_image = ImageOps.fit(image, (400, 400), Image.Resampling.LANCZOS)
            st.image(resized_image, caption="Image ready for analysis.", use_container_width=False)
            
            with st.status("🔬 Performing AI Analysis...", expanded=True) as status:
                if not all([validator_model, classifier_model, CLASS_NAMES]):
                    status.update(label="Error: Models not loaded!", state="error"); return
                
                status.update(label="Step 1: Validating image content...")
                time.sleep(1) # Simulate work
                val_pred = validator_model.predict(preprocess_image(image, (128, 128)))[0][0]
                
                if val_pred < 0.5:
                    status.update(label="Validation Failed!", state="error")
                    st.error("Validation Failed: This does not appear to be a clear skin lesion image.", icon="🚫")
                    if 'original_image' in st.session_state:
                        del st.session_state.original_image
                    return
                
                status.update(label="Step 2: Classifying lesion...")
                time.sleep(1) # Simulate work
                preds = classifier_model.predict(preprocess_image(image, (224, 224)))[0]
                
                status.update(label="Step 3: Finalizing results...")
                time.sleep(1) # Simulate work
                confidence = float(np.max(preds))
                predicted_index = int(np.argmax(preds))
                predicted_class = CLASS_NAMES[predicted_index]

                st.session_state.results = {"probabilities": preds.tolist(), "confidence": confidence, "predicted_class": predicted_class}
                st.session_state.analysis_complete = True
                
                new_record = {"name": uploaded_file.name, "prediction": predicted_class, "confidence": confidence, "timestamp": time.time()}
                st.session_state.history.append(new_record)
                save_history(st.session_state.history)

                status.update(label="Analysis Complete! Redirecting...", state="complete")
            
            # --- ✅ NEW: AUTOMATIC REDIRECT TO RESULTS PAGE ---
            time.sleep(1)
            st.session_state.page = "Results & Analytics"
            st.rerun()

# --- 📊 PAGE 3: Results & Analytics ---
def results_page():
    st.header("AI Diagnosis Results")
    
    if 'analysis_complete' not in st.session_state:
        st.info("Start an analysis by clicking the 'Start AI Diagnosis' button in the navigation bar.", icon="⬆️")
        return

    results = st.session_state.results
    preds = results['probabilities']
    df = pd.DataFrame({"Lesion Type": CLASS_NAMES, "Probability": preds})
    df = df.sort_values("Probability", ascending=False).reset_index(drop=True)

    tab1, tab2 = st.tabs(["Diagnosis Overview", "📊 Detailed Performance Analytics"])
    
    with tab1:
        st.subheader("Primary Diagnosis")
        col1, col2 = st.columns([1, 1.5])
        with col1:
            st.image(st.session_state.original_image, use_container_width=True, caption="Analyzed Lesion")
        with col2:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=results['confidence'] * 100,
                title={'text': f"<b>{results['predicted_class']}</b><br><span style='font-size:0.8em;color:gray'>Confidence</span>", 'font': {'size': 24}},
                gauge={'axis': {'range': [None, 100]}, 'bar': {'color': "var(--primary-color)"}}))
            fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "#E0E0E0", 'family': "Arial"})
            st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown("---")
        st.subheader("All Lesion Probabilities")
        st.dataframe(df.style.format({"Probability": "{:.2%}"}), use_container_width=True)

    with tab2:
        st.subheader("Performance Visualizations")
        fig_vbar = px.bar(df, x="Lesion Type", y="Probability", color="Probability", color_continuous_scale="Viridis", title="Prediction Probabilities (Bar Chart)")
        fig_vbar.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#E0E0E0')
        st.plotly_chart(fig_vbar, use_container_width=True)
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        with col1:
            fig_radar = go.Figure(data=go.Scatterpolar(r=df['Probability'], theta=df['Lesion Type'], fill='toself', name='Confidence'))
            fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=False, title="Prediction Radar Chart",
                                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#E0E0E0')
            st.plotly_chart(fig_radar, use_container_width=True)
        with col2:
            fig_pie = px.pie(df, names="Lesion Type", values="Probability", hole=0.4, title="Probability Distribution")
            fig_pie.update_layout(showlegend=True, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#E0E0E0')
            st.plotly_chart(fig_pie, use_container_width=True)

# --- ℹ️ PAGE 4: About ---
def about_page():
    st.header("About DermAI Ensemble")
    st.markdown("---")

    st.subheader("📜 Purpose and Intended Use")
    st.markdown("""
    **DermAI Ensemble** is a proof-of-concept application designed as a **clinical decision support tool**, not a diagnostic tool. It leverages deep learning to provide a preliminary analysis of dermatoscopic images, assisting healthcare professionals by:

    - **Offering a Quantitative Second Opinion:** Providing probability scores for various lesion types to supplement a clinician's expert assessment.
    - **Highlighting Potential Areas of Concern:** Drawing attention to lesions that may warrant further investigation, such as a biopsy.
    - **Serving as an Educational Aid:** Assisting residents and medical students in recognizing visual patterns associated with different skin conditions.

    This tool is intended for use by qualified medical professionals to augment, **not replace**, their clinical judgment, which must always be based on a comprehensive evaluation including patient history, physical examination, and other diagnostic tests.
    """)

    st.subheader("⚖️ Regulatory & Ethical Guidelines (India)")
    st.warning("**Disclaimer:** This tool is for educational and research purposes only. It is **not** a certified medical device and has not been approved by the Central Drugs Standard Control Organisation (CDSCO) or any other regulatory body.")
    
    st.markdown("""
    The landscape of AI in Indian healthcare is guided by principles of safety, ethics, and data privacy. Key frameworks include:
    - **ICMR's Ethical Guidelines for Biomedical Research:** The Indian Council of Medical Research (ICMR) provides guidelines that emphasize patient consent, data security, and the validation of AI algorithms before clinical use.
    - **Digital Information Security in Healthcare Act (DISHA):** Although pending, this act sets the standard for electronic health data privacy and protection in India. This tool operates with the principles of data privacy in mind.
    - **National Health Authority (NHA):** As part of Ayushman Bharat Digital Mission (ABDM), the NHA is creating a framework for digital health, where AI tools will eventually need to be integrated responsibly.
    """)


# --- 🚦 PAGE ROUTER ---
if st.session_state.page == "Dashboard":
    dashboard_page()
elif st.session_state.page == "Upload & Diagnose":
    upload_page()
elif st.session_state.page == "Results & Analytics":
    results_page()
elif st.session_state.page == "About":
    about_page()
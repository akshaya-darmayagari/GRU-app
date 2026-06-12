# app.py
import os
import logging

# Mute system warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import streamlit as st
import numpy as np

# 1. Page Config
st.set_page_config(
    page_title="Seismic GRU Monitor",
    page_icon="🌋",
    layout="wide"
)

# 2. Modern Look & Feel (Slate Charcoal & Crimson Palette)
st.markdown("""
    <style>
        /* Warm grey neutral background */
        .stApp {
            background-color: #f1f5f9;
        }
        
        /* Gradient Heading */
        .gradient-heading {
            font-size: 3rem;
            font-weight: 800;
            background: linear-gradient(135deg, #1e293b 0%, #e11d48 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
            padding-bottom: 5px;
        }
        
        .title-subtitle {
            font-size: 1.1rem;
            color: #64748b;
            margin-bottom: 20px;
        }
        
        .title-divider {
            height: 3px;
            background: linear-gradient(135deg, #1e293b 0%, #e11d48 100%);
            border-radius: 2px;
            margin-bottom: 30px;
        }
        
        /* Section Subheaders */
        .section-header-left {
            color: #1e293b; /* Slate */
            font-weight: 700;
            font-size: 1.4rem;
            margin-bottom: 15px;
            border-left: 6px solid #1e293b;
            padding-left: 12px;
        }
        
        .section-header-right {
            color: #e11d48; /* Crimson */
            font-weight: 700;
            font-size: 1.4rem;
            margin-bottom: 15px;
            border-left: 6px solid #e11d48;
            padding-left: 12px;
        }

        /* Redesigned Metric Card */
        .prediction-card {
            background-color: #ffffff;
            border-radius: 8px;
            padding: 30px 20px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
            border-top: 5px solid #e11d48;
            text-align: center;
            margin-bottom: 25px;
        }
        .prediction-label {
            font-size: 0.85rem;
            color: #94a3b8;
            text-transform: uppercase;
            font-weight: 700;
            letter-spacing: 0.07em;
        }
        .prediction-class {
            font-size: 2.2rem;
            font-weight: 800;
            color: #0f172a; /* Slate 900 */
            margin: 12px 0;
        }
        .prediction-confidence {
            font-size: 1.2rem;
            color: #e11d48; /* Crimson */
            font-weight: 700;
        }

        /* Sidebar Badge Styling */
        .sidebar-badge {
            background-color: #f1f5f9;
            color: #334155;
            padding: 10px 14px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.85rem;
            margin-bottom: 10px;
            display: inline-block;
            width: 100%;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #1e293b;
        }
    </style>
""", unsafe_allow_html=True)

# 3. Class Mapping
CLASS_MAPPING = {
    'ambient': '⚪ Ambient Seismic Noise',
    'tremor': '🟡 Harmonic Volcanic Tremor',
    'shockwave': '🔴 Tectonic Shockwave'
}
CLASS_NAMES = list(CLASS_MAPPING.keys())

# Preset geological conditions
PRESETS = {
    "Manual Seismograph Settings": None,
    "Ambient Background Activity": [0.0, 0.0, 0.15],
    "Subsurface Volcanic Tremor": [0.5, 0.0, 0.08],
    "Tectonic Slip Event (Shockwave)": [0.0, 1.5, 0.08]
}

# 4. Model Loader
@st.cache_resource
def load_gru_model():
    model_path = 'seismic_gru_model.h5'
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    return None

model = load_gru_model()

# 5. Sidebar Navigation
with st.sidebar:
    st.markdown("<h2 style='color: #1e293b; font-weight:800; margin-top:0;'>Event Console</h2>", unsafe_allow_html=True)
    st.divider()
    st.markdown("<p style='color: #475569; font-weight: 600;'>Classified Signatures:</p>", unsafe_allow_html=True)
    for category in CLASS_MAPPING.values():
        st.markdown(f'<div class="sidebar-badge">{category}</div>', unsafe_allow_html=True)
    st.divider()
    st.caption("Architecture: Sequential GRU Engine")

# 6. Main Structural Grid Layout
st.markdown('<h1 class="gradient-heading">Seismic Activity Monitor</h1>', unsafe_allow_html=True)
st.markdown('<div class="title-subtitle">Gated Recurrent Unit (GRU) real-time sequence classification engine</div>', unsafe_allow_html=True)
st.markdown('<div class="title-divider"></div>', unsafe_allow_html=True)

if model is None:
    st.error("🚨 **Model missing.** Could not locate `seismic_gru_model.h5` in the root environment. Please execute `model_training.py` first.")
else:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<div class="section-header-left">📥 Seismological Controls</div>', unsafe_allow_html=True)
        
        preset_choice = st.selectbox(
            "Select predefined waveform profiles:",
            options=list(PRESETS.keys())
        )
        
        # Load custom preset parameter sets
        defaults = PRESETS[preset_choice] if PRESETS[preset_choice] is not None else [0.0, 0.0, 0.15]
        
        st.markdown("##### Waveform Parameters")
        tremor_amp = st.slider("Harmonic Tremor Amplitude", min_value=0.0, max_value=1.0, value=defaults[0], step=0.05)
        shock_amp = st.slider("Tectonic Shock Amplitude", min_value=0.0, max_value=2.0, value=defaults[1], step=0.05)
        noise_amp = st.slider("Sensory Noise Floor", min_value=0.01, max_value=0.4, value=defaults[2], step=0.01)
        
        # Construct synthetic wave (60 timesteps)
        t = np.linspace(0, 5, 60)
        np.random.seed(42)
        noise = np.random.normal(0, noise_amp, 60)
        
        tremor_component = tremor_amp * np.sin(4.0 * t)
        
        shock_envelope = np.where(t >= 1.25, shock_amp * np.exp(-1.5 * (t - 1.25)), 0)
        shock_component = shock_envelope * np.sin(12.0 * t)
        
        signal = tremor_component + shock_component + noise
        
        st.markdown("##### Active Waveform Plot")
        st.line_chart(signal)

    with col_right:
        st.markdown('<div class="section-header-right">📊 GRU Sequence Inference</div>', unsafe_allow_html=True)
        
        # Format the 1D wave shape to match the required GRU input layer
        sequence_input = np.expand_dims(np.expand_dims(signal, axis=-1), axis=0)
        
        # Predict
        preds = model.predict(sequence_input, verbose=0)[0]
        best_match_idx = np.argmax(preds)
        label_name = CLASS_NAMES[best_match_idx]
        display_label = CLASS_MAPPING[label_name]
        confidence_score = preds[best_match_idx] * 100
        
        # Primary prediction display card
        st.markdown(f"""
            <div class="prediction-card">
                <div class="prediction-label">Evaluated Geological Class</div>
                <div class="prediction-class">{display_label.upper()}</div>
                <div class="prediction-confidence">Classification Certainty: {confidence_score:.2f}%</div>
            </div>
        """, unsafe_allow_html=True)
        
        # Visual diagnostic breakdowns
        st.markdown("<h4 style='color: #0f172a; font-weight: 700;'>Probability Distribution</h4>", unsafe_allow_html=True)
        for i, score in enumerate(preds):
            class_tag = CLASS_MAPPING[CLASS_NAMES[i]]
            col_txt, col_pb = st.columns([2, 5])
            with col_txt:
                if i == best_match_idx:
                    st.markdown(f"<span style='color: #e11d48; font-weight: 800;'>{class_tag}</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<span style='color: #475569; font-weight: 500;'>{class_tag}</span>", unsafe_allow_html=True)
            with col_pb:
                if i == best_match_idx:
                    st.progress(float(score), text=f"Match — {score*100:.1f}%")
                else:
                    st.progress(float(score), text=f"{score*100:.1f}%")
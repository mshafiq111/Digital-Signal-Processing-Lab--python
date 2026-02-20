# dsp_lab_streamlit.py

import streamlit as st
import sounddevice as sd
import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt
import os
import time
from io import BytesIO
from scipy.ndimage import gaussian_filter1d
import tempfile

# ----------------------
# Streamlit Page Setup
# ----------------------
st.set_page_config(
    page_title="DSP Audio Lab: Record/Upload + Gaussian Denoising",
    layout="wide"
)

# ----------------------
# SAFE IMAGE LOADING
# ----------------------
col_logo, col_text = st.columns([1, 4])
with col_logo:
    img_path = os.path.join(os.path.dirname(__file__), "ayub.png")
    if os.path.exists(img_path):
        st.image(img_path, width=200)
    else:
        st.warning("shafiq.png not found")

with col_text:
    st.markdown("""
    ### **Muhammad Shafiq — Reg No: 22JZELE0491**
    # DSP Audio Processing Lab
    ### Record or Upload Speech → Add Noise → **Gaussian Filter Denoising**
    """)

# ----------------------
# Helper Functions
# ----------------------
def ensure_folder(folder_name="recordings"):
    base_dir = os.path.join(os.path.expanduser("~"), "DSP_Streamlit")
    save_path = os.path.join(base_dir, folder_name)
    os.makedirs(save_path, exist_ok=True)
    return save_path

def save_wav(filename, audio, fs):
    sf.write(filename, audio, fs)

def audio_bytes_from_array(arr, fs):
    buf = BytesIO()
    sf.write(buf, arr, fs, format="WAV")
    buf.seek(0)
    return buf

def plot_waveform(signal, title, color):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(signal, color=color)
    ax.set_title(title)
    ax.set_xlabel("Samples")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    return fig

def plot_spectrum(signal, fs, title):
    fft_vals = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(len(signal), 1/fs)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(freqs, fft_vals)
    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_xlim(0, fs//2)
    return fig

def plot_spectrogram(signal, fs, title):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.specgram(signal, Fs=fs, NFFT=512, cmap="magma")
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    return fig

# ----------------------
# Storage Directory
# ----------------------
save_dir = ensure_folder("recordings")

# ----------------------
# Sidebar
# ----------------------
st.sidebar.header("Input Method")
input_method = st.sidebar.radio(
    "Choose input:", ["Record Live", "Upload Audio File"]
)

fs = 44100

# ======================
# RECORD LIVE AUDIO
# ======================
if input_method == "Record Live":
    st.subheader("Live Microphone Recording")

    duration = st.slider("Recording Duration (seconds)", 1, 15, 5)
    fs = st.selectbox("Sampling Rate (Hz)", [16000, 22050, 44100, 48000], index=2)

    if st.button("Start Recording"):
        with st.spinner("Recording..."):
            audio = sd.rec(int(duration * fs), fs, channels=1, dtype="float32")
            sd.wait()
            audio = audio.flatten()

            path = os.path.join(save_dir, f"clean_{int(time.time())}.wav")
            save_wav(path, audio, fs)

            st.session_state.clean = audio
            st.session_state.fs = fs
            st.session_state.clean_path = path

            st.audio(audio_bytes_from_array(audio, fs).read())

# ======================
# UPLOAD AUDIO
# ======================
else:
    uploaded = st.file_uploader("Upload WAV/MP3", ["wav", "mp3"])
    if uploaded:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded.read())
        tfile.close()

        audio, fs = sf.read(tfile.name)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        audio = audio.astype(np.float32)
        audio /= np.max(np.abs(audio))

        path = os.path.join(save_dir, f"uploaded_{int(time.time())}.wav")
        save_wav(path, audio, fs)

        st.session_state.clean = audio
        st.session_state.fs = fs
        st.session_state.clean_path = path

        st.audio(audio_bytes_from_array(audio, fs).read())
        os.unlink(tfile.name)

# ======================
# PROCESSING
# ======================
if "clean" in st.session_state:
    clean = st.session_state.clean
    fs = st.session_state.fs

    st.subheader("Clean Signal")
    st.pyplot(plot_waveform(clean, "Clean Signal", "green"))

    noise = np.random.normal(0, 0.05, len(clean))
    noisy = clean + noise
    st.session_state.noisy = noisy

    st.subheader("Noisy Signal")
    st.pyplot(plot_waveform(noisy, "Noisy Signal", "red"))

    denoised = gaussian_filter1d(noisy, sigma=25)
    st.session_state.denoised = denoised

    st.subheader("Gaussian Denoised Signal")
    st.pyplot(plot_waveform(denoised, "Denoised Signal", "blue"))

# ----------------------
# Download Section
# ----------------------
st.markdown("---")
st.subheader("Download Audio Files")

for label, key in [
    ("Clean Audio", "clean"),
    ("Noisy Audio", "noisy"),
    ("Denoised Audio", "denoised"),
]:
    if key in st.session_state:
        st.download_button(
            label=label,
            data=audio_bytes_from_array(st.session_state[key], fs),
            file_name=f"{key}.wav",
            mime="audio/wav",
        )

st.info(f"Files saved in: {save_dir}")

import streamlit as st
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="DSP Lab: Image Processing", layout="wide")
st.title("🖼️ DSP Lab: Interactive Image Processing with Tabs")

# File uploader at the top
uploaded_file = st.file_uploader("Upload an Image (Grayscale or Color)", type=["png", "jpg", "jpeg", "bmp"])

if uploaded_file is not None:
    # Load original image
    original_image = Image.open(uploaded_file)
    img_array = np.array(original_image)

    # Global display width
    display_width = st.slider("Image Display Width (pixels)", 300, 1000, 600, help="Adjust size of all images")

    # Initialize session state
    if 'gray' not in st.session_state:
        st.session_state.gray = None
    if 'adjusted_gray' not in st.session_state:
        st.session_state.adjusted_gray = None
    if 'bw' not in st.session_state:
        st.session_state.bw = None
    if 'rgb' not in st.session_state:
        st.session_state.rgb = None

    # Create Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📤 Original",
        "🌫️ Grayscale",
        "⚙️ Adjustments",
        "⚫ Black & White",
        "🌈 RGB Pseudo-Color"
    ])

    # =====================================
    # Tab 1: Original Image
    # =====================================
    with tab1:
        st.header("Original Uploaded Image")
        st.image(original_image, caption="Original Image", width=display_width)
        st.info("Upload complete! Now go to the next tabs to process step by step.")

    # =====================================
    # Tab 2: Convert to Grayscale
    # =====================================
    with tab2:
        st.header("Step 1: Convert to Grayscale")
        if st.button("🔘 Convert to Grayscale"):
            if len(img_array.shape) == 3 and img_array.shape[2] > 1:
                gray_pil = original_image.convert("L")
                st.session_state.gray = np.array(gray_pil)
                st.success("Successfully converted to grayscale!")
            else:
                st.session_state.gray = img_array if len(img_array.shape) == 2 else img_array[:, :, 0]
                st.info("Image was already grayscale.")

        if st.session_state.gray is not None:
            st.image(st.session_state.gray, caption="Grayscale Image", width=display_width)
            st.session_state.adjusted_gray = st.session_state.gray.copy()  # Initial copy for adjustments
        else:
            st.warning("Click the button above to convert the image to grayscale.")

    # =====================================
    # Tab 3: Grayscale Adjustments
    # =====================================
    with tab3:
        st.header("Step 2: Grayscale Adjustments (Optional)")

        if st.session_state.gray is None:
            st.warning("First convert to grayscale in the previous tab.")
        else:
            transformation = st.selectbox(
                "Choose Transformation",
                ["None", "Invert (Negative)", "Brightness", "Contrast"],
                key="trans_select"
            )

            current = st.session_state.gray.copy().astype(np.uint8)

            if transformation == "Invert (Negative)":
                current = 255 - current
            elif transformation == "Brightness":
                brightness = st.slider("Brightness Offset", -255, 255, 0, key="bright_slide")
                current = np.clip(current.astype(int) + brightness, 0, 255).astype(np.uint8)
            elif transformation == "Contrast":
                factor = st.slider("Contrast Factor", 0.1, 5.0, 1.0, step=0.1, key="contrast_slide")
                current = np.clip((current.astype(float) - 128) * factor + 128, 0, 255).astype(np.uint8)

            st.image(current, caption=f"Adjusted Grayscale: {transformation}", width=display_width)

            # Save adjusted version for next steps
            st.session_state.adjusted_gray = current

            st.success("Adjustments applied! Use this image for Black & White and RGB steps.")

    # =====================================
    # Tab 4: Black & White
    # =====================================
    with tab4:
        st.header("Step 3: Black & White Conversion")

        if st.session_state.adjusted_gray is None:
            st.warning("First complete grayscale and adjustments in previous tabs.")
        else:
            thresh_method = st.radio("Thresholding Method", ["Manual", "Automatic (Otsu's)"], horizontal=True)

            if thresh_method == "Manual":
                thresh_val = st.slider("Threshold Value", 0, 255, 127, key="thresh_manual")

            if st.button("🔘 Apply Black & White Conversion"):
                gray_to_use = st.session_state.adjusted_gray

                if thresh_method == "Manual":
                    bw_img = (gray_to_use > thresh_val) * 255
                    st.info(f"Manual threshold applied: {thresh_val}")
                else:
                    # Otsu's Method
                    hist = np.histogram(gray_to_use, bins=256, range=(0,256))[0]
                    hist_norm = hist.astype(float) / hist.sum()
                    best_thresh = 0
                    best_var = 0
                    for t in range(1, 255):
                        w0 = hist_norm[:t].sum()
                        w1 = 1 - w0
                        if w0 == 0 or w1 == 0:
                            continue
                        mu0 = np.sum(np.arange(t) * hist_norm[:t]) / w0
                        mu1 = np.sum(np.arange(t, 256) * hist_norm[t:]) / w1
                        var = w0 * w1 * (mu0 - mu1) ** 2
                        if var > best_var:
                            best_var = var
                            best_thresh = t
                    bw_img = (gray_to_use > best_thresh) * 255
                    st.info(f"Otsu's Automatic Threshold: {best_thresh}")

                st.session_state.bw = bw_img.astype(np.uint8)
                st.success("Black & White image created!")

            if st.session_state.bw is not None:
                st.image(st.session_state.bw, caption="Black & White (Binary) Image", width=display_width)

    # =====================================
    # Tab 5: RGB Pseudo-Color
    # =====================================
    with tab5:
        st.header("Step 4: RGB Pseudo-Color Mapping")

        if st.session_state.adjusted_gray is None:
            st.warning("First complete previous steps.")
        else:
            colormap = st.selectbox(
                "Choose Colormap",
                ["Viridis", "Plasma", "Inferno", "Magma", "Hot", "Cool", "Rainbow", "Grayscale (R=G=B)"],
                key="rgb_cmap"
            )

            if st.button("🔘 Generate RGB Pseudo-Color Image"):
                norm_gray = st.session_state.adjusted_gray.astype(float) / 255.0

                if colormap == "Grayscale (R=G=B)":
                    rgb_img = np.stack([st.session_state.adjusted_gray] * 3, axis=-1)
                else:
                    cmap_name = "rainbow" if colormap == "Rainbow" else colormap.lower()
                    cmap = plt.get_cmap(cmap_name)
                    rgb_img = (cmap(norm_gray)[..., :3] * 255).astype(np.uint8)

                st.session_state.rgb = rgb_img
                st.success(f"RGB image generated using {colormap} colormap!")

            if st.session_state.rgb is not None:
                st.image(st.session_state.rgb, caption=f"Pseudo-Colored RGB Image ({colormap})", width=display_width)

else:
    st.info("👆 Please upload an image to begin the DSP lab processing.")
    st.markdown("### Steps you'll follow:\n1. Original → 2. Grayscale → 3. Adjustments → 4. Black & White → 5. RGB Color Mapping")

st.markdown("---")
st.caption("Interactive DSP Laboratory App • Step-by-step with Tabs • Ideal for teaching and experiments")
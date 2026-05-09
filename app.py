
# ============================================================================
# Student Name:
# Student ID: 
# Module: Deep Learning Applications
# Project: Lung Nodule Detection in CT Scans with 3D CNN
# Milestone 3: Model Deployment as a Website (Streamlit)
# ============================================================================

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras import models, layers
import SimpleITK as sitk
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import os
import tempfile
import zipfile
import shutil
from pathlib import Path

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Lung Nodule Detection System",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .success-message {
        background: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# MODEL DEFINITION
# ============================================================================

def create_lightweight_3d_cnn(input_shape=(64, 64, 64, 1), num_classes=2):
    """Create a memory-efficient 3D CNN model - identical to training"""

    model = models.Sequential([
        # First block
        layers.Conv3D(16, kernel_size=(3, 3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling3D(pool_size=(2, 2, 2)),
        layers.Dropout(0.1),

        # Second block
        layers.Conv3D(32, kernel_size=(3, 3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling3D(pool_size=(2, 2, 2)),
        layers.Dropout(0.2),

        # Third block
        layers.Conv3D(64, kernel_size=(3, 3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling3D(pool_size=(2, 2, 2)),
        layers.Dropout(0.3),

        # Fourth block
        layers.Conv3D(128, kernel_size=(3, 3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.GlobalAveragePooling3D(),
        layers.Dropout(0.4),

        # Classification head
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model


@st.cache_resource
def load_model(model_path):
    """Load the trained model with caching"""
    try:
        model = create_lightweight_3d_cnn()
        model.load_weights(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


# ============================================================================
# CT SCAN PROCESSING FUNCTIONS
# ============================================================================

def save_uploaded_files(uploaded_files, temp_dir):
    """
    Save uploaded files to temporary directory.
    Handles both .mhd and .raw files.
    """
    saved_files = []

    for uploaded_file in uploaded_files:
        file_path = os.path.join(temp_dir, uploaded_file.name)
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        saved_files.append(file_path)
        st.info(f"Saved: {uploaded_file.name}")

    return saved_files


def load_ct_scan_with_retry(mhd_path, retries=3):
    """
    Load CT scan with retry mechanism and better error handling
    """
    for attempt in range(retries):
        try:
            # Check if file exists
            if not os.path.exists(mhd_path):
                raise FileNotFoundError(f"MHD file not found: {mhd_path}")

            # Check if associated .raw file exists
            raw_path = mhd_path.replace('.mhd', '.raw')
            if not os.path.exists(raw_path):
                # Try .zraw extension
                raw_path = mhd_path.replace('.mhd', '.zraw')
                if not os.path.exists(raw_path):
                    st.warning(f"Associated .raw/.zraw file not found at: {raw_path}")
                    st.warning("Attempting to read MHD file anyway...")

            # Read the image
            reader = sitk.ImageFileReader()
            reader.SetFileName(mhd_path)

            # Read image information first to validate
            reader.ReadImageInformation()
            st.success(f"Successfully loaded: {os.path.basename(mhd_path)}")
            st.info(f"Image dimensions: {reader.GetSize()}")
            st.info(f"Image spacing: {reader.GetSpacing()}")

            # Read the actual image
            image = reader.Execute()
            return image

        except Exception as e:
            st.warning(f"Attempt {attempt + 1}/{retries} failed: {str(e)}")
            if attempt < retries - 1:
                import time
                time.sleep(1)
            else:
                st.error(f"Failed to load after {retries} attempts: {str(e)}")
                return None


def normalize_intensity(image_array):
    """Normalize CT intensities to Hounsfield Units and then to [0,1]"""
    # Clip to lung window: [-1200, 600] HU
    clipped = np.clip(image_array, -1200, 600)
    # Normalize to [0, 1]
    normalized = (clipped - (-1200)) / (600 - (-1200))
    return normalized.astype(np.float32)


def resample_to_isotropic(image, target_spacing=1.0):
    """Resample image to isotropic resolution"""
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    new_size = [
        int(round(original_size[0] * original_spacing[0] / target_spacing)),
        int(round(original_size[1] * original_spacing[1] / target_spacing)),
        int(round(original_size[2] * original_spacing[2] / target_spacing))
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size)
    resampler.SetOutputSpacing([target_spacing, target_spacing, target_spacing])
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetInterpolator(sitk.sitkLinear)

    return resampler.Execute(image)


def extract_patches_from_scan(image_array, patch_size=64, stride=32):
    """Extract overlapping patches from the entire scan for sliding window detection"""
    patches = []
    positions = []

    z_dim, y_dim, x_dim = image_array.shape

    # Check if image is large enough
    if z_dim < patch_size or y_dim < patch_size or x_dim < patch_size:
        st.warning(f"Image too small for patch extraction: {image_array.shape}")
        return np.array(patches), positions

    patch_half = patch_size // 2

    for z in range(0, z_dim - patch_size + 1, stride):
        for y in range(0, y_dim - patch_size + 1, stride):
            for x in range(0, x_dim - patch_size + 1, stride):
                patch = image_array[z:z + patch_size, y:y + patch_size, x:x + patch_size]

                if patch.shape == (patch_size, patch_size, patch_size):
                    patches.append(patch)
                    positions.append((z + patch_half, y + patch_half, x + patch_half))

    return np.array(patches), positions


def non_max_suppression(detections, iou_threshold=0.3, patch_size=64):
    """Apply non-maximum suppression to remove overlapping detections"""
    if len(detections) == 0:
        return detections

    detections.sort(key=lambda x: x['confidence'], reverse=True)
    keep = []

    while len(detections) > 0:
        keep.append(detections[0])
        remaining = []
        for detection in detections[1:]:
            if calculate_iou(detections[0]['position'], detection['position'], patch_size) < iou_threshold:
                remaining.append(detection)
        detections = remaining

    return keep


def calculate_iou(pos1, pos2, patch_size=64):
    """Calculate IoU between two detections"""
    half = patch_size // 2

    z1_min, y1_min, x1_min = pos1[0] - half, pos1[1] - half, pos1[2] - half
    z1_max, y1_max, x1_max = pos1[0] + half, pos1[1] + half, pos1[2] + half

    z2_min, y2_min, x2_min = pos2[0] - half, pos2[1] - half, pos2[2] - half
    z2_max, y2_max, x2_max = pos2[0] + half, pos2[1] + half, pos2[2] + half

    z_int_min = max(z1_min, z2_min)
    z_int_max = min(z1_max, z2_max)
    y_int_min = max(y1_min, y2_min)
    y_int_max = min(y1_max, y2_max)
    x_int_min = max(x1_min, x2_min)
    x_int_max = min(x1_max, x2_max)

    if z_int_max <= z_int_min or y_int_max <= y_int_min or x_int_max <= x_int_min:
        return 0.0

    intersection = (z_int_max - z_int_min) * (y_int_max - y_int_min) * (x_int_max - x_int_min)
    volume1 = (z1_max - z1_min) * (y1_max - y1_min) * (x1_max - x1_min)
    volume2 = (z2_max - z2_min) * (y2_max - y2_min) * (x2_max - x2_min)
    union = volume1 + volume2 - intersection

    return intersection / union if union > 0 else 0.0


def predict_nodules(model, mhd_path, confidence_threshold=0.5, progress_callback=None):
    """Main prediction function for a CT scan"""
    try:
        # Load and process scan
        if progress_callback:
            progress_callback(0.1, "Loading CT scan...")

        image = load_ct_scan_with_retry(mhd_path)
        if image is None:
            return None, "Failed to load CT scan"

        if progress_callback:
            progress_callback(0.3, "Resampling image...")

        image_resampled = resample_to_isotropic(image)
        image_array = sitk.GetArrayFromImage(image_resampled)
        image_array = normalize_intensity(image_array)

        if progress_callback:
            progress_callback(0.5, f"Extracting patches from volume of size {image_array.shape}...")

        patches, positions = extract_patches_from_scan(image_array)

        if len(patches) == 0:
            return None, "No valid patches extracted. Image may be too small."

        if progress_callback:
            progress_callback(0.7, f"Running inference on {len(patches)} patches...")

        patches = np.expand_dims(patches, axis=-1)
        predictions = model.predict(patches, verbose=0)
        nodule_probs = predictions[:, 1]

        if progress_callback:
            progress_callback(0.9, "Processing detections...")

        detected_nodules = []
        for i, prob in enumerate(nodule_probs):
            if prob >= confidence_threshold:
                detected_nodules.append({
                    'position': positions[i],
                    'confidence': float(prob),
                    'z_index': positions[i][0],
                    'y_index': positions[i][1],
                    'x_index': positions[i][2]
                })

        detected_nodules = non_max_suppression(detected_nodules)
        detected_nodules.sort(key=lambda x: x['confidence'], reverse=True)

        if progress_callback:
            progress_callback(1.0, "Complete!")

        return detected_nodules, None

    except Exception as e:
        return None, f"Prediction error: {str(e)}"


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def create_slice_viewer_simple(image_array, detections):
    """Simplified slice viewer using matplotlib (more stable)"""
    if image_array is None:
        return None

    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    z_dim, y_dim, x_dim = image_array.shape

    # Get slices with nodules
    slices_with_nodules = set()
    for nodule in detections:
        z = int(nodule['z_index'])
        slices_with_nodules.add(z)

    # If no nodules, show middle slices
    if len(slices_with_nodules) == 0:
        slices_to_show = [z_dim // 2]
    else:
        slices_to_show = sorted(list(slices_with_nodules))[:6]  # Max 6 slices

    # Create figure
    num_slices = len(slices_to_show)
    cols = min(3, num_slices)
    rows = (num_slices + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)

    # Normalize image for display
    img_min = np.percentile(image_array, 5)
    img_max = np.percentile(image_array, 95)
    normalized_img = np.clip((image_array - img_min) / (img_max - img_min), 0, 1)

    for idx, z in enumerate(slices_to_show):
        row = idx // cols
        col = idx % cols

        # Get the slice
        slice_data = normalized_img[z, :, :]

        # Display
        axes[row, col].imshow(slice_data, cmap='gray')
        axes[row, col].set_title(f'Slice Z={z}')
        axes[row, col].axis('off')

        # Mark nodules on this slice
        for nodule in detections:
            nodule_z = int(nodule['z_index'])
            if abs(nodule_z - z) < 10:  # Show nearby nodules
                y = int(nodule['y_index'])
                x = int(nodule['x_index'])
                confidence = nodule['confidence']

                # Draw circle
                circle = Circle((x, y), 15, color='red', fill=False, linewidth=2)
                axes[row, col].add_patch(circle)

                # Add confidence text
                axes[row, col].text(x + 20, y - 20, f'{confidence:.1%}',
                                    color='red', fontsize=10, fontweight='bold',
                                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    # Hide unused subplots
    for idx in range(num_slices, rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis('off')

    plt.suptitle(f'CT Scan Slices with Detected Nodules (Found {len(detections)} nodules)', fontsize=14)
    plt.tight_layout()

    return fig

def create_confidence_chart(detections):
    """Create a bar chart of detection confidences"""
    if len(detections) == 0:
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    names = [f"Nodule {i + 1}" for i in range(len(detections))]
    confidences = [n['confidence'] * 100 for n in detections]
    colors = ['#ff4b4b' if c < 50 else '#ff9800' if c < 70 else '#4caf50' for c in confidences]

    bars = ax.bar(names, confidences, color=colors)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Confidence (%)')
    ax.set_title('Detection Confidence Scores')
    ax.axhline(y=50, color='orange', linestyle='--', label='Threshold (50%)')
    ax.legend()

    # Add value labels on bars
    for bar, conf in zip(bars, confidences):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 1,
                f'{conf:.1f}%', ha='center', va='bottom')

    plt.tight_layout()
    return fig


# ============================================================================
# SIDEBAR COMPONENTS
# ============================================================================

def render_sidebar():
    """Render sidebar with model info and settings"""
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/lungs.png", width=80)
        st.title("🫁 Lung Nodule Detection")
        st.markdown("---")

        # Model Information
        st.subheader("📊 Model Information")
        st.info("""
        **Architecture:** 3D CNN
        **Input Size:** 64×64×64
        **Classes:** Nodule / Normal
        **Framework:** TensorFlow/Keras
        """)

        # Detection Settings
        st.subheader("⚙️ Detection Settings")
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Higher values reduce false positives but may miss small nodules"
        )

        iou_threshold = st.slider(
            "IoU Threshold (NMS)",
            min_value=0.1,
            max_value=0.7,
            value=0.3,
            step=0.05,
            help="Controls overlap removal for duplicate detections"
        )

        st.markdown("---")

        # Instructions
        st.subheader("📖 Important Instructions")
        st.markdown("""
        **⚠️ For CT Scan Upload:**

        1. **Both files are required:**
           - `.mhd` file (metadata)
           - `.raw` or `.zraw` file (pixel data)

        2. **Upload methods:**
           - Upload both files together
           - Or zip them and upload the zip file

        3. **Supported formats:**
           - MHD + RAW/ZRAW
           - ZIP containing both files
        """)

        st.markdown("---")
        st.caption("Deep Learning Applications Project")

        return {
            'confidence_threshold': confidence_threshold,
            'iou_threshold': iou_threshold
        }


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🫁 Lung Nodule Detection System</h1>
        <p>3D Convolutional Neural Network for Automated Nodule Detection in CT Scans</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    settings = render_sidebar()

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📤 Upload CT Scan")

        # Option 1: Upload as ZIP
        st.markdown("**Option 1: Upload ZIP file containing .mhd and .raw**")
        zip_file = st.file_uploader(
            "Upload ZIP archive",
            type=['zip'],
            key="zip_uploader",
            help="Upload a ZIP file containing both .mhd and .raw/.zraw files"
        )

        # Option 2: Upload multiple files
        st.markdown("**Option 2: Upload both files separately**")
        uploaded_files = st.file_uploader(
            "Upload .mhd and .raw files",
            type=['mhd', 'raw', 'zraw'],
            accept_multiple_files=True,
            key="multi_uploader",
            help="Select both the .mhd and .raw/.zraw files"
        )

    with col2:
        st.subheader("🔧 Model Status")
        model_path = st.text_input(
            "Model Path",
            value="lung_nodule_detector_final.h5",
            help="Path to your trained model file"
        )

    # Load model
    if os.path.exists(model_path):
        model = load_model(model_path)
        if model:
            st.success("✅ Model loaded successfully!")
        else:
            st.error("❌ Failed to load model")
            return
    else:
        st.warning(f"⚠️ Model not found at '{model_path}'. Please update the path.")
        return

    # Process uploaded files
    temp_dir = None
    mhd_file_path = None

    if zip_file is not None:
        # Handle ZIP upload
        with st.spinner("Extracting ZIP file..."):
            temp_dir = tempfile.mkdtemp()

            # Save zip file
            zip_path = os.path.join(temp_dir, "upload.zip")
            with open(zip_path, 'wb') as f:
                f.write(zip_file.getbuffer())

            # Extract zip
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)

            # Find .mhd file
            for file in os.listdir(temp_dir):
                if file.endswith('.mhd'):
                    mhd_file_path = os.path.join(temp_dir, file)
                    break

            if mhd_file_path:
                st.success(f"✅ Found MHD file: {os.path.basename(mhd_file_path)}")
            else:
                st.error("No .mhd file found in ZIP archive")

    elif uploaded_files:
        # Handle multiple file upload
        temp_dir = tempfile.mkdtemp()

        # Check if we have both .mhd and .raw files
        has_mhd = any(f.name.endswith('.mhd') for f in uploaded_files)
        has_raw = any(f.name.endswith('.raw') or f.name.endswith('.zraw') for f in uploaded_files)

        if has_mhd and has_raw:
            for uploaded_file in uploaded_files:
                file_path = os.path.join(temp_dir, uploaded_file.name)
                with open(file_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())

                if uploaded_file.name.endswith('.mhd'):
                    mhd_file_path = file_path
                    st.success(f"✅ Saved: {uploaded_file.name}")
        else:
            st.error("Please upload both .mhd and .raw/.zraw files")

    # Process the CT scan if we have a valid MHD file
    if mhd_file_path and os.path.exists(mhd_file_path):
        # Display file info
        mhd_size = os.path.getsize(mhd_file_path) / 1024
        st.metric("MHD File Size", f"{mhd_size:.2f} KB")

        # Check for raw file
        raw_path = mhd_file_path.replace('.mhd', '.raw')
        if not os.path.exists(raw_path):
            raw_path = mhd_file_path.replace('.mhd', '.zraw')

        if os.path.exists(raw_path):
            raw_size = os.path.getsize(raw_path) / (1024 * 1024)
            st.metric("RAW File Size", f"{raw_size:.2f} MB")

        # Analysis button
        if st.button("🔍 Analyze Scan", type="primary", use_container_width=True):
            with st.spinner("Processing CT scan..."):
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()

                def update_progress(progress, message):
                    progress_bar.progress(progress)
                    status_text.text(message)

                # Run prediction
                nodules, error = predict_nodules(
                    model,
                    mhd_file_path,
                    confidence_threshold=settings['confidence_threshold'],
                    progress_callback=update_progress
                )

                progress_bar.progress(100)
                status_text.empty()

                if error:
                    st.error(f"Error: {error}")
                else:
                    # Display results
                    if nodules:
                        st.success(f"✅ Analysis complete! Found {len(nodules)} nodule(s)")

                        # Results summary
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Nodules", len(nodules))
                        with col2:
                            if nodules:
                                avg_conf = np.mean([n['confidence'] for n in nodules])
                                st.metric("Avg Confidence", f"{avg_conf:.1%}")
                        with col3:
                            st.metric("Threshold", f"{settings['confidence_threshold']:.0%}")
                        with col4:
                            status = "⚠️ High Risk" if len(nodules) > 5 else "📊 Medium Risk" if len(
                                nodules) > 0 else "✅ Low Risk"
                            st.metric("Risk Level", status)

                        # Display nodules list
                        st.subheader("🎯 Detected Nodules")
                        nodule_df = pd.DataFrame([
                            {
                                'Nodule': f"#{i + 1}",
                                'Confidence': f"{n['confidence']:.1%}",
                                'Position (Z, Y, X)': f"({n['z_index']:.0f}, {n['y_index']:.0f}, {n['x_index']:.0f})"
                            }
                            for i, n in enumerate(nodules)
                        ])
                        st.dataframe(nodule_df, use_container_width=True)

                        # Load image for visualization
                        image = load_ct_scan_with_retry(mhd_file_path)
                        if image:
                            image_resampled = resample_to_isotropic(image)
                            image_array = sitk.GetArrayFromImage(image_resampled)
                            image_array = normalize_intensity(image_array)

                            # Create visualizations
                            st.subheader("📊 Visualizations")

                            tab1, tab2 = st.tabs(["Slice Viewer", "Confidence Analysis"])

                            with tab1:
                                try:
                                    # Try the simple matplotlib version first (more stable)
                                    fig = create_slice_viewer_simple(image_array, nodules)
                                    if fig:
                                        st.pyplot(fig)
                                    else:
                                        st.warning("Could not create visualization")
                                except Exception as e:
                                    st.error(f"Visualization error: {str(e)}")
                                    st.info("Try adjusting the confidence threshold or using a different scan")

                            with tab2:
                                fig = create_confidence_chart(nodules)
                                if fig:
                                    st.pyplot(fig)
                                else:
                                    st.info("No confidence data available")

                            # Download results
                            st.subheader("📥 Export Results")
                            results_df = pd.DataFrame([
                                {
                                    'nodule_id': i + 1,
                                    'confidence': n['confidence'],
                                    'z_position': n['z_index'],
                                    'y_position': n['y_index'],
                                    'x_position': n['x_index']
                                }
                                for i, n in enumerate(nodules)
                            ])

                            csv = results_df.to_csv(index=False)
                            st.download_button(
                                label="Download Results (CSV)",
                                data=csv,
                                file_name="nodule_detection_results.csv",
                                mime="text/csv",
                                use_container_width=True
                            )
                    else:
                        st.info(
                            "🔍 No nodules detected above the confidence threshold. Try lowering the threshold for more sensitive detection.")

    # Cleanup temp directory
    if temp_dir and os.path.exists(temp_dir):
        try:
            shutil.rmtree(temp_dir)
        except:
            pass

    # Show placeholder when no file uploaded
    if not mhd_file_path and not zip_file and not uploaded_files:
        st.info("👈 Please upload a CT scan to begin analysis")

        # Display sample information
        with st.expander("ℹ️ How to Prepare Your CT Scan Files"):
            st.markdown("""
            ### Required File Format
            CT scans are stored in two files:
            - **.mhd file**: Contains metadata (image dimensions, spacing, etc.)
            - **.raw or .zraw file**: Contains the actual pixel data

            ### How to Upload
            1. **Option A (Recommended)**:
               - Put both .mhd and .raw files in a ZIP folder
               - Upload the ZIP file

            2. **Option B**:
               - Upload both files separately using the multi-file uploader
               - Select .mhd and .raw files together

            ### Test Data
            If you don't have CT scan data, you can download sample scans from:
            - [LUNA16 Dataset](https://luna16.grand-challenge.org/)
            - [LIDC-IDRI Database](https://wiki.cancerimagingarchive.net/display/Public/LIDC-IDRI)
            """)

        with st.expander("🚀 How the Model Works"):
            st.markdown("""
            1. **Preprocessing:** CT scan is resampled to isotropic resolution (1×1×1 mm)
            2. **Normalization:** Intensity values normalized to lung window (-1200 to 600 HU)
            3. **Patch Extraction:** Sliding window extracts 64×64×64 patches
            4. **Inference:** 3D CNN classifies each patch as nodule or normal
            5. **Post-processing:** Non-maximum suppression removes duplicate detections
            6. **Visualization:** Results displayed in multiple views
            """)


if __name__ == "__main__":
    main()

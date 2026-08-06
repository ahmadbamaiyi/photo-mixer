import streamlit as st
import os
import shutil
import numpy as np
from PIL import Image
import cv2
import time
import tempfile

# ============================================
# PAGE CONFIG
# ============================================
st.set_page_config(page_title="Batch Folder Image Merger", layout="wide")
st.title("📁 Batch Folder Image Merger")
st.write("Upload files directly. The system will detect your folders based on filename patterns.")

# ============================================
# MERGE FUNCTION (Traditional OpenCV)
# ============================================
def merge_multiple_images(images_list, method='average'):
    """Merge multiple images"""
    base_shape = images_list[0].shape
    resized_images = []
    for img in images_list:
        if img.shape != base_shape:
            img = cv2.resize(img, (base_shape[1], base_shape[0]))
        resized_images.append(img.astype(np.float32))
    
    if method == 'average':
        merged = np.mean(resized_images, axis=0)
    elif method == 'max':
        merged = np.max(resized_images, axis=0)
    elif method == 'min':
        merged = np.min(resized_images, axis=0)
    else:
        merged = np.mean(resized_images, axis=0)
    
    return np.clip(merged, 0, 255).astype(np.uint8)

# ============================================
# MAIN PROCESSING FUNCTION
# ============================================
def process_flat_files(uploaded_files, output_path, merge_method='average'):
    """
    Processes flat uploaded files by grouping them into folders based on filename patterns
    """
    
    # Step 1: Group files by folder name
    folder_groups = {}
    for file in uploaded_files:
        # Extract folder name from filename (assuming format: FolderName (index).jpg)
        # Example: "Corn_Blight (1).jpg" -> folder = "Corn_Blight"
        filename = file.name
        if '(' in filename:
            folder_name = filename.split('(')[0].strip()
        else:
            # Fallback: use the first part of the filename as folder name
            folder_name = filename.split('_')[0].strip()
        
        if folder_name not in folder_groups:
            folder_groups[folder_name] = []
        folder_groups[folder_name].append(file)
    
    # Step 2: Get folder names and sort them
    subfolders = list(folder_groups.keys())
    subfolders.sort()
    
    if len(subfolders) < 2:
        return False, f"Need at least 2 groups based on filenames. Found: {subfolders}"
    
    st.write(f"✅ Detected folders: {subfolders}")
    
    # Step 3: Sort files within each folder by numeric index in filename
    for folder in subfolders:
        folder_groups[folder].sort(key=lambda x: int(''.join(filter(str.isdigit, x.name)) or 0))
    
    # Step 4: Save files to temporary directory structure
    temp_root = os.path.join(output_path, "temp_root")
    os.makedirs(temp_root, exist_ok=True)
    
    for folder in subfolders:
        folder_path = os.path.join(temp_root, folder)
        os.makedirs(folder_path, exist_ok=True)
        for file in folder_groups[folder]:
            file_path = os.path.join(folder_path, file.name)
            with open(file_path, "wb") as f:
                f.write(file.getbuffer())
    
    # Step 5: Create results directory
    results_path = os.path.join(output_path, "results")
    os.makedirs(results_path, exist_ok=True)
    
    # Step 6: Generate all combinations
    from itertools import combinations
    
    all_folders_to_create = []
    for folder in subfolders:
        all_folders_to_create.append(folder)
    for pair in combinations(subfolders, 2):
        all_folders_to_create.append(''.join(pair))
    for r in range(3, len(subfolders) + 1):
        for combo in combinations(subfolders, r):
            all_folders_to_create.append(''.join(combo))
    
    # Create output folders
    for folder_name in all_folders_to_create:
        os.makedirs(os.path.join(results_path, folder_name), exist_ok=True)
    
    # Step 7: Process each image index
    num_images = len(folder_groups[subfolders[0]])
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    total_operations = num_images * len(all_folders_to_create)
    current_operation = 0
    
    for img_idx in range(num_images):
        # Load current image from each folder
        current_images = {}
        for folder in subfolders:
            img_path = os.path.join(temp_root, folder, folder_groups[folder][img_idx].name)
            img = cv2.imread(img_path)
            if img is None:
                img = np.array(Image.open(img_path).convert('RGB'))
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            current_images[folder] = img
        
        # Process each combination
        for folder_name in all_folders_to_create:
            status_text.text(f"Processing {folder_name} - Image {img_idx + 1}/{num_images}")
            
            combo_folders = []
            for folder in subfolders:
                if folder in folder_name:
                    combo_folders.append(folder)
            
            combo_images = [current_images[f] for f in combo_folders]
            
            if len(combo_images) == 1:
                result_img = combo_images[0]
            else:
                result_img = merge_multiple_images(combo_images, method=merge_method)
            
            output_filename = f"merged_{img_idx + 1:03d}.png"
            output_filepath = os.path.join(results_path, folder_name, output_filename)
            
            result_pil = Image.fromarray(result_img)
            result_pil.save(output_filepath)
            
            current_operation += 1
            progress_bar.progress(current_operation / total_operations)
    
    progress_bar.progress(1.0)
    status_text.text("✅ Processing complete!")
    return True, results_path

# ============================================
# STREAMLIT UI
# ============================================

st.subheader("📤 Upload All Images")
uploaded_files = st.file_uploader(
    "Upload all images from all folders here (e.g., A, B, C)",
    type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
    accept_multiple_files=True
)

# Merge method selection
merge_method = st.selectbox(
    "Merge Method",
    ["average", "max", "min"],
    index=0,
    help="average = mean of pixels, max = brightest pixels, min = darkest pixels"
)

if st.button("🚀 Process All Combinations", disabled=not uploaded_files):
    if not uploaded_files:
        st.warning("Please upload files first.")
    else:
        with st.spinner("🔄 Processing your files..."):
            # Create output directory
            temp_dir = tempfile.mkdtemp()
            output_path = os.path.join(temp_dir, "output")
            os.makedirs(output_path, exist_ok=True)
            
            # Process
            success, message = process_flat_files(uploaded_files, output_path, merge_method)
            
            if success:
                st.success(f"✅ Processing complete!")
                
                # Create ZIP for download
                import zipfile
                with st.spinner("📦 Creating ZIP file for download..."):
                    zip_path = os.path.join(temp_dir, "results.zip")
                    with zipfile.ZipFile(zip_path, 'w') as zipf:
                        for root, dirs, files in os.walk(message):
                            for file in files:
                                file_path = os.path.join(root, file)
                                arcname = os.path.relpath(file_path, temp_dir)
                                zipf.write(file_path, arcname)
                
                with open(zip_path, "rb") as f:
                    st.download_button(
                        label="📥 Download All Results (ZIP)",
                        data=f,
                        file_name="merged_results.zip",
                        mime="application/zip"
                    )
                
                # Show structure
                st.subheader("📂 Generated Folder Structure:")
                for root, dirs, files in os.walk(message):
                    level = root.replace(message, '').count(os.sep)
                    indent = ' ' * (level * 4)
                    st.text(f"{indent}{os.path.basename(root)}/")
                    subindent = ' ' * ((level + 1) * 4)
                    for file in files[:3]:
                        st.text(f"{subindent}{file}")
                    if len(files) > 3:
                        st.text(f"{subindent}... and {len(files) - 3} more")
            else:
                st.error(f"❌ Error: {message}")
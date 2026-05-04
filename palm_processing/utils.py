import cv2
import numpy as np
from skimage.measure import label, regionprops, euler_number
from skimage.feature import graycomatrix, graycoprops

def apply_syllabus_enhancement(image):
    """
    Unit 2: Image Enhancement
    - Histogram Equalization
    - Median Filtering (Smoothing)
    - Image Negation (Optional)
    """
    # Convert to YCbCr (Unit 1: Color Models)
    ycbcr = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y, cb, cr = cv2.split(ycbcr)
    
    # Histogram Equalization on Y channel
    y_eq = cv2.equalizeHist(y)
    
    # Merge back
    enhanced_ycbcr = cv2.merge([y_eq, cb, cr])
    enhanced_bgr = cv2.cvtColor(enhanced_ycbcr, cv2.COLOR_YCrCb2BGR)
    
    # Median Filtering for noise removal
    smoothed = cv2.medianBlur(enhanced_bgr, 5)
    
    return smoothed

def extract_syllabus_features(image):
    """
    Unit 3: Image Analysis
    - Segmentation (Thresholding)
    - Region Representation (Area, Euler number, Eccentricity)
    - Texture based features (GLCM)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Thresholding (Unit 2)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Labeling for region analysis
    label_img = label(binary)
    regions = regionprops(label_img)
    
    if not regions:
        return None
        
    # Take the largest region (the palm)
    palm_region = max(regions, key=lambda r: r.area)
    
    features = {
        "area": palm_region.area, # Area
        "euler_number": euler_number(binary), # Euler number
        "eccentricity": palm_region.eccentricity, # Eccentricity
        "perimeter": palm_region.perimeter,
        "orientation": palm_region.orientation
    }
    
    # Texture features (GLCM)
    glcm = graycomatrix(gray, [1], [0], symmetric=True, normed=True)
    features["contrast"] = graycoprops(glcm, 'contrast')[0, 0]
    features["homogeneity"] = graycoprops(glcm, 'homogeneity')[0, 0]
    features["energy"] = graycoprops(glcm, 'energy')[0, 0]
    
    return features

def apply_syllabus_transform(image):
    """
    Unit 6: Image Transform
    - Singular Value Decomposition (SVD)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    u, s, vh = np.linalg.svd(gray, full_matrices=False)
    
    # SVD can be used for compression (Unit 4) or feature reduction
    # Here we just return the top singular values as features
    return s[:10].tolist()

import cv2
import numpy as np

def preprocess_image(image):
    """
    Image Sampling & Quantization
    Histogram Equalization
    Noise Removal
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Histogram Equalization for contrast enhancement
    equalized = cv2.equalizeHist(gray)
    
    # Gaussian Blur for noise removal
    blurred = cv2.GaussianBlur(equalized, (5, 5), 0)
    
    return blurred

def segment_palm(image):
    """
    Color Models (HSV/YCbCr)
    Thresholding
    Watershed Segmentation
    """
    # Convert to HSV for skin color detection
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Morphological operations to clean mask
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    return mask

def extract_lines(image):
    """
    Edge Detection (Canny/Sobel)
    Skeletonization
    """
    # Canny Edge Detection
    edges = cv2.Canny(image, 50, 150)
    
    # Skeletonization (using morphological thinning)
    size = np.size(edges)
    skel = np.zeros(edges.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
    
    # Simple thinning loop
    img = edges.copy()
    while True:
        open_img = cv2.morphologyEx(img, cv2.MORPH_OPEN, element)
        temp = cv2.subtract(img, open_img)
        eroded = cv2.erode(img, element)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded.copy()
        if cv2.countNonZero(img) == 0:
            break
            
    return skel

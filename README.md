# 🔮 Palm Oracle — AI-Powered Palmistry & Astrology Engine

An AI-driven palm reading application that utilizes a 4-Stage Image Processing and Machine Learning pipeline to analyze palm images and generate astrology-style personality predictions.

---

## 🏗️ Tech Stack

### Frontend
| Technology | Version | Purpose |
|---|---|---|
| **React** | 19.0.0 | UI component library (SPA) |
| **TypeScript** | 5.8.x | Type-safe JavaScript |
| **Vite** | 6.2.x | Build tool & dev server (HMR) |
| **Tailwind CSS** | 4.1.x | Utility-first CSS framework |
| **Motion (Framer Motion)** | 12.x | Page transitions & micro-animations |
| **Lucide React** | 0.546.x | Icon library |

### Backend / Server
| Technology | Version | Purpose |
|---|---|---|
| **Express.js** | 4.21.x | Node.js HTTP server |
| **TSX** | 4.21.x | TypeScript execution runtime (dev) |
| **Multer** | 2.1.x | Multipart file upload handling |
| **FastAPI** | latest | Python REST API (palm image analysis) |
| **Uvicorn** | latest | ASGI server for FastAPI |

### AI / Machine Learning
| Technology | Purpose |
|---|---|
| **Scikit-learn** | Supervised ML for palm trait classification (SVM, RF, KNN, GB) |
| **OpenCV** (`cv2`) | Image preprocessing, edge detection, segmentation |
| **Scikit-image** | GLCM texture features, region properties, Euler number |
| **NumPy / Pandas** | Numerical computation & dataset management |

---

## 🧠 Image Processing Engine: 4-Stage Pipeline

The core of Palm Oracle is an advanced 4-stage image processing engine built entirely using local computer vision and machine learning techniques, eliminating reliance on external APIs.

### Stage 1: Preprocessing & Standardization
The first stage ensures the input image is suitable for analysis and standardizes it for downstream tasks.
- **Image Quality Validation**: Evaluates the image for blur, exposure, contrast, and framing to ensure structural integrity.
- **Color Space Analysis**: Analyzes the image across multiple color spaces (RGB, HSV, YUV, YCbCr) and selects the optimal representation for skin tone and line isolation.
- **Sampling & Quantization**: Standardizes the image by resizing, applying Contrast Limited Adaptive Histogram Equalization (CLAHE), and color quantization to reduce noise.

### Stage 2: Enhancement & Segmentation
This stage isolates the palm and enhances its critical features (like lines and mounts).
- **Adaptive Enhancement**: Dynamically adjusts brightness, contrast, and gamma based on the image's histogram profile.
- **Noise Filtering**: Automatically characterizes noise profiles and applies appropriate filters (e.g., Gaussian, Median, Bilateral).
- **Sharpening**: Enhances edge transitions using adaptive sharpening techniques (e.g., Unsharp Masking, Laplacian).
- **Segmentation & Isolation**: Employs global/adaptive thresholding, edge detection (Canny, Sobel, Prewitt), watershed algorithms, and morphological operations (opening/erosion) to precisely isolate the palm from the background.

### Stage 3: Feature Extraction, Transforms & Compression
Extracts mathematically rigorous features from the isolated palm while optimizing data size.
- **Feature Extraction**: Captures boundary geometries, regional properties (Area, Euler Number, Eccentricity), and texture metrics (GLCM: contrast, correlation, energy, homogeneity) from the palm regions.
- **Transform Domain Processing**: Applies mathematical transformations including Discrete Fourier Transform (DFT), Discrete Cosine Transform (DCT), Affine transforms, and Singular Value Decomposition (SVD) for dimensionality reduction and structural analysis.
- **Compression**: Evaluates and applies various compression strategies (JPEG, Run-Length Encoding (RLE), Huffman coding, Scalar/Vector Quantization) for efficient feature storage and transmission.

### Stage 4: Classification & Explainability
The final stage interprets the extracted features using ensemble machine learning and provides visual feedback.
- **Feature Vector Generation**: Combines regional, textural, and transform-domain features into a unified vector, augmented with CNN-style embeddings.
- **Multi-Model Ensemble Classification**: Passes the feature vector through an ensemble of models including Support Vector Machines (SVM), Random Forests (RF), K-Nearest Neighbors (KNN), and Gradient Boosting (GB) to predict specific personality traits.
- **Explainability Overlays**: Generates visual overlays (e.g., heatmaps, bounding boxes, highlighted line contours) that demonstrate exactly which parts of the palm influenced the engine's predictions.
- **Trait Score Generation**: Outputs the final deterministic palmistry readings and confidence scores.

---

## 📜 Disclaimer

Palmistry is a traditional practice and is **not scientifically proven**. This application uses AI for **entertainment and educational purposes only**. Do not use it for medical, financial, or legal decisions.

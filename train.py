import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import os

def generate_synthetic_palm_dataset(n_samples=500):
    """
    Generate synthetic dataset based on syllabus features:
    - Area (Unit 3)
    - Euler number (Unit 3)
    - Eccentricity (Unit 3)
    - Texture: Contrast, Homogeneity, Energy (Unit 3)
    - SVD top values (Unit 6)
    """
    np.random.seed(42)
    
    # Features: Area, Euler, Eccentricity, Contrast, Homogeneity, Energy, SVD_1, SVD_2
    # Labels: 0 (Stable), 1 (Creative), 2 (Analytical), 3 (Emotional)
    
    # Stable: High Area, Low Eccentricity (Square), High Homogeneity
    # Creative: Medium Area, High Eccentricity (Conic), High Contrast
    # Analytical: Medium Area, Medium Eccentricity (Rectangular), High Energy
    # Emotional: Low Area, High Eccentricity (Spatulate), Low Homogeneity
    
    data = []
    for _ in range(n_samples):
        label = np.random.randint(0, 4)
        
        if label == 0: # Stable
            area = np.random.normal(50000, 5000)
            euler = 1
            eccentricity = np.random.normal(0.2, 0.05)
            contrast = np.random.normal(10, 2)
            homogeneity = np.random.normal(0.8, 0.05)
            energy = np.random.normal(0.5, 0.1)
        elif label == 1: # Creative
            area = np.random.normal(40000, 4000)
            euler = 1
            eccentricity = np.random.normal(0.8, 0.05)
            contrast = np.random.normal(50, 10)
            homogeneity = np.random.normal(0.4, 0.1)
            energy = np.random.normal(0.2, 0.05)
        elif label == 2: # Analytical
            area = np.random.normal(45000, 4500)
            euler = 1
            eccentricity = np.random.normal(0.5, 0.1)
            contrast = np.random.normal(30, 5)
            homogeneity = np.random.normal(0.6, 0.1)
            energy = np.random.normal(0.7, 0.1)
        else: # Emotional
            area = np.random.normal(35000, 3500)
            euler = 0 # Complex lines
            eccentricity = np.random.normal(0.9, 0.05)
            contrast = np.random.normal(20, 5)
            homogeneity = np.random.normal(0.3, 0.1)
            energy = np.random.normal(0.1, 0.05)
            
        data.append([area, euler, eccentricity, contrast, homogeneity, energy, label])
        
    columns = ["area", "euler_number", "eccentricity", "contrast", "homogeneity", "energy", "label"]
    return pd.DataFrame(data, columns=columns)

def train_syllabus_model():
    """
    Unit 5: Object recognition
    - Automated object recognition system
    - Pattern and pattern class
    """
    print("Generating synthetic dataset based on syllabus features...")
    df = generate_synthetic_palm_dataset()
    
    X = df.drop("label", axis=1)
    y = df["label"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest Classifier (Unit 5: Pattern Recognition)...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"Model Accuracy: {acc * 100:.2f}%")
    
    # Save model
    os.makedirs("models", exist_ok=True)
    with open("models/palm_classifier.pkl", "wb") as f:
        pickle.dump(clf, f)
    print("Model saved to models/palm_classifier.pkl")

if __name__ == "__main__":
    train_syllabus_model()

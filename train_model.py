import os
import librosa
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle

def extrage_caracteristici_stabile(waveform, sr):

    y = librosa.util.normalize(waveform)
    mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr).T, axis=0)
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr).T, axis=0)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y).T, axis=0)
    return np.hstack([mfccs, centroid, rolloff, zcr])

def train():
    data_path = 'dataset'
    features, labels = [], []

    if not os.path.exists(data_path):
        print("Eroare: Creeaza folderul 'dataset' cu subfolderele: pian, chitara, flaut")
        return

    classes = sorted([d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))])

    for class_name in classes:
        class_dir = os.path.join(data_path, class_name)
        print(f"Procesez clasa: {class_name}...")
        for file in os.listdir(class_dir):
            if file.lower().endswith(('.wav', '.mp3')):
                try:
                    y, sr = librosa.load(os.path.join(class_dir, file), duration=4)
                    y, _ = librosa.effects.trim(y)

                    feat = extrage_caracteristici_stabile(y, sr)
                    features.append(feat)
                    labels.append(class_name)
                except:
                    continue

    X, y = np.array(features), np.array(labels)
    X, y = shuffle(X, y, random_state=42)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_scaled, y)

    joblib.dump((model, classes, scaler), 'model_instrumente.pkl')
    print(f"\nSucces! Model salvat pentru: {classes}")

if __name__ == "__main__":
    train()

import numpy as np
import json
import os

os.makedirs('js', exist_ok=True)

CLASSES = [
    'Healthy_Maize', 'Maize_Northern_Leaf_Blight',
    'Healthy_Cassava', 'Cassava_Mosaic_Disease',
    'Coffee_Leaf_Rust', 'Bean_Angular_Leaf_Spot',
    'Banana_Black_Sigatoka', 'Sweet_Potato_Virus'
]
NUM_CLASSES = len(CLASSES)
IMG_SIZE = 48
NUM_SAMPLES = 2000

rng = np.random.RandomState(42)

def generate_synthetic_image(label, size=48):
    img = np.zeros((size, size, 3))
    if label in (0, 2):
        green = rng.uniform(0.3, 0.7)
        variation = rng.uniform(0.05, 0.15)
        img[:, :, 0] = rng.normal(green * 0.4, variation, (size, size)).clip(0, 1)
        img[:, :, 1] = rng.normal(green * 0.9, variation, (size, size)).clip(0, 1)
        img[:, :, 2] = rng.normal(green * 0.3, variation, (size, size)).clip(0, 1)
    if label == 0:
        n_spots = rng.randint(20, 60)
        for _ in range(n_spots):
            x, y = rng.randint(2, size-2, 2)
            r = rng.uniform(1, 4)
            for dx in range(-int(r), int(r)+1):
                for dy in range(-int(r), int(r)+1):
                    if dx*dx + dy*dy <= r*r and 0 <= x+dx < size and 0 <= y+dy < size:
                        img[y+dy, x+dx] = [0.1, 0.5, 0.1]
        img[:, :, 0] += rng.uniform(0, 0.05, (size, size))
        img = img.clip(0, 1)
    if label == 1:
        for _ in range(rng.randint(15, 40)):
            x, y = rng.randint(4, size-4, 2)
            for dx in range(-4, 5):
                for dy in range(-2, 3):
                    if 0 <= y+dy < size and 0 <= x+dx < size:
                        img[y+dy, x+dx] = [0.35 + rng.uniform(-0.05, 0.05), 0.2 + rng.uniform(-0.05, 0.05), 0.1 + rng.uniform(-0.05, 0.05)]
        img[:, :, 0] += rng.uniform(0, 0.08, (size, size))
        img = img.clip(0, 1)
    if label == 3:
        pattern = np.zeros((size, size))
        for i in range(size):
            for j in range(size):
                pattern[i, j] = 0.5 + 0.5 * np.sin(i * 0.4 + j * 0.3 + label * 2) * np.cos(j * 0.2 - i * 0.5)
        img[:, :, 0] = pattern * 0.5 + 0.1
        img[:, :, 1] = pattern * 0.7 + 0.1
        img[:, :, 2] = (1 - pattern) * 0.5 + 0.1
        img[:, :, 0] += rng.uniform(0, 0.05, (size, size))
        img = img.clip(0, 1)
    if label == 4:
        img[:, :, 1] = rng.normal(0.4, 0.1, (size, size)).clip(0, 1)
        img[:, :, 0] = rng.normal(0.5, 0.1, (size, size)).clip(0, 1)
        img[:, :, 2] = rng.normal(0.2, 0.05, (size, size)).clip(0, 1)
        for _ in range(rng.randint(30, 80)):
            x, y = rng.randint(1, size-1, 2)
            r = rng.uniform(1, 5)
            for dx in range(-int(r), int(r)+1):
                for dy in range(-int(r), int(r)+1):
                    if dx*dx + dy*dy <= r*r and 0 <= x+dx < size and 0 <= y+dy < size:
                        img[y+dy, x+dx] = [0.7 + rng.uniform(-0.1, 0.1), 0.2 + rng.uniform(-0.05, 0.05), 0.05 + rng.uniform(-0.03, 0.03)]
        img = img.clip(0, 1)
    if label == 5:
        for _ in range(rng.randint(40, 100)):
            x, y = rng.randint(1, size-1, 2)
            r = rng.uniform(0.5, 2.5)
            for dx in range(-int(r), int(r)+1):
                for dy in range(-int(r), int(r)+1):
                    if dx*dx + dy*dy <= r*r and 0 <= x+dx < size and 0 <= y+dy < size:
                        img[y+dy, x+dx] = [0.2, 0.15, 0.05]
        img[:, :, 1] += 0.3
        img = img.clip(0, 1)
    if label == 6:
        for _ in range(rng.randint(10, 25)):
            x, y = rng.randint(3, size-3, 2)
            for dx in range(-6, 7):
                for dy in range(-2, 3):
                    if 0 <= y+dy < size and 0 <= x+dx < size:
                        img[y+dy, x+dx] = [0.2, 0.1, 0.05]
        img[:, :, 1] += 0.35
        img = img.clip(0, 1)
    if label == 7:
        pattern = np.zeros((size, size))
        for i in range(size):
            for j in range(size):
                pattern[i, j] = 0.5 + 0.5 * np.sin(i * 0.5 + j * 0.7) * np.sin((i - j) * 0.3)
        img[:, :, 0] = (1 - pattern) * 0.6 + 0.1
        img[:, :, 1] = pattern * 0.6 + 0.1
        img[:, :, 2] = (1 - pattern) * 0.3 + 0.1
        img[:, :, 0] += rng.uniform(0, 0.05, (size, size))
        img = img.clip(0, 1)
    noise = rng.normal(0, 0.02, (size, size, 3))
    return (img + noise).clip(0, 1).astype(np.float32)

print("Generating synthetic crop leaf dataset...")
images = []
labels = []
for i in range(NUM_SAMPLES):
    label = i % NUM_CLASSES
    img = generate_synthetic_image(label, IMG_SIZE)
    images.append(img)
    labels.append(label)
images = np.array(images)
labels = np.array(labels)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

X = images.reshape(NUM_SAMPLES, -1)
y = labels

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print("Training neural network on leaf image features...")
from sklearn.neural_network import MLPClassifier

mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation='relu',
    solver='adam',
    max_iter=100,
    random_state=42,
    verbose=True,
    early_stopping=True,
    validation_fraction=0.1
)
mlp.fit(X_train_s, y_train)

y_pred = mlp.predict(X_test_s)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred, target_names=CLASSES, digits=4))

coefs = [w.tolist() for w in mlp.coefs_]
intercepts = [b.tolist() for b in mlp.intercepts_]

model_data = {
    "classes": CLASSES,
    "num_classes": NUM_CLASSES,
    "img_size": IMG_SIZE,
    "input_dim": IMG_SIZE * IMG_SIZE * 3,
    "hidden_layers": [128, 64],
    "weights": coefs,
    "biases": intercepts,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "test_accuracy": round(float(acc), 4)
}

with open('js/model_data.js', 'w') as f:
    f.write(f"const MODEL_DATA = {json.dumps(model_data)};\n")

print(f"\nModel exported to js/model_data.js")
print(f"Test accuracy on synthetic data: {acc:.4f}")
print(f"Classes: {CLASSES}")

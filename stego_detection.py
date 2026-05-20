import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.utils import shuffle

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# --------------------------------------------------
# STEP 0: JPG → PNG (IMPORTANT)
# --------------------------------------------------

input_folder = "dataset/cover"
png_folder = "dataset/cover_png"
os.makedirs(png_folder, exist_ok=True)

for file in os.listdir(input_folder):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        img = cv2.imread(os.path.join(input_folder, file))
        if img is None:
            continue
        new_name = file.split('.')[0] + ".png"
        cv2.imwrite(os.path.join(png_folder, new_name), img)

print("JPG → PNG conversion done!")

# --------------------------------------------------
# STEP 1: LSB EMBED
# --------------------------------------------------

def lsb_embed(image, message):
    binary = ''.join(format(ord(c), '08b') for c in message)
    binary += '11111110'
    idx = 0
    img = image.copy()

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            if idx < len(binary):
                img[i, j] = (img[i, j] // 2) * 2 + int(binary[idx])
                idx += 1
    return img

# --------------------------------------------------
# STEP 2: LSB EXTRACT
# --------------------------------------------------

def lsb_extract(image):
    binary = ""

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            binary += str(image[i, j] % 2)

    end = binary.find('11111110')
    if end != -1:
        binary = binary[:end]

    message = ""
    for i in range(0, len(binary), 8):
        byte = binary[i:i+8]
        if len(byte) == 8:
            message += chr(int(byte, 2))

    return message

# --------------------------------------------------
# STEP 3: GENERATE STEGO IMAGES
# --------------------------------------------------

cover_path = png_folder
stego_path = "dataset/stego"

if os.path.exists(stego_path):
    for f in os.listdir(stego_path):
        os.remove(os.path.join(stego_path, f))
else:
    os.makedirs(stego_path)

secret_message = "Water"

print("\n--- Generating Stego Images ---\n")

for file in os.listdir(cover_path):
    if not file.endswith(".png"):
        continue

    img = cv2.imread(os.path.join(cover_path, file), 0)
    if img is None:
        continue

    stego_img = lsb_embed(img, secret_message)
    cv2.imwrite(os.path.join(stego_path, file), stego_img)

    print("Processed:", file)

print("\nStego images created successfully!\n")

# --------------------------------------------------
# STEP 4: VERIFY EXTRACTION (ALL IMAGES)
# --------------------------------------------------

print("\n--- Extraction Test (ALL IMAGES) ---\n")

all_correct = True

for file in os.listdir(stego_path):
    if not file.endswith(".png"):
        continue

    img = cv2.imread(os.path.join(stego_path, file), 0)
    if img is None:
        continue

    extracted = lsb_extract(img)

    print("Image:", file)
    print("Extracted:", extracted)
    print("-----------------------")

    if extracted != "Water":
        all_correct = False

if all_correct:
    print("✅ Message embedded correctly in ALL images\n")
else:
    print("❌ Some images failed\n")

# --------------------------------------------------
# STEP 5: LOAD DATASET
# --------------------------------------------------

def load_images(folder, label):
    images, labels = [], []

    for file in os.listdir(folder):
        if not file.endswith(".png"):
            continue

        img = cv2.imread(os.path.join(folder, file), 0)
        if img is None:
            continue

        img = cv2.resize(img, (128, 128))
        images.append(img / 255.0)
        labels.append(label)

    return images, labels

cover_data, cover_labels = load_images(cover_path, 0)
stego_data, stego_labels = load_images(stego_path, 1)

X = np.array(cover_data + stego_data).reshape(-1, 128, 128, 1)
y = np.array(cover_labels + stego_labels)

# 🔥 SHUFFLE + BALANCE
X, y = shuffle(X, y, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------------------------------------
# STEP 6: CNN MODEL
# --------------------------------------------------

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,1)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\n--- Training Started ---\n")

model.fit(X_train, y_train, epochs=15, batch_size=4)

print("\n--- Training Completed ---\n")

# --------------------------------------------------
# STEP 7: METRICS
# --------------------------------------------------

y_pred = (model.predict(X_test) > 0.5).astype(int)

print("\nClassification Results:")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred, zero_division=0))
print("F1-Score :", f1_score(y_test, y_pred, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# --------------------------------------------------
# STEP 8: PSNR + SSIM
# --------------------------------------------------

psnr_vals = []
ssim_vals = []

for file in os.listdir(stego_path):
    if not file.endswith(".png"):
        continue

    cover = cv2.imread(os.path.join(cover_path, file), 0)
    stego = cv2.imread(os.path.join(stego_path, file), 0)

    if cover is None or stego is None:
        continue

    psnr_vals.append(peak_signal_noise_ratio(cover, stego))
    ssim_vals.append(structural_similarity(cover, stego))

print("\nImage Quality Metrics:")
print("Average PSNR =", np.mean(psnr_vals))
print("Average SSIM =", np.mean(ssim_vals))

print("\n--- Execution Completed Successfully ---")
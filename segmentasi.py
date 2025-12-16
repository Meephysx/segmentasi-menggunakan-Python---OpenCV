import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

IMAGE_FOLDER = "images"
OUTPUT_THRESHOLD = "output/threshold"
OUTPUT_KMEANS = "output/kmeans"

# Buat folder output jika belum ada
os.makedirs(OUTPUT_THRESHOLD, exist_ok=True)
os.makedirs(OUTPUT_KMEANS, exist_ok=True)

# Loop semua gambar
for file in os.listdir(IMAGE_FOLDER):
    img_path = os.path.join(IMAGE_FOLDER, file)

    image = cv2.imread(img_path)
    image = cv2.resize(image, (400, 400))

    # ======================
    # METODE 1: THRESHOLDING
    # ======================
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Simpan hasil threshold
    cv2.imwrite(os.path.join(OUTPUT_THRESHOLD, file), thresh)

    # ======================
    # METODE 2: K-MEANS
    # ======================
    pixel_values = image.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)

    k = 3
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(
        pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )

    centers = np.uint8(centers)
    segmented_data = centers[labels.flatten()]
    segmented_image = segmented_data.reshape(image.shape)

    # Simpan hasil k-means
    cv2.imwrite(os.path.join(OUTPUT_KMEANS, file), segmented_image)

    # ======================
    # TAMPILKAN HASIL
    # ======================
    plt.figure(figsize=(9, 3))

    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("Asli")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(thresh, cmap="gray")
    plt.title("Threshold")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(segmented_image, cv2.COLOR_BGR2RGB))
    plt.title("K-Means")
    plt.axis("off")

    plt.suptitle(file)
    plt.show()

print("Segmentasi selesai. Hasil tersimpan di folder output.")

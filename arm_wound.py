import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

print("BANDAID PLACED ON WOUND – MULTIPLE IMAGES")

# ---------- LOAD BAND-AID ----------
bandaid_orig = cv2.imread("bandaid.png", cv2.IMREAD_UNCHANGED)
if bandaid_orig is None:
    raise ValueError("Bandaid image NOT loaded")

image_folder = "arm_images"

image_files = sorted([
    f for f in os.listdir(image_folder)
    if f.lower().endswith((".jpg", ".png", ".webp"))
])

def rotate_no_crop(image, angle):
    h, w = image.shape[:2]
    center = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])

    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    return cv2.warpAffine(
        image, M, (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

# ---------- PROCESS EACH IMAGE ----------
for img_name in image_files:
    print(f"\nProcessing: {img_name}")

    image = cv2.imread(os.path.join(image_folder, img_name))
    if image is None:
        print("Skipping image:", img_name)
        continue

    original = image.copy()
    bandaid = bandaid_orig.copy()

    # ---------- WOUND DETECTION ----------
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 30, 30])
    upper_red1 = np.array([20, 255, 255])
    lower_red2 = np.array([160, 30, 30])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    wound_mask = mask1 + mask2

    kernel = np.ones((5, 5), np.uint8)
    wound_mask = cv2.morphologyEx(wound_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        wound_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        print("No wound detected in", img_name)
        continue

    c = max(contours, key=cv2.contourArea)

    rect = cv2.minAreaRect(c)
    angle = rect[-1]
    if angle < -45:
        angle += 90

    angle = angle * 0.2  # rotation strength

    box = cv2.boxPoints(rect)
    box = np.int32(box)
    cv2.drawContours(original, [box], 0, (0, 255, 0), 2)

    # ---------- BAND-AID PREP ----------
    bandaid = cv2.resize(bandaid, (210, 110))
    gray = cv2.cvtColor(bandaid, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = mask / 255.0

    bandaid = rotate_no_crop(bandaid, angle)
    mask = rotate_no_crop(mask, angle)
    # ---------- REMOVE ROTATION ARTIFACTS (CRITICAL FIX) ----------
    


    # ---------- PLACE BAND-AID ----------
    (cx, cy), _, _ = rect
    cx, cy = int(cx), int(cy)
    cy += -20  # move slightly above wound

    bh, bw = bandaid.shape[:2]

    x1 = np.clip(cx - bw // 2, 0, image.shape[1] - bw)
    y1 = np.clip(cy - bh // 2, 0, image.shape[0] - bh)
    x2 = x1 + bw
    y2 = y1 + bh

    roi = image[y1:y2, x1:x2]

    mask_blur = cv2.GaussianBlur(mask, (21, 21), 0)
    alpha = 0.85 * mask_blur

    for c in range(3):
        roi[:, :, c] = alpha * bandaid[:, :, c] + (1 - alpha) * roi[:, :, c]

    image[y1:y2, x1:x2] = roi

    # ---------- SHOW RESULT ----------
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title("Original Image (Wound Detected)")
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Band-Aid Applied ")
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.suptitle(img_name)
    plt.show()


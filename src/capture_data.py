import cv2
import os
import time

CLASS_NAME = "Space"
NUM_IMAGES = 300
SAVE_DIR = f"data/ISL/{CLASS_NAME}"

os.makedirs(SAVE_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)
print(f"Get ready to sign '{CLASS_NAME}'.")
print("Press 's' to start capturing 300 frames...")

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    cv2.putText(
        frame,
        f"Press 's' to start capturing: {CLASS_NAME}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )
    cv2.imshow("Capture", frame)

    if cv2.waitKey(1) & 0xFF == ord("s"):
        break

print("Capturing...")
count = 0
while count < NUM_IMAGES:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    # Save the raw image
    img_path = os.path.join(
        SAVE_DIR, f"webcam_{CLASS_NAME}_{int(time.time()*1000)}.jpg"
    )
    cv2.imwrite(img_path, frame)

    # Draw progress
    cv2.putText(
        frame,
        f"Captured: {count+1}/{NUM_IMAGES}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )
    cv2.imshow("Capture", frame)

    count += 1
    cv2.waitKey(50)  # Slight delay to get different micro-movements

cap.release()
cv2.destroyAllWindows()
print(f"✅ Successfully saved {NUM_IMAGES} images to {SAVE_DIR}")

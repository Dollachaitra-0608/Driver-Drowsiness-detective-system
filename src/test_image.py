import cv2
from detect_drowsiness import cnn_predict

image_path = "test.jpg"   # put your image here

img = cv2.imread(image_path)

label, confidence = cnn_predict(img)

result = "DROWSY" if label == 1 else "AWAKE"

print("Prediction:", result)
print("Confidence:", confidence)

cv2.putText(img, f"{result} ({confidence:.2f})", (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

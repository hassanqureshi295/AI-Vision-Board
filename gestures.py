# gestures.py
import sys
import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout, QPushButton
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import QThread, Signal
from ultralytics import YOLO

# -------------------------------
# Simple placeholder gesture classifier
# -------------------------------
class GestureClassifier:
    def __init__(self):
        self.labels = ["Thumbs Up", "Peace", "Fist", "Open Hand"]

    def predict(self, img):
        # Return a random label as placeholder
        return np.random.choice(self.labels)

# -------------------------------
# Video thread for real-time capture
# -------------------------------
class VideoThread(QThread):
    change_pixmap_signal = Signal(np.ndarray)

    def __init__(self):
        super().__init__()
        self._run_flag = True
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Error: Cannot open webcam")
        self.model = YOLO("yolov8n.pt")  # hand detection YOLOv8
        self.gesture_model = GestureClassifier()

    def run(self):
        while self._run_flag:
            ret, frame = self.cap.read()
            if ret:
                img = cv2.resize(frame, (640, 480))
                results = self.model(img)

                for result in results:
                    for box in result.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = map(int, box)
                        hand_crop = img[y1:y2, x1:x2]
                        if hand_crop.size != 0:
                            label = self.gesture_model.predict(hand_crop)
                            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                            cv2.putText(img, label, (x1, y1-10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

                self.change_pixmap_signal.emit(img)

        self.cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()

# -------------------------------
# Main GUI for PySide6
# -------------------------------
class HandGestureApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-Time Hand Gesture Recognition")
        self.setGeometry(200, 100, 700, 550)

        self.image_label = QLabel(self)
        self.image_label.setFixedSize(640, 480)

        self.quit_btn = QPushButton("Exit")
        self.quit_btn.clicked.connect(self.close_app)

        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        layout.addWidget(self.quit_btn)
        self.setLayout(layout)

        self.thread = VideoThread()
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.start()

    def close_app(self):
        self.thread.stop()
        self.close()

    def update_image(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_image))

# -------------------------------
# Test run
# -------------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    a = HandGestureApp()
    a.show()
    sys.exit(app.exec())

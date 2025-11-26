import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QVBoxLayout, QPushButton, QHBoxLayout
)
from PySide6.QtGui import QPixmap, QImage, QFont
from PySide6.QtCore import Qt, QThread, Signal
import sys

class HandDetectThread(QThread):
    update_frame = Signal(QImage)
    finished = Signal(str)

    def __init__(self, cfg_path, weights_path, names=None):
        super().__init__()
        self.cfg = cfg_path
        self.weights = weights_path
        self.names = names
        self.running = True

        # Load YOLO network
        self.net = cv2.dnn.readNetFromDarknet(self.cfg, self.weights)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        # Get output layer names
        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[i[0] - 1] for i in self.net.getUnconnectedOutLayers()]

    def run(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.finished.emit("Cannot open camera")
            return

        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue

            height, width, _ = frame.shape

            # Prepare blob for YOLO
            blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
            self.net.setInput(blob)
            outs = self.net.forward(self.output_layers)

            class_ids = []
            confidences = []
            boxes = []

            # Analyze detections
            for out in outs:
                for detection in out:
                    scores = detection[5:]
                    class_id = np.argmax(scores)
                    confidence = scores[class_id]
                    if confidence > 0.5:  # threshold
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)
                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)

            # Non-max suppression
            indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

            # Draw bounding boxes
            for i in indices:
                i = i[0]
                x, y, w, h = boxes[i]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                label = f"Hand: {confidences[i]:.2f}"
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            # Convert to QImage
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            bytes_per_line = ch * w
            qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.update_frame.emit(qt_img)

        cap.release()
        self.finished.emit("Stopped")

    def stop(self):
        self.running = False
        self.wait()


class HandGestureApp(QWidget):
    def __init__(self, cfg, weights):
        super().__init__()
        self.setWindowTitle("Hand Gesture Detection (YOLO)")
        self.setMinimumSize(800, 600)
        self.thread = None
        self.cfg = cfg
        self.weights = weights
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        self.setLayout(layout)

        title = QLabel("Hand Detection (YOLOv3)")
        title.setFont(QFont("Segoe UI", 16, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        self.camera_label = QLabel()
        self.camera_label.setFixedSize(640, 480)
        self.camera_label.setStyleSheet("background-color: black;")
        layout.addWidget(self.camera_label, alignment=Qt.AlignCenter)

        btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self.start_detection)
        btn_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_detection)
        btn_layout.addWidget(self.stop_btn)

        layout.addLayout(btn_layout)

    def start_detection(self):
        if self.thread is None:
            self.thread = HandDetectThread(self.cfg, self.weights)
            self.thread.update_frame.connect(self.update_frame)
            self.thread.finished.connect(self.on_finished)
            self.thread.start()

    def stop_detection(self):
        if self.thread:
            self.thread.stop()

    def update_frame(self, qimage):
        pix = QPixmap.fromImage(qimage)
        self.camera_label.setPixmap(pix.scaled(
            self.camera_label.size(), Qt.KeepAspectRatio
        ))

    def on_finished(self, msg):
        self.thread = None
        print("Thread finished:", msg)
        self.camera_label.clear()


if __name__ == "__main__":
    # Replace these with the paths where you saved the YOLO model
    cfg_path = "models/hand/yolov3-hand.cfg"
    weights_path = "models/hand/yolov3-hand.weights"

    app = QApplication(sys.argv)
    window = HandGestureApp(cfg_path, weights_path)
    window.show()
    sys.exit(app.exec())

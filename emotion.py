from PySide6.QtWidgets import QDialog, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QMessageBox
from PySide6.QtGui import QPixmap, QImage, QFont
from PySide6.QtCore import Qt, QThread, Signal
import cv2
from deepface import DeepFace

# === Thread for Emotion Detection ===
class EmotionThread(QThread):
    update_frame = Signal(QImage)
    update_emotion = Signal(str)
    finished = Signal(str)

    def __init__(self):
        super().__init__()
        self.running = True

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.finished.emit("Cannot access camera!")
            return

        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue

            # Resize for faster detection
            frame_resized = cv2.resize(frame, (640, 480))

            try:
                # Detect emotion using MTCNN backend
                result = DeepFace.analyze(
                    frame_resized,
                    actions=['emotion'],
                    enforce_detection=False,
                    detector_backend='mtcnn'
                )
                dominant_emotion = result['dominant_emotion']
                self.update_emotion.emit(dominant_emotion)
            except Exception as e:
                self.update_emotion.emit("Face Not Detected")

            # Convert frame to QImage
            rgb_image = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.update_frame.emit(qt_img)

        cap.release()
        self.finished.emit("Detection Stopped")

# === Emotion Detection UI ===
class EmotionApp(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Mood / Emotion Detection")
        self.setMinimumSize(800, 600)
        self.setStyleSheet("background-color: #f9f9f9; color: #333;")
        self.thread = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        self.setLayout(layout)

        title = QLabel("Mood / Emotion Detection")
        title.setFont(QFont("Segoe UI", 24, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        # Camera preview
        self.camera_label = QLabel()
        self.camera_label.setFixedSize(640, 480)
        self.camera_label.setStyleSheet("background-color: black;")
        layout.addWidget(self.camera_label, alignment=Qt.AlignCenter)

        # Emotion label
        self.emotion_label = QLabel("Emotion: N/A")
        self.emotion_label.setFont(QFont("Segoe UI", 20, QFont.Bold))
        self.emotion_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.emotion_label)

        # Buttons
        btn_layout = QHBoxLayout()
        layout.addLayout(btn_layout)

        self.start_btn = QPushButton("Start Detection")
        self.start_btn.setFont(QFont("Segoe UI", 12, QFont.Bold))
        self.start_btn.setStyleSheet("background-color: darkblue; color: white; border-radius: 8px; height: 40px;")
        self.start_btn.clicked.connect(self.start_detection)
        btn_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop Detection")
        self.stop_btn.setFont(QFont("Segoe UI", 12, QFont.Bold))
        self.stop_btn.setStyleSheet("background-color: darkred; color: white; border-radius: 8px; height: 40px;")
        self.stop_btn.clicked.connect(self.stop_detection)
        btn_layout.addWidget(self.stop_btn)

    def start_detection(self):
        if self.thread is None:
            self.thread = EmotionThread()
            self.thread.update_frame.connect(self.update_frame)
            self.thread.update_emotion.connect(self.update_emotion)
            self.thread.finished.connect(self.detection_stopped)
            self.thread.start()

    def stop_detection(self):
        if self.thread:
            self.thread.running = False
            self.thread.wait()

    def update_frame(self, image):
        self.camera_label.setPixmap(QPixmap.fromImage(image).scaled(
            self.camera_label.size(), Qt.KeepAspectRatio
        ))

    def update_emotion(self, emotion):
        self.emotion_label.setText(f"Emotion: {emotion}")

    def detection_stopped(self, msg):
        QMessageBox.information(self, "Info", msg)
        self.thread = None
        self.camera_label.clear()
        self.emotion_label.setText("Emotion: N/A")

# === Run ===
if __name__ == "__main__":
    from PySide6.QtWidgets import QApplication
    import sys

    app = QApplication(sys.argv)
    window = EmotionApp()
    window.show()
    sys.exit(app.exec())

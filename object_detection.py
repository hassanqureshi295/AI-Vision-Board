from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtCore import Qt, QTimer, QThread, Signal
import cv2
from ultralytics import YOLO

# Thread to run YOLO detection
class DetectionThread(QThread):
    frame_ready = Signal(object)

    def __init__(self):
        super().__init__()
        self.cap = cv2.VideoCapture(0)
        self.model = YOLO("yolov8n.pt")
        self.running = True

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue
            results = self.model(frame)[0]
            annotated_frame = results.plot()
            self.frame_ready.emit(annotated_frame)

    def stop(self):
        self.running = False
        self.cap.release()
        self.quit()
        self.wait()

# Object Detection GUI
class ObjectDetectionWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Object Detection")
        self.setGeometry(300, 150, 1000, 700)
        self.setStyleSheet("background-color: #ffffff;")

        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        self.title_label = QLabel("Object Detection (YOLOv8)")
        self.title_label.setFont(QFont("Segoe UI", 20, QFont.Bold))
        self.title_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.title_label)

        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.video_label, stretch=1)

        self.close_btn = QPushButton("Close Detection")
        self.close_btn.setFont(QFont("Segoe UI", 12, QFont.Bold))
        self.close_btn.clicked.connect(self.close_detection)
        self.layout.addWidget(self.close_btn, alignment=Qt.AlignCenter)

        # Start detection thread
        self.det_thread = DetectionThread()
        self.det_thread.frame_ready.connect(self.update_frame)
        self.det_thread.start()

    def update_frame(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qt_image)
        self.video_label.setPixmap(pix)

    def close_detection(self):
        self.det_thread.stop()
        self.close()
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtCore import Qt, QThread, Signal
import cv2
from ultralytics import YOLO

# === Detection Thread ===
class DetectionThread(QThread):
    frame_ready = Signal(object)

    def __init__(self):
        super().__init__()
        self.cap = cv2.VideoCapture(0)
        self.model = YOLO("yolov8n.pt")  # make sure yolov8n.pt exists
        self.running = True

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            results = self.model(frame)[0]
            annotated_frame = frame.copy()

            # Draw bounding boxes with class labels and confidence
            if results.boxes is not None and len(results.boxes) > 0:
                for i, box in enumerate(results.boxes.xyxy):
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Get class label and confidence
                    if results.boxes.cls is not None and results.boxes.conf is not None:
                        cls_id = int(results.boxes.cls[i])
                        conf = float(results.boxes.conf[i])
                        label = f"{self.model.names.get(cls_id, cls_id)}: {conf:.2f}"
                        cv2.putText(
                            annotated_frame, label, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                        )

            self.frame_ready.emit(annotated_frame)



    def stop(self):
        self.running = False
        self.cap.release()
        self.quit()
        self.wait()


# === Object Detection GUI ===
class ObjectDetectionWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Object Detection")
        self.setGeometry(300, 150, 1000, 700)
        self.setStyleSheet("background-color: #ffffff;")

        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        # Title
        self.title_label = QLabel("Object Detection (YOLOv8)")
        self.title_label.setFont(QFont("Segoe UI", 20, QFont.Bold))
        self.title_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.title_label)

        # Video feed label
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.video_label, stretch=1)

        # Close button
        self.close_btn = QPushButton("Close Detection")
        self.close_btn.setFont(QFont("Segoe UI", 12, QFont.Bold))
        self.close_btn.clicked.connect(self.close_detection)
        self.layout.addWidget(self.close_btn, alignment=Qt.AlignCenter)

        # Start detection thread
        self.det_thread = DetectionThread()
        self.det_thread.frame_ready.connect(self.update_frame)
        self.det_thread.start()

    def update_frame(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qt_image)
        self.video_label.setPixmap(pix)

    def close_detection(self):
        self.det_thread.stop()
        self.close()

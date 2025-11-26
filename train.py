from PySide6.QtWidgets import (
    QDialog, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QProgressBar, QGroupBox, QGridLayout
)
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtCore import Qt, QThread, Signal
import cv2
import numpy as np
import os
from PIL import Image

class TrainThread(QThread):
    update_image = Signal(QPixmap)
    finished = Signal(str)
    
    def __init__(self, data_dir="data"):
        super().__init__()
        self.data_dir = data_dir
        self.faces = []
        self.ids = []
        self.index = 0
        self.image_paths = [os.path.join(self.data_dir, f) for f in os.listdir(self.data_dir)]

    def run(self):
        if not self.image_paths:
            self.finished.emit("No images found in 'data' folder!")
            return

        for path in self.image_paths:
            try:
                img = Image.open(path).convert("L")
                img_np = np.array(img, "uint8")
                student_id = int(os.path.split(path)[1].split(".")[1])
                self.faces.append(img_np)
                self.ids.append(student_id)

                img_resized = img.resize((300, 300))
                qt_image = QPixmap.fromImage(QPixmap(img_resized))
                self.update_image.emit(qt_image)
                self.msleep(50)
            except Exception:
                continue

        try:
            clf = cv2.face.LBPHFaceRecognizer_create()
            clf.train(self.faces, np.array(self.ids))
            clf.write("classifier.xml")
            self.finished.emit("Training datasets completed!!")
        except Exception as e:
            self.finished.emit(f"Training failed: {e}")


class Train(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Train Data Set")
        self.setMinimumSize(900, 600)
        self.setStyleSheet("background-color: #f9f9f9; color: #333333;")
        self.font = QFont("Segoe UI", 10)
        self.thread = None
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout()
        self.setLayout(main_layout)

        # === Left Panel: Controls ===
        left_layout = QVBoxLayout()
        main_layout.addLayout(left_layout, 40)

        control_group = QGroupBox("Training Controls")
        control_group.setFont(QFont("Segoe UI", 12, QFont.Bold))
        control_group.setStyleSheet("""
            QGroupBox { border: 2px solid #cccccc; border-radius: 10px; padding: 15px; }
        """)
        control_layout = QVBoxLayout()
        control_group.setLayout(control_layout)
        left_layout.addWidget(control_group)

        self.train_btn = QPushButton("Start Training")
        self.train_btn.setFont(QFont("Segoe UI", 14, QFont.Bold))
        self.train_btn.setCursor(Qt.PointingHandCursor)
        self.train_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196f3;
                color: white;
                border-radius: 10px;
                height: 45px;
            }
            QPushButton:hover { background-color: #1976d2; }
            QPushButton:pressed { background-color: #1565c0; }
        """)
        control_layout.addWidget(self.train_btn)
        self.train_btn.clicked.connect(self.start_training)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid #cccccc;
                border-radius: 10px;
                text-align: center;
                height: 25px;
            }
            QProgressBar::chunk {
                background-color: #64b5f6;
                border-radius: 10px;
            }
        """)
        control_layout.addWidget(self.progress_bar)

        # Status label
        self.status_label = QLabel("Status: Idle")
        self.status_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self.status_label.setAlignment(Qt.AlignCenter)
        control_layout.addWidget(self.status_label)

        # === Right Panel: Preview ===
        right_layout = QVBoxLayout()
        main_layout.addLayout(right_layout, 60)

        self.preview_label = QLabel()
        self.preview_label.setFixedSize(450, 450)
        self.preview_label.setStyleSheet("background-color: black; border-radius: 10px;")
        right_layout.addWidget(self.preview_label, alignment=Qt.AlignCenter)

        self.info_label = QLabel("Preview of images being trained")
        self.info_label.setFont(QFont("Segoe UI", 10))
        self.info_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.info_label)

    def start_training(self):
        if not os.path.exists("data") or not os.listdir("data"):
            QMessageBox.warning(self, "Error", "No data found in 'data' folder!")
            return

        self.thread = TrainThread()
        self.thread.update_image.connect(self.update_preview)
        self.thread.finished.connect(self.training_finished)
        self.thread.start()
        self.status_label.setText("Status: Training in progress...")

    def update_preview(self, pixmap):
        self.preview_label.setPixmap(pixmap.scaled(self.preview_label.size(), Qt.KeepAspectRatio))
        if self.thread.image_paths:
            value = self.thread.index / len(self.thread.image_paths) * 100
            self.progress_bar.setValue(int(value))
            self.thread.index += 1

    def training_finished(self, msg):
        self.progress_bar.setValue(100)
        self.status_label.setText("Status: Idle")
        QMessageBox.information(self, "Result", msg)
        self.preview_label.clear()
        self.thread = None


if __name__ == "__main__":
    from PySide6.QtWidgets import QApplication
    import sys
    app = QApplication(sys.argv)
    window = Train()
    window.show()
    sys.exit(app.exec())

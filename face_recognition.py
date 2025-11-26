from PySide6.QtWidgets import (
    QDialog, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QGroupBox, QGridLayout, QMessageBox
)
from PySide6.QtGui import QPixmap, QImage, QFont
from PySide6.QtCore import Qt, QThread, Signal
import cv2
import numpy as np
import mysql.connector
import os

class FaceRecognitionThread(QThread):
    update_frame = Signal(QImage)
    finished = Signal(str)

    def __init__(self):
        super().__init__()
        self.running = True

    def run(self):
        face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
        clf = cv2.face.LBPHFaceRecognizer_create()
        if not os.path.exists("classifier.xml"):
            self.finished.emit("Classifier file not found! Train the model first.")
            return
        clf.read("classifier.xml")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.finished.emit("Could not access camera!")
            return

        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 10)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

                id_, predict = clf.predict(gray[y:y+h, x:x+w])
                confidence = int((100 * (1 - predict / 300)))

                try:
                    conn = mysql.connector.connect(
                        host="localhost",
                        user="root",
                        password="222hassan$W",
                        database="campusx"
                    )
                    cursor = conn.cursor()
                    cursor.execute(f"SELECT Name, Roll, Dep FROM student WHERE student_id={id_}")
                    result = cursor.fetchone()
                    conn.close()
                    if result:
                        n, r, d = result
                    else:
                        n, r, d = "Unknown", "Unknown", "Unknown"
                except:
                    n, r, d = "Unknown", "Unknown", "Unknown"

                if confidence > 77:
                    cv2.putText(frame, f"Roll: {r}", (x, y - 55), cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 255, 255), 3)
                    cv2.putText(frame, f"Name: {n}", (x, y - 30), cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 255, 255), 3)
                    cv2.putText(frame, f"Dept: {d}", (x, y - 5), cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 255, 255), 3)
                else:
                    cv2.putText(frame, "Unknown Face", (x, y - 5), cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 255, 255), 3)

            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.update_frame.emit(qt_image)

        cap.release()
        self.finished.emit("Stopped")

    def stop(self):
        self.running = False
        self.wait()


class FR(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Face Recognition")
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
        main_layout.addLayout(left_layout, 35)

        control_group = QGroupBox("Recognition Controls")
        control_group.setFont(QFont("Segoe UI", 12, QFont.Bold))
        control_group.setStyleSheet("""
            QGroupBox { border: 2px solid #cccccc; border-radius: 10px; padding: 15px; }
        """)
        control_layout = QVBoxLayout()
        control_group.setLayout(control_layout)
        left_layout.addWidget(control_group)

        self.start_btn = QPushButton("Start Recognition")
        self.start_btn.setFont(QFont("Segoe UI", 14, QFont.Bold))
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196f3;
                color: white;
                border-radius: 10px;
                height: 45px;
            }
            QPushButton:hover { background-color: #1976d2; }
            QPushButton:pressed { background-color: #1565c0; }
        """)
        self.start_btn.clicked.connect(self.start_recognition)
        control_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop Recognition")
        self.stop_btn.setFont(QFont("Segoe UI", 14, QFont.Bold))
        self.stop_btn.setCursor(Qt.PointingHandCursor)
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                border-radius: 10px;
                height: 45px;
            }
            QPushButton:hover { background-color: #d32f2f; }
            QPushButton:pressed { background-color: #b71c1c; }
        """)
        self.stop_btn.clicked.connect(self.stop_recognition)
        control_layout.addWidget(self.stop_btn)

        self.status_label = QLabel("Status: Idle")
        self.status_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self.status_label.setAlignment(Qt.AlignCenter)
        control_layout.addWidget(self.status_label)

        # === Right Panel: Camera Preview ===
        right_layout = QVBoxLayout()
        main_layout.addLayout(right_layout, 65)

        self.camera_label = QLabel()
        self.camera_label.setFixedSize(640, 480)
        self.camera_label.setStyleSheet("background-color: black; border-radius: 10px;")
        right_layout.addWidget(self.camera_label, alignment=Qt.AlignCenter)

    def start_recognition(self):
        if self.thread is None:
            self.thread = FaceRecognitionThread()
            self.thread.update_frame.connect(self.update_frame)
            self.thread.finished.connect(self.recognition_stopped)
            self.thread.start()
            self.status_label.setText("Status: Running...")

    def stop_recognition(self):
        if self.thread:
            self.thread.stop()

    def update_frame(self, image):
        self.camera_label.setPixmap(QPixmap.fromImage(image).scaled(
            self.camera_label.size(), Qt.KeepAspectRatio
        ))

    def recognition_stopped(self, msg):
        QMessageBox.information(self, "Info", msg)
        self.thread = None
        self.status_label.setText("Status: Idle")
        self.camera_label.clear()


if __name__ == "__main__":
    from PySide6.QtWidgets import QApplication
    import sys
    app = QApplication(sys.argv)
    window = FR()
    window.show()
    sys.exit(app.exec())

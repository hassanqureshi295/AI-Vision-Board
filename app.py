from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QGridLayout, QFrame
)
from PySide6.QtGui import QFont, QCursor
from PySide6.QtCore import Qt
import sys
import os

# Import your modules
from student import Student
from train import Train
from face_recognition import FR
from chatbot import ChatBot
from gestures import HandGestureApp
from voice_chat import VoiceChatBot
from object_detection import ObjectDetectionWindow

class FaceRecognitionSystem(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Vision Dashboard")
        self.setGeometry(100, 50, 1400, 750)
        self.setStyleSheet("background-color: #f5f5f5;")

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        self.main_layout = QVBoxLayout()
        central_widget.setLayout(self.main_layout)

        self.setup_header()
        self.setup_dashboard()
        self.setup_exit_button()

    # ===== HEADER =====
    def setup_header(self):
        header = QLabel("AI Vision Dashboard")
        header.setFont(QFont("Segoe UI", 24, QFont.Bold))
        header.setAlignment(Qt.AlignCenter)
        header.setStyleSheet("color: #1976d2; margin-bottom: 20px;")
        self.main_layout.addWidget(header)

    # ===== DASHBOARD BUTTONS =====
    def setup_dashboard(self):
        grid_layout = QGridLayout()
        grid_layout.setSpacing(30)
        grid_layout.setContentsMargins(40, 20, 40, 20)

        card_info = [
            ("Student Details", self.student_details),
            ("Face Detector", self.fr),
            ("Object Detection", self.object_detection),
            ("Hand Gestures", self.hand_gestures),
            ("Train Data", self.train_data),
            ("Open Images", self.open_img),
            ("Chatbot", self.CB),
            ("Voice Chat", self.voice_chat)
        ]

        row, col = 0, 0
        for text, func in card_info:
            btn = QPushButton(text)
            btn.setCursor(QCursor(Qt.PointingHandCursor))
            btn.setFont(QFont("Segoe UI", 14, QFont.Bold))
            btn.setFixedSize(300, 140)
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #ffffff;
                    border-radius: 20px;
                    color: #444444;
                    border: 2px solid #e0e0e0;
                    box-shadow: 2px 2px 8px rgba(0,0,0,0.1);
                }
                QPushButton:hover {
                    background-color: #e3f2fd;
                    border: 2px solid #42a5f5;
                    color: #1e88e5;
                }
                QPushButton:pressed {
                    background-color: #bbdefb;
                    border: 2px solid #1976d2;
                    color: #0d47a1;
                }
            """)
            btn.clicked.connect(func)
            grid_layout.addWidget(btn, row, col)
            col += 1
            if col > 3:
                col = 0
                row += 1

        self.main_layout.addLayout(grid_layout)

    # ===== EXIT BUTTON =====
    def setup_exit_button(self):
        exit_btn = QPushButton("Exit")
        exit_btn.setCursor(QCursor(Qt.PointingHandCursor))
        exit_btn.setFont(QFont("Segoe UI", 12, QFont.Bold))
        exit_btn.setFixedSize(120, 50)
        exit_btn.setStyleSheet("""
            QPushButton {
                background-color: #d32f2f;
                color: white;
                border-radius: 25px;
            }
            QPushButton:hover { background-color: #b71c1c; }
            QPushButton:pressed { background-color: #f44336; }
        """)
        exit_btn.clicked.connect(self.close)

        # Place the button on the top-right corner
        exit_layout = QHBoxLayout()
        exit_layout.addStretch()
        exit_layout.addWidget(exit_btn)
        self.main_layout.insertLayout(0, exit_layout)

    # ===== BUTTON FUNCTIONS =====
    def open_img(self):
        os.startfile("data")

    def student_details(self):
        self.student_window = Student()
        self.student_window.show()

    def train_data(self):
        self.train_window = Train()
        self.train_window.show()

    def fr(self):
        self.fr_window = FR()
        self.fr_window.show()

    def CB(self):
        self.cb_window = ChatBot()
        self.cb_window.show()

    def hand_gestures(self):
        cfg_path = "models/hand/yolov3-hand.cfg"
        weights_path = "models/hand/yolov3-hand.weights"
        self.hg_window = HandGestureApp(cfg_path, weights_path)
        self.hg_window.show()

    def voice_chat(self):
        self.vc_window = VoiceChatBot()
        self.vc_window.show()

    def object_detection(self):
        self.od_window = ObjectDetectionWindow()
        self.od_window.show()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FaceRecognitionSystem()
    window.show()
    sys.exit(app.exec())

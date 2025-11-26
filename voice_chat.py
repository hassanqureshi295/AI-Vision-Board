from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTextEdit
)
from PySide6.QtGui import QFont
from PySide6.QtCore import Qt, QThread, Signal
import speech_recognition as sr
import pyttsx3
import sys

# === Thread for voice recognition ===
class ListenThread(QThread):
    recognized = Signal(str)
    error = Signal(str)

    def run(self):
        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            try:
                audio_data = recognizer.listen(source, timeout=5, phrase_time_limit=10)
                text = recognizer.recognize_google(audio_data)
                self.recognized.emit(text)
            except Exception as e:
                self.error.emit(str(e))

# === Main Voice Chat GUI with predefined responses ===
class VoiceChatBot(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Voice ChatBot")
        self.setMinimumSize(600, 700)
        self.setStyleSheet("background-color: #f5f5f5; color: #333;")
        self.font = QFont("Segoe UI", 10)
        self.voice_thread = None
        self.engine = pyttsx3.init()
        self.commands = {
            "who are you": "I am your friendly assistant.",
            "what is your name": "I am called VoiceBot.",
            "hello": "Hello! How are you?",
            "how are you": "I'm just a program, but I'm doing great!",
            "goodbye": "Goodbye! Have a nice day!"
        }
        self.init_ui()

    def init_ui(self):
        main_layout = QVBoxLayout()
        self.setLayout(main_layout)

        # Title
        title = QLabel("Voice ChatBot")
        title.setFont(QFont("Segoe UI", 20, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("background-color: #87cefa; color: #fff; border-radius: 10px;")
        title.setFixedHeight(60)
        main_layout.addWidget(title)

        # Chat display
        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        self.chat_display.setStyleSheet("""
            QTextEdit {
                background-color: white;
                border-radius: 10px;
                padding: 10px;
                font-size: 12pt;
            }
        """)
        main_layout.addWidget(self.chat_display, stretch=1)

        # Buttons
        btn_layout = QHBoxLayout()
        self.listen_btn = QPushButton("🎤 Speak")
        self.listen_btn.setFont(QFont("Segoe UI", 12, QFont.Bold))
        self.listen_btn.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                border-radius: 8px;
                height: 40px;
            }
            QPushButton:hover { background-color: #43a047; }
            QPushButton:pressed { background-color: #388e3c; }
        """)
        self.listen_btn.clicked.connect(self.listen_to_user)

        self.clear_btn = QPushButton("Clear Chat")
        self.clear_btn.setFont(QFont("Segoe UI", 12))
        self.clear_btn.clicked.connect(lambda: self.chat_display.clear())

        btn_layout.addWidget(self.listen_btn)
        btn_layout.addWidget(self.clear_btn)
        main_layout.addLayout(btn_layout)

    # === Listen to user ===
    def listen_to_user(self):
        self.listen_btn.setEnabled(False)
        self.chat_display.append("<i>Listening...</i>")
        self.voice_thread = ListenThread()
        self.voice_thread.recognized.connect(self.process_command)
        self.voice_thread.error.connect(self.recognition_error)
        self.voice_thread.start()

    # === Process recognized speech with predefined commands ===
    def process_command(self, text):
        self.chat_display.append(f"<b>You:</b> {text}")
        text_lower = text.lower()
        response = "Sorry, I didn't understand that."
        for cmd, reply in self.commands.items():
            if cmd in text_lower:
                response = reply
                break
        self.chat_display.append(f"<b>Bot:</b> {response}")
        self.engine.say(response)
        self.engine.runAndWait()
        self.listen_btn.setEnabled(True)

    # === Handle recognition error ===
    def recognition_error(self, error):
        self.chat_display.append(f"<i>Recognition Error:</i> {error}")
        self.listen_btn.setEnabled(True)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VoiceChatBot()
    window.show()
    sys.exit(app.exec())

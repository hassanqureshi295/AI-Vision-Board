from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QLabel, QMessageBox, QScrollArea, QFrame
)
from PySide6.QtGui import QFont
from PySide6.QtCore import Qt, QThread, Signal
import sys
import os
from perplexity import Perplexity  # Make sure SDK is installed

# === Thread class for handling Perplexity API requests ===
class ChatThread(QThread):
    finished = Signal(str)
    error = Signal(str)

    def __init__(self, prompt):
        super().__init__()
        self.prompt = prompt

    def run(self):
        try:
            # Initialize Perplexity client
            api_key = os.getenv("PERPLEXITY_API_KEY") or "YOUR_API_KEY_HERE"
            client = Perplexity(api_key=api_key)

            # Call the chat completion API
            response = client.chat.completions.create(
                model="sonar-pro",
                messages=[{"role": "user", "content": self.prompt}],
                max_tokens=500,
                temperature=0.7,
            )

            # Safely extract the response text
            if hasattr(response, "choices") and len(response.choices) > 0:
                answer = response.choices[0].message.content
            elif hasattr(response, "text"):
                answer = response.text
            else:
                answer = str(response)

            self.finished.emit(answer)

        except Exception as e:
            self.error.emit(str(e))


# === Custom Chat Bubble ===
class ChatBubble(QLabel):
    def __init__(self, text, is_user=False):
        super().__init__(text)
        self.setWordWrap(True)
        self.setFont(QFont("Segoe UI", 11))
        self.setContentsMargins(10, 10, 10, 10)
        self.setMaximumWidth(500)
        self.setStyleSheet(self.get_style(is_user))
        self.setTextInteractionFlags(Qt.TextSelectableByMouse)

    def get_style(self, is_user):
        if is_user:
            return """
                QLabel {
                    background-color: #d1e7ff;
                    color: #000000;
                    border-radius: 15px;
                    padding: 10px;
                }
            """
        else:
            return """
                QLabel {
                    background-color: #f0f0f0;
                    color: #000000;
                    border-radius: 15px;
                    padding: 10px;
                }
            """


# === Main Chatbot GUI ===
class ChatBot(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI ChatBot (Perplexity)")
        self.setMinimumSize(700, 800)
        self.setStyleSheet("background-color: #ffffff; color: #000000;")
        self.chat_thread = None
        self.init_ui()

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(10)

        # Title
        title = QLabel("AI ChatBot")
        title.setFont(QFont("Segoe UI", 20, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #333333;")
        main_layout.addWidget(title)

        # Scroll area for chat
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setStyleSheet("background-color: #f9f9f9; border-radius: 10px;")
        self.chat_container = QVBoxLayout()
        self.chat_container.setAlignment(Qt.AlignTop)
        self.chat_container.setSpacing(10)  # spacing between bubbles

        self.chat_widget = QFrame()
        self.chat_widget.setLayout(self.chat_container)
        self.scroll_area.setWidget(self.chat_widget)
        main_layout.addWidget(self.scroll_area, stretch=1)

        # Input area
        input_layout = QHBoxLayout()
        self.user_input = QLineEdit()
        self.user_input.setPlaceholderText("Type your message here...")
        self.user_input.setFont(QFont("Segoe UI", 12))
        self.user_input.setStyleSheet("""
            QLineEdit {
                border-radius: 15px;
                padding: 10px;
                background-color: #ffffff;
                color: #000000;
                border: 1px solid #cccccc;
            }
        """)
        self.user_input.returnPressed.connect(self.send_message)

        self.send_btn = QPushButton("Send")
        self.send_btn.setFont(QFont("Segoe UI", 12, QFont.Bold))
        self.send_btn.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                border-radius: 15px;
                padding: 10px 20px;
            }
            QPushButton:hover { background-color: #43a047; }
            QPushButton:pressed { background-color: #388e3c; }
        """)
        self.send_btn.clicked.connect(self.send_message)

        input_layout.addWidget(self.user_input, stretch=1)
        input_layout.addWidget(self.send_btn)
        main_layout.addLayout(input_layout)

    def send_message(self):
        user_text = self.user_input.text().strip()
        if not user_text:
            return

        # Add user bubble
        bubble = ChatBubble(user_text, is_user=True)
        self.chat_container.addWidget(bubble, alignment=Qt.AlignRight)
        self.user_input.clear()
        self.send_btn.setEnabled(False)
        self.scroll_to_bottom()

        # Start API thread
        self.chat_thread = ChatThread(user_text)
        self.chat_thread.finished.connect(self.display_response)
        self.chat_thread.error.connect(self.display_error)
        self.chat_thread.start()

    def display_response(self, text):
        bubble = ChatBubble(text, is_user=False)
        self.chat_container.addWidget(bubble, alignment=Qt.AlignLeft)
        self.send_btn.setEnabled(True)
        self.scroll_to_bottom()

    def display_error(self, error_msg):
        QMessageBox.warning(self, "Error", error_msg)
        self.send_btn.setEnabled(True)

    def scroll_to_bottom(self):
        self.scroll_area.verticalScrollBar().setValue(
            self.scroll_area.verticalScrollBar().maximum()
        )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ChatBot()
    window.show()
    sys.exit(app.exec())

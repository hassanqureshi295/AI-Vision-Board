from PySide6.QtWidgets import (
    QDialog, QLabel, QLineEdit, QPushButton, QComboBox,
    QGridLayout, QVBoxLayout, QHBoxLayout, QRadioButton,
    QTableWidget, QTableWidgetItem, QMessageBox, QGroupBox
)
from PySide6.QtGui import QFont, QPixmap, QImage
from PySide6.QtCore import Qt, QThread, Signal
import mysql.connector
import cv2
import os

# ================= Capture Thread =================
class CaptureThread(QThread):
    update_frame = Signal(QPixmap)
    finished = Signal(str)

    def __init__(self, student_id, face_cascade_path="haarcascade_frontalface_default.xml"):
        super().__init__()
        self.student_id = student_id
        self.face_cascade_path = face_cascade_path
        self.running = True

    def run(self):
        face_classifier = cv2.CascadeClassifier(self.face_cascade_path)
        if face_classifier.empty():
            self.finished.emit("Cascade file not loaded!")
            return

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.finished.emit("Cannot open camera")
            return

        img_id = 0
        os.makedirs("data", exist_ok=True)

        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_classifier.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                img_id += 1
                face = frame[y:y+h, x:x+w]
                face_resized = cv2.resize(face, (450, 450))
                face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
                filename_path = f"data/user.{self.student_id}.{img_id}.jpg"
                cv2.imwrite(filename_path, face_gray)

                # Convert to QPixmap
                rgb_image = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(qt_image)
                self.update_frame.emit(pixmap)

            if img_id >= 100:
                break

        cap.release()
        self.finished.emit("Dataset generation completed")

# ================= Student Dialog =================
class Student(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Student Details")
        self.setMinimumSize(1200, 700)
        self.setStyleSheet("background-color: #f9f9f9; color: #333333;")
        self.font = QFont("Segoe UI", 10)
        self.capture_thread = None
        self.init_ui()
        self.fetch_data()

    # ---------- UI Setup ----------
    def init_ui(self):
        main_layout = QHBoxLayout()
        self.setLayout(main_layout)

        # ===== Left: Student Form =====
        left_layout = QVBoxLayout()
        main_layout.addLayout(left_layout, 40)

        form_group = QGroupBox("Student Details")
        form_group.setFont(QFont("Segoe UI", 12, QFont.Bold))
        form_group.setStyleSheet("QGroupBox { border: 2px solid #cccccc; border-radius: 10px; padding: 10px; }")
        left_form = QGridLayout()
        form_group.setLayout(left_form)
        left_layout.addWidget(form_group)

        # Form Fields
        self.var_dep = QComboBox()
        self.var_dep.addItems(["Select Department", "CS", "EE", "BDA"])
        self.var_course = QComboBox()
        self.var_course.addItems(["Select Course", "CS", "EE", "BDA"])
        self.var_year = QComboBox()
        self.var_year.addItems(["Select Year", "2023", "2024", "2025"])
        self.var_sem = QComboBox()
        self.var_sem.addItems(["Select Semester", "1", "2", "3", "4", "5", "6"])

        self.var_id = QLineEdit()
        self.var_name = QLineEdit()
        self.var_div = QLineEdit()
        self.var_roll = QLineEdit()
        self.var_email = QLineEdit()
        self.var_phone = QLineEdit()

        self.radio_yes = QRadioButton("Take Photo Sample")
        self.radio_no = QRadioButton("No Photo Sample")
        self.radio_no.setChecked(True)

        labels = ["Department:", "Course:", "Year:", "Semester:", "Student ID:", "Name:",
                  "Division:", "Roll No:", "Email:", "Phone:"]
        widgets = [self.var_dep, self.var_course, self.var_year, self.var_sem,
                   self.var_id, self.var_name, self.var_div, self.var_roll, self.var_email, self.var_phone]

        for i, (label, widget) in enumerate(zip(labels, widgets)):
            left_form.addWidget(QLabel(label), i, 0)
            left_form.addWidget(widget, i, 1)

        left_form.addWidget(self.radio_yes, 10, 0)
        left_form.addWidget(self.radio_no, 10, 1)

        # Buttons
        btn_layout = QHBoxLayout()
        left_layout.addLayout(btn_layout)
        self.btn_save = QPushButton("Save")
        self.btn_update = QPushButton("Update")
        self.btn_delete = QPushButton("Delete")
        self.btn_reset = QPushButton("Reset")
        self.btn_take_photo = QPushButton("Take Photo Sample")
        for b in [self.btn_save, self.btn_update, self.btn_delete, self.btn_reset, self.btn_take_photo]:
            b.setFont(QFont("Segoe UI", 10, QFont.Bold))
            b.setStyleSheet("""
                QPushButton {
                    background-color: #2196f3;
                    color: white;
                    border-radius: 8px;
                    height: 35px;
                    padding: 5px 15px;
                }
                QPushButton:hover {
                    background-color: #1976d2;
                }
                QPushButton:pressed {
                    background-color: #1565c0;
                }
            """)
            btn_layout.addWidget(b)

        # Connect buttons
        self.btn_save.clicked.connect(self.add_data)
        self.btn_update.clicked.connect(self.update_data)
        self.btn_delete.clicked.connect(self.delete_data)
        self.btn_reset.clicked.connect(self.reset_data)
        self.btn_take_photo.clicked.connect(self.generate_dataset)

        # ===== Right: Table & Camera Preview =====
        right_layout = QVBoxLayout()
        main_layout.addLayout(right_layout, 60)

        # Table
        self.table = QTableWidget()
        self.table.setColumnCount(10)
        self.table.setHorizontalHeaderLabels(
            ["Dep", "Course", "Year", "Sem", "ID", "Name", "Div", "Roll", "Email", "Phone"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setStyleSheet("""
            QTableWidget {
                background-color: white;
                color: #333333;
                border: 1px solid #cccccc;
            }
            QHeaderView::section {
                background-color: #e3f2fd;
                border: 1px solid #cccccc;
                padding: 4px;
            }
        """)
        self.table.cellClicked.connect(self.load_from_table)
        right_layout.addWidget(self.table)

        # Camera Preview
        self.camera_label = QLabel()
        self.camera_label.setFixedSize(450, 450)
        self.camera_label.setStyleSheet("background-color: #000000; border-radius: 10px;")
        right_layout.addWidget(self.camera_label, alignment=Qt.AlignCenter)

    # ---------- Database Methods ----------
    def db_connection(self):
        return mysql.connector.connect(
            host="localhost",
            user="root",
            password="222hassan$W",
            database="campusx"
        )

    def add_data(self):
        if not self.var_dep.currentText() or not self.var_name.text() or not self.var_roll.text():
            QMessageBox.warning(self, "Error", "All fields are required!")
            return
        try:
            conn = self.db_connection()
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO student VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (
                    self.var_dep.currentText(),
                    self.var_course.currentText(),
                    self.var_year.currentText(),
                    self.var_sem.currentText(),
                    self.var_id.text(),
                    self.var_name.text(),
                    self.var_div.text(),
                    self.var_roll.text(),
                    self.var_email.text(),
                    self.var_phone.text()
                )
            )
            conn.commit()
            conn.close()
            self.fetch_data()
            QMessageBox.information(self, "Success", "Student added successfully")
        except Exception as e:
            QMessageBox.warning(self, "Error", str(e))

    def fetch_data(self):
        try:
            conn = self.db_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM student")
            rows = cursor.fetchall()
            self.table.setRowCount(0)
            for row_data in rows:
                row = self.table.rowCount()
                self.table.insertRow(row)
                for col, val in enumerate(row_data):
                    self.table.setItem(row, col, QTableWidgetItem(str(val)))
            conn.close()
        except Exception as e:
            QMessageBox.warning(self, "Error", str(e))

    def load_from_table(self, row, col):
        self.var_dep.setCurrentText(self.table.item(row, 0).text())
        self.var_course.setCurrentText(self.table.item(row, 1).text())
        self.var_year.setCurrentText(self.table.item(row, 2).text())
        self.var_sem.setCurrentText(self.table.item(row, 3).text())
        self.var_id.setText(self.table.item(row, 4).text())
        self.var_name.setText(self.table.item(row, 5).text())
        self.var_div.setText(self.table.item(row, 6).text())
        self.var_roll.setText(self.table.item(row, 7).text())
        self.var_email.setText(self.table.item(row, 8).text())
        self.var_phone.setText(self.table.item(row, 9).text())

    def update_data(self):
        try:
            conn = self.db_connection()
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE student SET Dep=%s, course=%s, Year=%s, Semester=%s, Name=%s, Division=%s, Roll=%s, Email=%s, Phone=%s WHERE student_id=%s",
                (
                    self.var_dep.currentText(),
                    self.var_course.currentText(),
                    self.var_year.currentText(),
                    self.var_sem.currentText(),
                    self.var_name.text(),
                    self.var_div.text(),
                    self.var_roll.text(),
                    self.var_email.text(),
                    self.var_phone.text(),
                    self.var_id.text()
                )
            )
            conn.commit()
            conn.close()
            self.fetch_data()
            QMessageBox.information(self, "Success", "Updated successfully")
        except Exception as e:
            QMessageBox.warning(self, "Error", str(e))

    def delete_data(self):
        try:
            conn = self.db_connection()
            cursor = conn.cursor()
            cursor.execute("DELETE FROM student WHERE student_id=%s", (self.var_id.text(),))
            conn.commit()
            conn.close()
            self.fetch_data()
            QMessageBox.information(self, "Success", "Deleted successfully")
        except Exception as e:
            QMessageBox.warning(self, "Error", str(e))

    def reset_data(self):
        self.var_dep.setCurrentIndex(0)
        self.var_course.setCurrentIndex(0)
        self.var_year.setCurrentIndex(0)
        self.var_sem.setCurrentIndex(0)
        self.var_id.clear()
        self.var_name.clear()
        self.var_div.clear()
        self.var_roll.clear()
        self.var_email.clear()
        self.var_phone.clear()
        self.radio_no.setChecked(True)
        self.camera_label.clear()

    # ---------- Dataset Generation ----------
    def generate_dataset(self):
        if not self.var_id.text():
            QMessageBox.warning(self, "Error", "Student ID required!")
            return

        self.capture_thread = CaptureThread(student_id=self.var_id.text())
        self.capture_thread.update_frame.connect(self.update_camera_label)
        self.capture_thread.finished.connect(lambda msg: QMessageBox.information(self, "Info", msg))
        self.capture_thread.start()

    def update_camera_label(self, pixmap):
        self.camera_label.setPixmap(pixmap.scaled(self.camera_label.size(), Qt.KeepAspectRatio))


if __name__ == "__main__":
    from PySide6.QtWidgets import QApplication
    import sys

    app = QApplication(sys.argv)
    window = Student()
    window.show()
    sys.exit(app.exec())

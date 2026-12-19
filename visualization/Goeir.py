from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QGridLayout, QLabel, QMainWindow, QPushButton, QVBoxLayout, QWidget


class Goeir(QMainWindow):
    '''
        Goeir is a Goeir gui, created using the pyside6 Qtwidgets.
    '''
    def __init__(self):
        super().__init__()

        self._init_screen()
        self._init_widgets()
        self._structure_widgets()

        self.prediction_labels = {}
        self.name = "goeir"

        stylesheet = Path(__file__).with_name("goeir.qss")
        self.setStyleSheet(stylesheet.read_text(encoding="utf-8"))

    def get_name(self) -> str:
        return self.name

    def _init_screen(self) -> None:
        self.setWindowTitle("Land & Sea Classifier")
        self.resize(1100, 700)
        self.setMinimumSize(800, 500)

    def _init_widgets(self) -> None:
        self.central = QWidget()
        self.central.setObjectName("central")
        self.setCentralWidget(self.central)
        self.grid = QGridLayout(self.central)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setObjectName("refreshButton")

        self.image1 = QLabel()
        self.image2 = QLabel()
        self.image1_label = QLabel()
        self.image2_label = QLabel()

    def _structure_widgets(self) -> None:
        self.grid.setContentsMargins(20, 20, 20, 20)
        self.grid.setSpacing(12)
        self.grid.setRowStretch(1, 1)
        self.grid.setRowStretch(2, 1)
        self.grid.addWidget(self.refresh_button, 0, 0, Qt.AlignmentFlag.AlignLeft)

        image_pairs = ((self.image1, self.image1_label), (self.image2, self.image2_label))
        for row, (image, actual_label) in enumerate(image_pairs, start=1):
            image.setFixedSize(304, 166)
            image.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom)
            actual_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            image_layout = QVBoxLayout()
            image_layout.setSpacing(3)
            image_layout.addWidget(image, 0, Qt.AlignmentFlag.AlignHCenter)
            image_layout.addWidget(actual_label, 0, Qt.AlignmentFlag.AlignHCenter)
            image_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
            self.grid.addLayout(image_layout, row, 0)

    def start(self, callback=None) -> None:
        self.refresh_button.clicked.connect(callback)

    def update_widgets(self, images: tuple[tuple[Path, int]], predictions: dict, classifications: tuple) -> None:
        self._handle_images(images)

        self.image1_label.setText(f"Actual: {classifications[0]}")
        self.image2_label.setText(f"Actual: {classifications[1]}")

        for model_name, model_predictions in predictions.items():
            if model_name not in self.prediction_labels:
                self._init_prediction_column(model_name)

            for label, prediction, actual in zip(
                self.prediction_labels[model_name], model_predictions, classifications
            ):
                self._set_prediction(label, prediction, actual)

    def _set_prediction(self, label, prediction, actual):
        correct = prediction == actual
        symbol = "✓" if correct else "✕"
        result = "correct" if correct else "incorrect"
        label.setText(f"{symbol}  {prediction}")

        if label.property("result") != result:
            label.setProperty("result", result)
            # Reapply the QSS rules when the result changes.
            label.style().unpolish(label)
            label.style().polish(label)
            label.update()

    def _handle_images(self, images):
        for image_label, (path, _) in zip((self.image1, self.image2), images):
            pixmap = QPixmap(str(path))
            image_label.setPixmap(
                pixmap.scaled(
                    image_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def _init_prediction_column(self, model_name):
        column = len(self.prediction_labels) + 1
        heading = QLabel(model_name)
        heading.setProperty("role", "modelHeading")
        heading.setWordWrap(True)
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.grid.addWidget(heading, 0, column)
        self.grid.setColumnStretch(column, 1)

        first_prediction = QLabel()
        second_prediction = QLabel()
        first_prediction.setAlignment(Qt.AlignmentFlag.AlignCenter)
        second_prediction.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.grid.addWidget(first_prediction, 1, column, Qt.AlignmentFlag.AlignCenter)
        self.grid.addWidget(second_prediction, 2, column, Qt.AlignmentFlag.AlignCenter)
        self.prediction_labels[model_name] = (first_prediction, second_prediction)

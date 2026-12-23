from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QShortcut
from .widgets import ImageView


def zoom_controls(view, parent=None, fullscreen=None):
    row = QHBoxLayout(); row.setSpacing(6)
    controls = []
    for text, callback in [("−", view.zoom_out), ("+", view.zoom_in), ("Вписать", view.reset_zoom)]:
        button = QPushButton(text, parent); button.clicked.connect(callback)
        row.addWidget(button); controls.append(button)
    scale = QLabel("—", parent); scale.setMinimumWidth(48)
    view.scale_changed.connect(lambda value: scale.setText(f"{value}%"))
    row.addWidget(scale); row.addStretch()
    if fullscreen is not None:
        button = QPushButton("На весь экран", parent); button.clicked.connect(fullscreen)
        row.addWidget(button); controls.append(button)
    return row, controls


class FullscreenViewer(QDialog):
    def __init__(self, pixmap, title, parent=None):
        super().__init__(parent)
        self.setWindowTitle("LungScope — просмотр результата")
        self.setMinimumSize(640, 480)
        self.setStyleSheet("QDialog { background: #10232f; } QLabel { color: #c4d6df; }")
        layout = QVBoxLayout(self); layout.setContentsMargins(20, 16, 20, 16)
        heading = QHBoxLayout(); name = QLabel(title); name.setWordWrap(True)
        heading.addWidget(name, 1)
        close = QPushButton("Вернуться · Esc"); close.clicked.connect(self.reject)
        heading.addWidget(close); layout.addLayout(heading)
        self.view = ImageView("Результат обработки")
        controls, _ = zoom_controls(self.view, self)
        layout.addLayout(controls)
        layout.addWidget(self.view, 1)
        layout.addWidget(QLabel("Колесо — масштаб · левая кнопка — перемещение · 0 — вписать"))
        self.view.set_image(pixmap)
        self.view.double_clicked.connect(self.reject)
        self._shortcuts = []
        for key, action in [("+", self.view.zoom_in), ("=", self.view.zoom_in), ("-", self.view.zoom_out), ("0", self.view.reset_zoom), ("F11", self.reject)]:
            self._shortcuts.append(QShortcut(QKeySequence(key), self, action))

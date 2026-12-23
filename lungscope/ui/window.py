import logging
from pathlib import Path
from datetime import datetime
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (QMainWindow, QWidget, QFrame, QLabel, QPushButton, QComboBox,
    QVBoxLayout, QHBoxLayout, QBoxLayout, QScrollArea, QFileDialog, QProgressBar, QMessageBox, QLayout, QSizePolicy)
from lungscope.config import CLASS_NAMES, CLASS_CODES, COVID_CLASS
from lungscope.inference.processing import read_image
from .widgets import ImageView
from .viewer import FullscreenViewer, zoom_controls


class AnalysisThread(QThread):
    result_ready = pyqtSignal(object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, path, device, engine, snapshot):
        super().__init__()
        self.path = path
        self.device = device
        self.engine = engine
        self.snapshot = snapshot

    def run(self):
        """Выполнить один запрос и передать ответ или причину отказа."""
        try:
            from lungscope.inference.engine import Engine
            if self.engine is None:
                self.engine = Engine(self.device)
            result = self.engine.analyze(
                self.path, self.progress.emit, snapshot=self.snapshot)
            logging.info("Analysis completed: class=%s device=%s seconds=%.3f",
                         result.class_index, result.device, result.elapsed)
            self.result_ready.emit(result)
        except Exception as error:
            logging.exception("Analysis failed")
            self.failed.emit(str(error))


def label(text, name=None, wrap=False):
    item = QLabel(text)
    if name: item.setObjectName(name)
    item.setWordWrap(wrap)
    return item


def card():
    widget = QFrame(); widget.setObjectName("card")
    layout = QVBoxLayout(widget); layout.setContentsMargins(20, 18, 20, 18); layout.setSpacing(12)
    return widget, layout


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.snapshot = None
        self.path = None; self.result = None; self.engine = None; self.worker = None; self.engine_device = None
        self.setWindowTitle("LungScope — анализ рентгеновских снимков")
        self.resize(1280, 850); self.setMinimumSize(680, 620); self.setAcceptDrops(True)
        shell = QWidget(); shell.setObjectName("shell"); self.setCentralWidget(shell)
        outer = QHBoxLayout(shell); outer.setContentsMargins(20, 20, 20, 20); outer.setSpacing(24)
        self.sidebar = QFrame(); self.sidebar.setObjectName("sidebar"); self.sidebar.setFixedWidth(212)
        side = QVBoxLayout(self.sidebar); side.setContentsMargins(22, 28, 22, 24); side.setSpacing(18)
        side.addWidget(label("LungScope", "brand")); side.addWidget(label("Исследование снимков", wrap=True))
        side.addSpacing(24); side.addWidget(label("01   Анализ снимка", "nav")); side.addStretch()
        side.addWidget(label("ЛОКАЛЬНАЯ ОБРАБОТКА")); side.addWidget(label("Изображения остаются\nна вашем компьютере.", wrap=True))
        side.addSpacing(12); side.addWidget(label("Нейросетевой анализ\nВерсия 1.2", wrap=True)); outer.addWidget(self.sidebar)
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        content = QWidget(); content.setObjectName("shell"); content.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout = QVBoxLayout(content); layout.setSizeConstraint(QLayout.SetNoConstraint); layout.setContentsMargins(0, 8, 0, 8); layout.setSpacing(18)
        scroll.setWidget(content); self.scroll = scroll; outer.addWidget(scroll, 1)
        layout.addWidget(label("РАБОЧЕЕ ПРОСТРАНСТВО / РЕНТГЕНОГРАФИЯ", "eyebrow"))
        heading = QHBoxLayout(); heading.addWidget(label("Анализ снимка", "title")); heading.addStretch()
        self.help_button = QPushButton("Справка · F1")
        self.help_button.setShortcut(Qt.Key_F1)
        self.help_button.clicked.connect(self.show_help)
        heading.addWidget(self.help_button)
        self.badge = label("Готов к работе", "badge"); heading.addWidget(self.badge); layout.addLayout(heading)
        layout.addWidget(label("Загрузите снимок грудной клетки и запустите исследовательскую модель.", "muted", True))
        toolbar, tools = card(); actions = QHBoxLayout(); actions.setSpacing(10)
        self.upload = QPushButton("＋  Открыть снимок"); self.upload.clicked.connect(self.choose_image)
        self.run_button = QPushButton("Анализировать  →"); self.run_button.setObjectName("primary"); self.run_button.setEnabled(False); self.run_button.clicked.connect(self.analyze)
        self.device = QComboBox(); self.device.addItem("Авто", "auto"); self.device.addItem("CPU", "cpu"); self.device.addItem("CUDA", "cuda"); self.device.setToolTip("Устройство вычислений")
        actions.addWidget(self.upload); actions.addWidget(self.run_button); actions.addStretch(); actions.addWidget(self.device); tools.addLayout(actions)
        self.filename = label("PNG, JPEG, BMP · можно перетащить файл в окно", "muted", True); tools.addWidget(self.filename)
        self.progress = QProgressBar(); self.progress.setRange(0, 0); self.progress.setTextVisible(False); self.progress.hide(); tools.addWidget(self.progress); layout.addWidget(toolbar)
        self.panels = QBoxLayout(QBoxLayout.LeftToRight); self.panels.setSpacing(16)
        self.source_view = ImageView("Откройте рентгеновский снимок")
        self.output_view = ImageView("Здесь появится результат обработки")
        self.output_view.setToolTip("Колесо — масштаб · перетаскивание — перемещение · двойной щелчок — полный экран")
        self.output_view.double_clicked.connect(self.open_fullscreen)
        for title, subtitle, view in [("Исходный снимок", "Оригинальное изображение", self.source_view), ("Карта сегментации", "Контуры лёгких и выделенные области", self.output_view)]:
            panel, box = card(); box.addWidget(label(title, "cardTitle")); box.addWidget(label(subtitle, "muted", True))
            if view is self.output_view:
                row, self.viewer_controls = zoom_controls(view, fullscreen=self.open_fullscreen)
                box.addLayout(row)
                self.set_viewer_enabled(False)
            box.addWidget(view, 1); self.panels.addWidget(panel, 1)
        layout.addLayout(self.panels)
        result_panel, box = card()
        header = QHBoxLayout(); header.addWidget(label("Результат модели", "cardTitle")); header.addStretch()
        self.export_button = QPushButton("Сохранить результат"); self.export_button.setEnabled(False); self.export_button.clicked.connect(self.export_result); header.addWidget(self.export_button); box.addLayout(header)
        self.result_title = label("Снимок ещё не обработан", "resultTitle", True); box.addWidget(self.result_title)
        self.result_meta = label("После анализа здесь появятся класс, время обработки и вычислительное устройство.", "muted", True); box.addWidget(self.result_meta)
        self.area_label = label("", "metric", True); box.addWidget(self.area_label)
        self.legend = label("● Зелёный / жёлтый — контур лёгких     ● Красный — предполагаемая область поражения", "muted", True); box.addWidget(self.legend)
        layout.addWidget(result_panel)
        self.status = label("Выберите изображение, чтобы начать.", "muted", True); layout.addWidget(self.status)
        layout.addWidget(label("Учебный исследовательский инструмент. Результат модели не заменяет заключение врача.", "muted", True)); layout.addStretch()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "panels"):
            self.sidebar.setVisible(self.width() >= 1120)
            self.panels.setDirection(QBoxLayout.TopToBottom if self.width() < 900 else QBoxLayout.LeftToRight)

    def show_help(self):
        """Показать порядок работы, коды и способы устранения ошибок."""
        QMessageBox.information(self, "Справка LungScope",
            "Откройте обезличенный снимок PNG, JPEG или BMP до 25 млн пикселей. "
            "Выберите Авто, CPU либо CUDA и нажмите «Анализировать».\n\n"
            "0 · Normal — целевые изменения не выделены.\n"
            "1 · Non-COVID — другая группа пневмоний.\n"
            "2 · COVID-19 — дополнительно вычисляется доля пересечения масок "
            "от площади лёгочных полей. Пустая маска лёгких исключает расчёт.\n\n"
            "Колесо меняет масштаб, двойной щелчок открывает полный экран, "
            "Esc возвращает к результату. Сохраните комплект до смены снимка.\n\n"
            "При ошибке чтения проверьте формат файла. При сбое анализа проверьте "
            "папку models и выберите CPU. При ошибке записи выберите другую папку. "
            "Журнал — logs/application.log. Ответ модели не является диагнозом.")

    def choose_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите снимок", "", "Изображения (*.png *.jpg *.jpeg *.bmp)")
        if path: self.load_image(path)

    def load_image(self, path):
        if self.worker is not None and self.worker.isRunning(): return
        try:
            preview = read_image(path)
            self.snapshot = preview
            self.source_view.set_image(preview)
            self.path = str(Path(path).resolve()); self.result = None
            self.output_view.set_image(None); self.export_button.setEnabled(False); self.run_button.setEnabled(True)
            self.set_viewer_enabled(False)
            self.result_title.setText("Снимок готов к анализу"); self.result_meta.setText("Запустите модель кнопкой «Анализировать»."); self.area_label.clear()
            self.filename.setText(f"{Path(path).name}  ·  {preview.width} × {preview.height} px")
            self.status.setText("Снимок загружен. Исходный файл не изменяется."); self.badge.setText("Готов к анализу")
        except Exception as error:
            logging.exception("Read failed")
            QMessageBox.warning(self, "Не удалось открыть изображение",
                                "Проверьте файл и его формат. " + str(error))

    def analyze(self):
        if not self.path or self.worker is not None and self.worker.isRunning(): return
        device = self.device.currentData()
        if self.engine_device != device: self.engine = None
        self.engine_device = device
        self.result = None; self.output_view.set_image(None); self.export_button.setEnabled(False)
        self.set_viewer_enabled(False)
        self.result_title.setText("Выполняется анализ…"); self.result_meta.clear(); self.area_label.clear()
        self.upload.setEnabled(False); self.run_button.setEnabled(False); self.device.setEnabled(False); self.progress.show(); self.badge.setText("Обработка")
        self.worker = AnalysisThread(self.path, device, self.engine, self.snapshot)
        self.worker.progress.connect(self.status.setText); self.worker.result_ready.connect(self.show_result); self.worker.failed.connect(self.show_error); self.worker.finished.connect(self.finish_analysis)
        self.worker.start()

    def show_result(self, result):
        self.result = result; self.output_view.set_image(result.image)
        self.set_viewer_enabled(True)
        self.result_title.setText(f"Код {result.class_index} · {CLASS_NAMES[result.class_index]}")
        self.result_meta.setText(f"{CLASS_CODES[result.class_index]}  ·  {result.elapsed:.2f} с  ·  {result.device.upper()}")
        self.area_label.setText((f"{result.area:.2f}% выделенной площади" if result.area is not None else "Площадь не рассчитана: маска лёгких пустая") if result.class_index == COVID_CLASS else "")
        self.export_button.setEnabled(True); self.status.setText("Анализ завершён. Результат можно сохранить отдельной папкой."); self.badge.setText("Завершено")

    def show_error(self, message):
        self.result_title.setText("Не удалось выполнить анализ"); self.result_meta.setText(message)
        self.status.setText("Проверьте выбранное устройство и наличие моделей. Подробности — в журнале logs."); self.badge.setText("Ошибка")

    def finish_analysis(self):
        """Освободить команды после любого исхода и сохранить ядро."""
        self.engine = self.worker.engine
        self.upload.setEnabled(True)
        self.run_button.setEnabled(bool(self.path))
        self.device.setEnabled(True)
        self.progress.hide()

    def set_viewer_enabled(self, enabled):
        for button in self.viewer_controls:
            button.setEnabled(enabled)

    def open_fullscreen(self):
        if self.result is None: return
        if getattr(self, "viewer", None) is not None:
            self.viewer.raise_()
            return
        self.viewer = FullscreenViewer(self.output_view.pixmap, self.result_title.text(), self)
        self.viewer.setWindowModality(Qt.WindowModal)
        self.viewer.setAttribute(Qt.WA_DeleteOnClose)
        self.viewer.finished.connect(self.viewer_closed)
        self.viewer.showFullScreen()

    def viewer_closed(self):
        self.viewer = None

    def export_result(self):
        if self.result is None: return
        folder = QFileDialog.getExistingDirectory(self, "Куда сохранить результат?")
        if folder:
            try:
                target = Path(folder) / ("LungScope_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
                saved = self.result.export(target)
                self.status.setText(f"Результат сохранён: {saved}")
            except Exception as error:
                logging.exception("Export failed")
                self.status.setText("Комплект не сохранён. Выберите другую папку.")
                QMessageBox.warning(self, "Ошибка сохранения",
                                    self.status.text() + " " + str(error))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and not (self.worker and self.worker.isRunning()): event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls: self.load_image(urls[0].toLocalFile())

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.status.setText("Дождитесь окончания анализа перед закрытием окна."); event.ignore()
        else: event.accept()

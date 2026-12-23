from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPainter, QColor, QPixmap, QFont, QImage
from PyQt5.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QFrame


class ImageView(QGraphicsView):
    """Fit by default; zoom and pan never alter image data."""
    double_clicked = pyqtSignal()
    scale_changed = pyqtSignal(int)

    def __init__(self, caption):
        super().__init__()
        self.caption = caption
        self.pixmap = QPixmap()
        self.zoom = 1.0
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = QGraphicsPixmapItem()
        self._scene.addItem(self._item)
        self.setMinimumSize(220, 235)
        self.setFrameShape(QFrame.NoFrame)
        self.setStyleSheet('background: #10232f; border: none; border-radius: 12px;')
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setToolTip('Колесо — масштаб · перетаскивание — перемещение')

    def set_image(self, image):
        if image is None:
            self.pixmap = QPixmap()
        elif isinstance(image, QPixmap):
            self.pixmap = QPixmap(image)
        else:
            rgb = image.convert('RGB')
            self.pixmap = QPixmap.fromImage(QImage(rgb.tobytes(), rgb.width, rgb.height, rgb.width * 3, QImage.Format_RGB888).copy())
        self._item.setPixmap(self.pixmap)
        self._scene.setSceneRect(self._item.boundingRect())
        self.reset_zoom()
        self.viewport().update()

    def _fit_scale(self):
        if self.pixmap.isNull(): return 1.0
        return max(.001, min((self.viewport().width() - 24) / self.pixmap.width(),
                             (self.viewport().height() - 24) / self.pixmap.height()))

    def reset_zoom(self):
        self.zoom = 1.0
        self.resetTransform()
        if not self.pixmap.isNull():
            scale = self._fit_scale()
            self.scale(scale, scale)
            self.centerOn(self._item)
        self.scale_changed.emit(round(self.transform().m11() * 100))

    def zoom_by(self, factor):
        if self.pixmap.isNull(): return
        new_zoom = max(.25, min(16.0, self.zoom * factor))
        self.scale(new_zoom / self.zoom, new_zoom / self.zoom)
        self.zoom = new_zoom
        self.scale_changed.emit(round(self.transform().m11() * 100))

    def zoom_in(self): self.zoom_by(1.25)
    def zoom_out(self): self.zoom_by(1 / 1.25)

    def wheelEvent(self, event):
        if self.pixmap.isNull():
            event.ignore()
        else:
            delta = event.angleDelta().y()
            if delta: self.zoom_by(1.25 ** (delta / 120))
            event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'zoom') and self.zoom == 1.0:
            self.reset_zoom()

    def mouseDoubleClickEvent(self, event):
        if not self.pixmap.isNull() and event.button() == Qt.LeftButton:
            self.double_clicked.emit()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def drawBackground(self, painter, rect):
        painter.fillRect(rect, QColor('#10232f'))

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.pixmap.isNull():
            painter = QPainter(self.viewport())
            painter.setPen(QColor('#a4bac7')); painter.setFont(QFont('Segoe UI', 10))
            painter.drawText(self.viewport().rect().adjusted(18, 18, -18, -18), Qt.AlignCenter | Qt.TextWordWrap, self.caption)

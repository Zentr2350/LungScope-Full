import sys

from PyQt5 import uic  # Импортируем uic
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox
from PyQt5.QtWidgets import QStatusBar
from PyQt5 import QtCore, QtWidgets
from model import answer

if hasattr(QtCore.Qt, 'AA_EnableHighDpiScaling'):
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)

if hasattr(QtCore.Qt, 'AA_UseHighDpiPixmaps'):
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)

FILE = ''


class MyWidget(QMainWindow):
    def __init__(self):
        super().__init__()
        uic.loadUi('temp/webui/main.ui', self)  # Загружаем дизайн
        self.pushButton.clicked.connect(self.add)
        self.pushButton_2.clicked.connect(self.start)
        # Обратите внимание: имя элемента такое же как в QTDesigner

    def add(self):
        global FILE
        filename, filetype = QFileDialog.getOpenFileName(self,
                                                         "Выбрать файл",
                                                         ".",
                                                         "PNG Files(*.png);;JPG Files(*.jpg);;JPEG Files(*.jpeg)")
        print(filename, 99)
        if filename:
            FILE = filename
            pixmap = QPixmap(filename)
            self.label_3.setPixmap(pixmap)
        else:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Information)
            msg.setText("Файл не выбран!")
            msg.setWindowTitle("Уведомление")
            msg.exec_()

    def start(self):
        try:
            ans = answer(FILE)
            self.statusBar.showMessage("Результат диагностики не является окончательным диагнозом. Требуется консультация специалиста")
            if ans[0] == 0:
                self.label_6.setText('Инфекций не обнаружено, лёгкие здоровы')
                self.statusBar.setStyleSheet("background-color : #34c924")
            elif ans[0] == 1:
                self.label_6.setText(f'COVID-19! Процент поражения лёгких - {ans[1]}%')
                self.statusBar.setStyleSheet("background-color : #ff2e2e")
            elif ans[0] == 2:
                self.label_6.setText('Вирусная или бактериальная пневмония!')
                self.statusBar.setStyleSheet("background-color : #ffcc00")

            pixmap1 = QPixmap('temp/webui/output/output_mask2.png')
            self.label_4.setPixmap(pixmap1)
        except Exception as e:
            print(e)
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Critical)
            msg.setText("Убедитесь в корректности снимка!")
            msg.setWindowTitle("Ошибка")
            msg.exec_()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = MyWidget()
    ex.show()
    sys.exit(app.exec_())

import sys
import os
import logging
from pathlib import Path
from lungscope.config import ROOT


def create_application(arguments=None):
    """Production startup path, also exercised in a fresh-process regression check."""
    logs = ROOT / "logs"; logs.mkdir(exist_ok=True)
    logging.basicConfig(filename=logs / "application.log", encoding="utf-8", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    # Windows: importing Qt first can make c10.dll initialization fail (WinError 1114).
    # Initialize the native PyTorch runtime on the main thread BEFORE any Qt imports.
    # Model loading and inference still run in AnalysisThread.
    try:
        import torch
    except Exception:
        logging.exception("PyTorch initialization failed during startup")
        raise
    from PyQt5.QtCore import Qt, QLibraryInfo, QCoreApplication
    from PyQt5.QtGui import QIcon
    from PyQt5.QtWidgets import QApplication
    from lungscope.ui.theme import STYLE
    from lungscope.ui.window import MainWindow

    # Resolve plugins from this interpreter, never from another computer's Qt.
    plugins = Path(QLibraryInfo.location(QLibraryInfo.PluginsPath))
    if sys.platform == "win32":
        platform = plugins / "platforms"
        if not (platform / "qwindows.dll").is_file():
            raise RuntimeError("Qt Windows plugin is missing. Run repair_qt.bat on this computer.")
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platform)
        os.environ["QT_PLUGIN_PATH"] = str(plugins)
        QCoreApplication.setLibraryPaths([str(plugins)])
        logging.info("Qt plugins: %s", plugins)
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv if arguments is None else arguments); app.setApplicationName("LungScope"); app.setStyle("Fusion"); app.setStyleSheet(STYLE)
    app.setWindowIcon(QIcon(str(ROOT / "lungscope" / "resources" / "icon.ico")))
    logging.info("Application initialized: python=%s torch=%s cuda=%s", sys.executable, torch.__version__, torch.cuda.is_available())
    window = MainWindow()
    return app, window


def main():
    app, window = create_application()
    window.show()
    return app.exec_()

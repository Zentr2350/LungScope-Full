"""Fresh-process regression: do NOT import torch or Qt before create_application.

python tests/startup_check.py [cpu|auto]
"""
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lungscope.app import create_application

app, window = create_application([sys.argv[0]])
# Qt and torch may only be imported below this point.
from PyQt5.QtCore import QTimer

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
assert device in ("cpu", "auto")
window.show()
window.device.setCurrentIndex(1 if device == "cpu" else 0)
samples = [ROOT / "data/samples/class_0_img_1.png", ROOT / "data/samples/class_2_img_12.png"]
results = []
state = {"started": False, "index": 0, "exit": 1}


def fail(message):
    print(message, file=sys.stderr, flush=True)
    app.exit(1)


def step():
    try:
        if not state["started"]:
            window.load_image(str(samples[state["index"]]))
            assert window.run_button.isEnabled()
            window.run_button.click()
            state["started"] = True
            return
        if window.worker.isRunning() or not window.run_button.isEnabled():
            return
        assert window.result is not None, window.result_meta.text()
        assert window.export_button.isEnabled()
        results.append(window.result.summary())
        state["index"] += 1
        if state["index"] < len(samples):
            state["started"] = False
            return
        timer.stop()
        from PyQt5.QtCore import Qt, QPoint, QPointF, QEvent
        from PyQt5.QtGui import QWheelEvent, QMouseEvent
        from PyQt5.QtTest import QTest
        from lungscope.ui.viewer import FullscreenViewer
        view = window.output_view
        assert all(button.isEnabled() for button in window.viewer_controls)
        QTest.mouseClick(window.viewer_controls[1], Qt.LeftButton)
        assert view.zoom > 1
        QTest.mouseClick(window.viewer_controls[2], Qt.LeftButton)
        assert view.zoom == 1
        position = view.viewport().rect().center()
        wheel = QWheelEvent(QPointF(position), QPointF(view.viewport().mapToGlobal(position)),
                            QPoint(), QPoint(0, 120), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        app.sendEvent(view.viewport(), wheel)
        assert view.zoom > 1
        view.zoom_by(8)
        bar = view.horizontalScrollBar()
        assert bar.maximum() > 0
        bar.setValue(bar.maximum() // 2)
        old_value = bar.value()
        QTest.mousePress(view.viewport(), Qt.LeftButton, pos=position)
        movement = QMouseEvent(QEvent.MouseMove, QPointF(position + QPoint(30, 0)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
        app.sendEvent(view.viewport(), movement)
        QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=position + QPoint(30, 0))
        assert bar.value() != old_value
        view.reset_zoom()
        fullscreen_check = []

        def inspect_fullscreen():
            dialog = app.activeModalWidget()
            try:
                assert isinstance(dialog, FullscreenViewer) and dialog.isFullScreen()
                dialog.view.zoom_in()
                assert dialog.view.zoom > 1
                QTest.keyClick(dialog, Qt.Key_0)
                QTest.qWait(20)
                assert dialog.view.zoom == 1
                dialog.grab().save(str(ROOT / "reports/result_fullscreen.png"))
                fullscreen_check.append(True)
            except Exception as error:
                fullscreen_check.append(str(error))
            finally:
                if dialog is not None: QTest.keyClick(dialog, Qt.Key_Escape)

        QTimer.singleShot(100, inspect_fullscreen)
        QTest.mouseDClick(view.viewport(), Qt.LeftButton, pos=position)
        QTest.qWait(200)
        assert fullscreen_check == [True], fullscreen_check
        assert window.viewer is None
        assert window.isVisible() and window.result is not None
        folder = ROOT / "reports" / ("startup_venv" if sys.prefix != sys.base_prefix else "startup_system")
        folder.mkdir(parents=True, exist_ok=True)
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            window.result.export(Path(tmp) / "export")
        window.grab().save(str(folder / (device + "_window.png")))
        report = {"python": sys.executable, "device_setting": device, "fresh_production_startup": True,
                  "two_gui_analyses": results, "export": True, "zoom_pan_fullscreen_escape": True}
        (folder / (device + ".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=True), flush=True)
        timer.stop()
        window.close()
        app.exit(0)
    except Exception as error:
        timer.stop()
        fail(str(error))


timer = QTimer(); timer.timeout.connect(step); timer.start(30)
QTimer.singleShot(90000, lambda: fail("Startup regression timed out"))
raise SystemExit(app.exec_())

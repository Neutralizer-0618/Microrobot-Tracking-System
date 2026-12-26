import ast
import unittest
from pathlib import Path
from string import Formatter

from micromotor_tracker.utils.i18n import CHINESE, translate


APP = Path(__file__).resolve().parents[1] / "micromotor_tracker" / "app.py"


class LanguageTests(unittest.TestCase):
    def test_translations_and_formatting(self):
        def fields(text):
            return [(name, spec) for _, name, spec, _ in Formatter().parse(text) if name is not None]

        for source, translated in CHINESE.items():
            self.assertEqual(fields(source), fields(translated), source)
        for node in ast.walk(ast.parse(APP.read_text("utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "tr":
                if isinstance(node.args[0], ast.Constant):
                    self.assertIn(node.args[0].value, CHINESE)
        self.assertEqual(translate("Load video"), "Load video")
        self.assertEqual(translate("Load video", language="中文"), "载入视频")
        self.assertEqual(translate("Active source: {} [{}]", "x{a}.avi", "12", language="中文"),
                         "活藻组来源：x{a}.avi [12]")

    def test_language_switch_preserves_workspace(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(APP), default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="ui_language").value, "English")
        feedback = app.get("link_button")[0].proto
        self.assertEqual(feedback.label, "Send private feedback")
        for name in ("README.md", "README.zh-CN.md"):
            self.assertIn(f"]({feedback.url})", (APP.parents[1] / name).read_text("utf-8"))
        app.radio(key="workspace").set_value("Tracer-particle MSD").run()
        app.radio(key="msd_mode").set_value("Active/static comparison").run()
        for language, title in [("中文", "微型机器人追踪系统"), ("English", "Microrobot Tracking System")]:
            app.radio(key="ui_language").set_value(language).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.title[0].value, title)
            link = app.get("link_button")[0].proto
            self.assertEqual(link.label, translate("Send private feedback", language=language))
            self.assertEqual(link.url, feedback.url)
            self.assertEqual(app.radio(key="workspace").value, "Tracer-particle MSD")
            self.assertEqual(app.radio(key="msd_mode").value, "Active/static comparison")
            self.assertEqual(app.radio(key="workspace").options[0],
                             translate("Microrobot Tracking", language=language))

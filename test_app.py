from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


def fresh():
    return AppTest.from_file(APP, default_timeout=300).run()


def test_default_and_modern():
    at = fresh(); assert not at.exception, at.exception
    assert len(at.tabs) == 10
    at.radio(key="world").set_value("Monde moderne").run(); assert not at.exception, at.exception


def test_buttons_and_planning_mode():
    at = fresh()
    for b in at.button:
        b.click().run(); assert not at.exception, (b.label, at.exception)
    at.sidebar.radio[0].set_value("Planification de la traversée (depuis Queenstown)").run()
    assert not at.exception, at.exception

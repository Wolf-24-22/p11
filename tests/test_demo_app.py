"""Offline syntax & AppTest smoke check for demo/app.py."""

from __future__ import annotations

import ast
from pathlib import Path


def test_demo_app_parses_and_uses_no_deprecated_width() -> None:
    app_path = Path("demo/app.py")
    source = app_path.read_text(encoding="utf-8")
    ast.parse(source, filename=str(app_path))
    assert "use_container_width" not in source
    assert "st.set_page_config" in source


def test_demo_app_runs_headless_offline() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "demo" / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not at.exception

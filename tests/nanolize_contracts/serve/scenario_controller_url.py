import logging
import runpy
import sys
import warnings
from pathlib import Path

import pytest


def start_web_server(tmp_path, controller_url):
    program = str(Path("tinychat/serve/gradio_web_server.py").resolve())
    saved = sys.argv, sys.stdout, sys.stderr
    threshold = logging.root.manager.disable
    with pytest.MonkeyPatch.context() as settings, warnings.catch_warnings():
        settings.chdir(tmp_path)
        settings.setenv("GRADIO_ANALYTICS_ENABLED", "False")
        settings.setenv("MPLCONFIGDIR", str(tmp_path))
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            # Keep the CLI exception and omit timestamped startup logs.
            logging.disable(logging.INFO)
            sys.argv = [program, "--controller-url", controller_url]
            runpy.run_path(program, run_name="__main__")
        finally:
            sys.argv, sys.stdout, sys.stderr = saved
            logging.disable(threshold)


def scenario_empty_controller_url(tmp_path):
    start_web_server(tmp_path, "")


def scenario_controller_url_with_scheme_but_no_host(tmp_path):
    start_web_server(tmp_path, "http://")

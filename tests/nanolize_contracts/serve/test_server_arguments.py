import runpy
import sys
from pathlib import Path

import pytest


@pytest.fixture
def run_server(tmp_path, monkeypatch):
    directory = Path("tinychat/serve").resolve()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    monkeypatch.setenv("LANGUAGE", "C")

    def run(filename, *arguments):
        program = str(directory / filename)
        saved = sys.argv, sys.stdout, sys.stderr
        search_path = sys.path.copy()
        try:
            sys.argv = [program, *arguments]
            runpy.run_path(program, run_name="__main__")
        finally:
            sys.argv, sys.stdout, sys.stderr = saved
            sys.path[:] = search_path

    return run


def console_output(capsys, caplog):
    # These programs can route their command-line output through logging.
    captured = capsys.readouterr()
    return "\n".join([captured.out, captured.err, *caplog.messages])


@pytest.mark.parametrize(
    ("filename", "options"),
    [
        (
            "controller.py",
            "[--host HOST] [--port PORT] [--dispatch-method {lottery,shortest_queue}]",
        ),
        (
            "gradio_web_server.py",
            "[--host HOST] [--port PORT] [--controller-url CONTROLLER_URL] "
            "[--concurrency-count CONCURRENCY_COUNT] [--model-list-mode {once,reload}] "
            "[--share] [--moderate] [--embed] [--auto-pad-image-token]",
        ),
        (
            "model_worker.py",
            "[--host HOST] [--port PORT] [--worker-address WORKER_ADDRESS] "
            "[--controller-address CONTROLLER_ADDRESS] [--model-type MODEL_TYPE] "
            "[--model-path MODEL_PATH] [--model-name MODEL_NAME] [--quant-path QUANT_PATH] "
            "[--precision PRECISION] [--device DEVICE] [--multi-modal] "
            "[--limit-model-concurrency LIMIT_MODEL_CONCURRENCY] "
            "[--stream-interval STREAM_INTERVAL] [--no-register]",
        ),
    ],
)
def test_help_reports_options_and_their_operands(filename, options, run_server, capsys, caplog):
    with pytest.raises(SystemExit) as exit_info:
        run_server(filename, "--help")
    assert exit_info.value.code == 0

    output = console_output(capsys, caplog)
    usage = output[output.index("usage: "):].split("\n\n", 1)[0]
    assert " ".join(usage.split()) == f"usage: {filename} [-h] {options}"


@pytest.mark.parametrize(
    ("filename", "arguments", "error"),
    [
        (
            "controller.py",
            ["--dispatch-method", ""],
            "argument --dispatch-method: invalid choice: '' (choose from 'lottery', 'shortest_queue')",
        ),
        (
            "controller.py",
            ["--dispatch-method", "lottery", "--port", "3.5"],
            "argument --port: invalid int value: '3.5'",
        ),
        (
            "controller.py",
            ["--dispatch-method", "shortest_queue", "--host"],
            "argument --host: expected one argument",
        ),
        (
            "gradio_web_server.py",
            ["--model-list-mode", "always"],
            "argument --model-list-mode: invalid choice: 'always' (choose from 'once', 'reload')",
        ),
        (
            "gradio_web_server.py",
            ["--concurrency-count", ""],
            "argument --concurrency-count: invalid int value: ''",
        ),
        (
            "model_worker.py",
            ["--device", "cpu", "--limit-model-concurrency", "many"],
            "argument --limit-model-concurrency: invalid int value: 'many'",
        ),
        (
            "model_worker.py",
            ["--device", "cpu", "--stream-interval", "1.5"],
            "argument --stream-interval: invalid int value: '1.5'",
        ),
        (
            "model_worker.py",
            ["--device", "cpu", "--no-register=yes"],
            "argument --no-register: ignored explicit argument 'yes'",
        ),
    ],
)
def test_invalid_argument_reports_its_cause(filename, arguments, error, run_server, capsys, caplog):
    with pytest.raises(SystemExit) as exit_info:
        run_server(filename, *arguments)
    assert exit_info.value.code == 2
    assert f"{filename}: error: {error}" in console_output(capsys, caplog).splitlines()


@pytest.mark.parametrize("mode", ["once", "reload"])
def test_gradio_refreshes_the_configured_controller_at_startup(mode, run_server):
    # An unsupported URL scheme exposes the requested endpoint without opening a connection.
    with pytest.raises(ValueError) as failure:
        run_server(
            "gradio_web_server.py",
            "--controller-url", "offline://controller/pool",
            "--model-list-mode", mode,
            "--host", "localhost",
            "--port", "0",
            "--concurrency-count", "1",
            "--share", "--moderate", "--embed", "--auto-pad-image-token",
        )
    assert str(failure.value) == (
        "No connection adapters were found for 'offline://controller/pool/refresh_all_workers'"
    )

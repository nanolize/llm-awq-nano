import runpy
import sys


def test_empty_conversation_prints_the_default_prompt(capsys):
    program = "tinychat/serve/llava_conv.py"
    original_argv = sys.argv
    try:
        sys.argv = [program]
        runpy.run_path(program, run_name="__main__")
    finally:
        sys.argv = original_argv

    output = capsys.readouterr()
    assert output.out == (
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's "
        "questions. \n"
    )
    assert output.err == ""

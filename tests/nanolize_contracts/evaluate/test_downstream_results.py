import json
import runpy
import sys

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast


def save_language_model(path):
    tokens = Tokenizer(WordLevel({"unknown": 0, "red": 1, "tan": 2}, unk_token="unknown"))
    tokens.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokens, unk_token="unknown").save_pretrained(path)
    config = GPT2Config(
        vocab_size=3, n_positions=64, n_embd=2, n_layer=0, n_head=1,
        bos_token_id=0, eos_token_id=0, tie_word_embeddings=False,
    )
    model = GPT2LMHeadModel(config)
    # After the final layer norm, "red" scores above "tan" for every prompt.
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
        model.get_input_embeddings().weight.copy_(torch.tensor([[1, -1]] * 3))
        model.get_output_embeddings().weight.copy_(torch.tensor([[0, 0], [1, 0], [0, 1]]))
    model.save_pretrained(path)


def write_arc_data(path):
    path.mkdir()
    configs = []
    for level, answers in [("Easy", ("A", "A")), ("Challenge", ("A", "B"))]:
        files = []
        for split, keys in [("train", ["B"]), ("test", answers)]:
            name = f"{level}-{split}.jsonl"
            files.append({"split": split, "path": name})
            records = [
                json.dumps({
                    "id": str(index), "question": f"Color {index}?",
                    "choices": {"text": ["red", "tan"], "label": ["A", "B"]},
                    "answerKey": key,
                })
                for index, key in enumerate(keys)
            ]
            (path / name).write_bytes(("\n".join(records) + "\n").encode("utf-8"))
        configs.append({"config_name": f"ARC-{level}", "data_files": files})
    card = "---\n" + json.dumps({"configs": configs}) + "\n---\n"
    (path / "README.md").write_bytes(card.encode("utf-8"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="downstream evaluation sends tokens to CUDA")
def test_two_tasks_overwrite_a_json_report(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets-cache"))
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    model = tmp_path / "language-model"
    save_language_model(model)
    write_arc_data(tmp_path / "ai2_arc")
    report = tmp_path / "report.json"
    report.write_bytes(b'{"old": true}')
    previous = sys.argv
    sys.argv = [
        "awq/entry.py", "--model_path", str(model), "--max_memory", "0:64MiB",
        "--tasks", "arc_easy,arc_challenge", "--num_fewshot", "1",
        "--batch_size", "2", "--output_path", str(report),
    ]
    try:
        runpy.run_module("awq.entry", run_name="__main__")
    finally:
        sys.argv = previous

    lines = capsys.readouterr().out.splitlines()
    assert f"Results {report} already generated. Overwrite." in lines
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines if line.startswith("|")]
    assert ["Task", "Version", "Metric", "Value", "", "Stderr"] in rows
    for task, metrics in [("arc_easy", (1.0, 0.0)), ("arc_challenge", (0.5, 0.5))]:
        row, = [cells for cells in rows if cells[0] == task]
        assert row[1:3] == ["0", "acc"]
        assert row[4] == "±"
        assert (float(row[3]), float(row[5])) == pytest.approx(metrics, rel=1e-6, abs=1e-6)

    data = json.loads(report.read_bytes())
    assert set(data) == {"config", "results", "versions"}
    assert data["config"]["model"] == str(model)
    assert data["config"]["num_fewshot"] == 1
    assert data["config"]["batch_size"] == 2
    assert data["config"]["no_cache"] is True
    assert data["versions"] == {"arc_easy": 0, "arc_challenge": 0}
    assert set(data["results"]) == {"arc_easy", "arc_challenge"}
    for task, accuracy, stderr in [("arc_easy", 1.0, 0.0), ("arc_challenge", 0.5, 0.5)]:
        assert data["results"][task] == pytest.approx({
            "acc": accuracy, "acc_stderr": stderr,
            "acc_norm": accuracy, "acc_norm_stderr": stderr,
        }, rel=1e-6, abs=1e-6)

import pytest
from torch import nn

from awq.utils.module import get_op_by_name, get_op_name, set_op_by_name


def test_replace_nested_layer_by_name():
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.ModuleDict({"act": nn.ReLU()})])
    original = model.blocks[0]["act"]
    name = get_op_name(model, original)
    assert name == "blocks.0.act"
    assert get_op_by_name(model, name) is original

    replacement = nn.Identity()
    set_op_by_name(model, name, replacement)
    assert model.blocks[0]["act"] is replacement
    with pytest.raises(ValueError, match="Cannot find op"):
        get_op_name(model, original)
    with pytest.raises(ValueError, match="blocks.1.act"):
        get_op_by_name(model, "blocks.1.act")

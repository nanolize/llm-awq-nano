import pytest
import torch


@pytest.mark.parametrize(
    ("group_size", "shape", "message"),
    [
        (128, (2, 0, 128), "Unsupported batch size for gemv kernel.\n"),
        (64, (1, 2, 128), "Unsupported group size for gemv kernel.\n"),
    ],
)
def test_quantized_projection_reports_gemv_input_limits(group_size, shape, message):
    from awq.quantize.qmodule import WQLinear

    projection = WQLinear(4, group_size, 128, 8, False, "cpu")
    tokens = torch.zeros(shape, dtype=torch.float16, device="cpu")

    with pytest.raises(RuntimeError) as caught:
        projection(tokens)
    assert str(caught.value) == message

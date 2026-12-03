import torch


def pack_intweight(unpacked_qweight, interleave, kstride):
    rows, columns = unpacked_qweight.shape
    # Each 32-column tile is stored in (column pair, parity, eight-column strip) order.
    tiles = unpacked_qweight.cpu().numpy().reshape(rows, columns // 32, 4, 4, 2)
    columns_first = tiles.transpose(0, 1, 3, 4, 2)
    blocks = columns_first.reshape(rows // interleave, interleave, columns // kstride, kstride)
    lanes = blocks.swapaxes(1, 2).reshape(rows // interleave, columns, interleave)
    word = lanes[..., 0].copy()
    for lane in range(1, 4):
        word |= lanes[..., lane] << (4 * lane)
    return torch.from_numpy(word.astype("int16", order="C")).to(unpacked_qweight.device)


def unpack_int32(words):
    shifts = torch.arange(0, 32, 4, dtype=words.dtype, device=words.device)
    return (words.unsqueeze(-1) >> shifts).bitwise_and_(15).flatten(1)

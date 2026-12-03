import torch


def pad_sequences(rows, targets, left, ignore=-100):
    width = max(len(row) for row in rows)
    shape = len(rows), width
    embeds = rows[0].new_zeros((*shape, rows[0].size(-1)))
    labels = targets[0].new_full(shape, ignore)
    mask = torch.zeros(shape, dtype=torch.bool, device=embeds.device)
    for i, (row, label) in enumerate(zip(rows, targets)):
        start = width-len(row) if left else 0
        span = slice(start, start+len(row))
        embeds[i, span], labels[i, span], mask[i, span] = row, label, True
    return embeds, labels, mask


def splice_features(text, labels, locations, features, ignore):
    chunks, targets = [], []
    pos = 0
    for at, feature in zip(locations, features):
        chunks.extend((text[pos:at], feature))
        targets.extend((labels[pos:at], labels.new_full((len(feature),), ignore)))
        pos = at+1
    return torch.cat(chunks + [text[pos:]]), torch.cat(targets + [labels[pos:]])

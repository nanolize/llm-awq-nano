import torch
from datasets import load_dataset


def get_calib_dataset(data="pileval", tokenizer=None, n_samples=512, block_size=512):
    if data != "pileval":
        raise NotImplementedError
    corpus = load_dataset("mit-han-lab/pile-val-backup", split="validation").shuffle(seed=42)
    sequences = []
    for record in corpus:
        tokens = tokenizer.encode(record["text"].strip())
        if 0 < len(tokens) <= 512:
            sequences.append(torch.tensor(tokens))
            if len(sequences) == n_samples:
                break
    joined = torch.cat(sequences).unsqueeze(0)
    count = joined.size(1) // block_size
    print(f" * Split into {count} blocks")
    return [joined.narrow(1, i * block_size, block_size) for i in range(count)]

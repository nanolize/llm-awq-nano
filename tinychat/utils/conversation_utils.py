import numpy as np
from attributedict.collections import AttributeDict

def generation_parameters(n_predict=512, n_vocab=50272, top_k=50, temp=.2):
    return AttributeDict(dict(seed=-1, n_threads=1, n_predict=n_predict, n_parts=-1, n_ctx=512,
        n_batch=512, n_keep=0, n_vocab=n_vocab, logit_bias={}, top_k=top_k, top_p=.95, tfs_z=1.,
        typical_p=1., temp=temp, repeat_penalty=1.1, repeat_last_n=64, frequency_penalty=0.,
        presence_penalty=0., mirostat=0, mirostat_tau=5., mirostat_eta=.1))


gen_params = generation_parameters()


class TimeStats:
    def __init__(self):
        self.total_tokens = self.context_tokens = self.generation_tokens = 0
        self.context_time, self.generation_time_list = 0., []

    def update(self, timing):
        for key in ("context_tokens", "context_time", "total_tokens", "generation_time_list"):
            setattr(self, key, timing[key])
        self.generation_tokens = len(self.generation_time_list)
        self.average_speed = (np.sum(self.generation_time_list) + self.context_time) / (
            self.generation_tokens + self.context_tokens)

    def show(self):
        if self.total_tokens:
            line = "*" * 50
            print(line, f"Speed of Generation : {np.average(self.generation_time_list) * 1000:.3f} ms/token",
                  line, sep="\n")


def stream_output(output_stream, time_stats=None):
    first = 0
    for result in output_stream:
        words = result["text"].strip().split(" ")
        last = len(words) - 1
        if last > first:
            print(" ".join(words[first:last]), end=" ", flush=True)
            first = last
    print(" ".join(words[first:]), flush=True)
    stats = result["timing"]
    if time_stats is not None:
        time_stats.update(stats)
    print("-" * 50)
    print(f"TTFT: {stats['context_time']:.3f} s for {stats['context_tokens']} tokens.")
    return " ".join(words), stats["total_tokens"]

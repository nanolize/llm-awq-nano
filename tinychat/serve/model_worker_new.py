# Copyright 2023 Haotian Liu (LLaVA).
# SPDX-License-Identifier: Apache-2.0
if not __package__ and __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tinychat.serve.worker_options import worker_options

if __name__ == "__main__":
    options = worker_options()

from tinychat.serve.model_worker import ModelWorker as _Worker, run, worker_app


class ModelWorker(_Worker):
    split_llm = True


app = worker_app()

if __name__ == "__main__":
    run(app, ModelWorker, options)

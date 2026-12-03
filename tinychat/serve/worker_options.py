import argparse
import uuid

from tinychat.utils.log_utils import build_logger

worker_id = uuid.uuid4().hex[:6]
logger = build_logger("model_worker", f"model_worker_{worker_id}.log")

MULTIMODAL_HINT = "Multimodal mode is automatically detected with model name, please make sure `llava` is included in the model path."


def worker_options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=21002)
    parser.add_argument("--worker-address", default="http://localhost:21002")
    parser.add_argument("--controller-address", default="http://localhost:21001")
    parser.add_argument("--model-type", default="LLaMa", help="type of the (base) language model")
    parser.add_argument("--model-path", default="facebook/opt-350m")
    parser.add_argument("--model-name")
    parser.add_argument("--quant-path")
    parser.add_argument("--precision", default="W4A16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--multi-modal", action="store_true", help=MULTIMODAL_HINT)
    parser.add_argument("--limit-model-concurrency", type=int, default=5)
    parser.add_argument("--stream-interval", type=int, default=1)
    parser.add_argument("--no-register", action="store_true")
    return parser.parse_args()

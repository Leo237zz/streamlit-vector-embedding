"""Tạo embedding all-MiniLM-L6-v2 384 chiều bằng ONNX Runtime."""
import numpy as np
from huggingface_hub import hf_hub_download
from onnxruntime import InferenceSession, SessionOptions
from tokenizers import Tokenizer


MODEL_ID = "Xenova/all-MiniLM-L6-v2"
MODEL_REVISION = "751bff37182d3f1213fa05d7196b954e230abad9"


class NameEmbedder:
    def __init__(self):
        tokenizer_path = hf_hub_download(MODEL_ID, "tokenizer.json", revision=MODEL_REVISION)
        model_path = hf_hub_download(MODEL_ID, "onnx/model_quantized.onnx", revision=MODEL_REVISION)
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        self.input_names = [item.name for item in self.session.get_inputs()]

    def encode(self, names):
        batches = []
        for start in range(0, len(names), 32):
            items = self.tokenizer.encode_batch(list(names[start:start + 32]))
            arrays = {
                "input_ids": np.asarray([item.ids for item in items], dtype=np.int64),
                "attention_mask": np.asarray([item.attention_mask for item in items], dtype=np.int64),
                "token_type_ids": np.asarray([item.type_ids for item in items], dtype=np.int64),
            }
            inputs = {name: arrays[name] for name in self.input_names}
            states = self.session.run(["last_hidden_state"], inputs)[0]
            mask = arrays["attention_mask"][..., None]
            pooled = np.sum(states * mask, axis=1) / np.sum(mask, axis=1)
            batches.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
        result = np.concatenate(batches, axis=0)
        if result.shape != (len(names), 384) or not np.isfinite(result).all():
            raise ValueError("Mô hình trả về vector không hợp lệ.")
        return result

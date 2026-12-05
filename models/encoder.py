from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


class QwenEncoder:
    def __init__(self, device="auto"):
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-9B")
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        kwargs = {
            "dtype": dtype,
            "device_map": device,
            "quantization_config": BitsAndBytesConfig(
                llm_int8_enable_fp32_cpu_offload=True,
            ),
        }
        if device == "auto" and torch.cuda.device_count() >= 2:
            kwargs["max_memory"] = {0: "20GiB", 1: "20GiB", "cpu": "64GiB"}
        self.model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-9B", **kwargs).eval()

    @torch.inference_mode()
    def generate(self, text, image_path=None):
        content = []
        if image_path is not None:
            with Image.open(Path(image_path)) as image:
                content.append({"type": "image", "image": image.convert("RGB")})
        content.append({"type": "text", "text": text})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        inputs = {name: value.to(self.model.device) for name, value in inputs.items()}
        with_features = image_path is not None
        output = self.model.generate(
            **inputs,
            max_new_tokens=2048,
            do_sample=False,
            return_dict_in_generate=with_features,
            output_hidden_states=with_features,
        )
        if not with_features:
            generated_ids = output[0, inputs["input_ids"].shape[-1]:]
            return {"text": self.processor.decode(generated_ids, skip_special_tokens=True).strip()}
        generated_ids = output.sequences[0, inputs["input_ids"].shape[-1]:].detach().cpu()
        features = self.extract_features(output.hidden_states, len(generated_ids))
        return {
            "text": self.processor.decode(generated_ids, skip_special_tokens=True).strip(),
            **features,
        }

    @staticmethod
    def extract_features(hidden_states, num_generated_tokens):
        if not hidden_states or len(hidden_states) < 2:
            raise ValueError("Expected prefill states and at least one decode step")
        embedding = hidden_states[0][0][0].mean(dim=0).detach().cpu().to(torch.float16)
        decode = torch.stack([step[-1][0, -1, :].detach() for step in hidden_states[1:]], dim=0)
        decode = decode[:min(num_generated_tokens, len(decode))].cpu().to(torch.float16)
        if embedding.shape != (4096,) or decode.ndim != 2 or decode.shape[1] != 4096 or len(decode) == 0:
            raise ValueError("Expected a 4096-dimensional embedding and non-empty decode features")
        return {"embedding_pooled": embedding, "decode_hidden_states": decode}

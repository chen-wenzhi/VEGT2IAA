import gc
import json
from pathlib import Path

import torch

from data.preparation import (
    append_record,
    build_verification_template,
    load_records,
    load_samples,
    normalize_verification_to_template,
    validate_decomposition,
)
from option import set_prepare_args


def decompose(config, encoder):
    output_path = config.output_dir / "decompositions.jsonl"
    completed = load_records(output_path, "prompt_id")
    prompts = {sample["prompt_id"]: sample["prompt"] for sample in load_samples(config.manifest)}
    template = (Path(__file__).resolve().parent / "prompts" / "decomposition.txt").read_text().removesuffix("\n")
    pending = [(prompt_id, prompt) for prompt_id, prompt in prompts.items()
               if completed.get(prompt_id, {}).get("status") != "success"]
    for prompt_id, prompt in pending[:config.limit]:
        record = {"prompt_id": prompt_id, "prompt": prompt, "status": "failed"}
        for _ in range(3):
            try:
                response = encoder.generate(template.replace("{{INPUT_TEXT}}", prompt))["text"]
                record["response"] = response
                decomposition = json.loads(response)
                validate_decomposition(decomposition)
                record.update(status="success", decomposition=decomposition)
                record.pop("error", None)
                break
            except (ValueError, RuntimeError) as error:
                record["error"] = str(error)
        append_record(output_path, record)
        print(f"{prompt_id}: {record['status']}", flush=True)
    return output_path


def verify(config, encoder):
    decompositions = load_records(config.output_dir / "decompositions.jsonl", "prompt_id")
    output_path = config.output_dir / "verifications.jsonl"
    completed = load_records(output_path, "sample_id")
    template = (Path(__file__).resolve().parent / "prompts" / "verification.txt").read_text()
    samples = [sample for sample in load_samples(config.manifest)
               if completed.get(sample["sample_id"], {}).get("status") not in ("success", "partial")
               or not (config.features_root / f"{sample['sample_id']}.pt").is_file()]
    config.features_root.mkdir(parents=True, exist_ok=True)
    for sample in samples[:config.limit]:
        record = {"sample_id": sample["sample_id"], "prompt_id": sample["prompt_id"], "status": "failed"}
        decomposition = decompositions.get(sample["prompt_id"], {})
        if decomposition.get("status") != "success":
            raise ValueError(f"Missing decomposition for {sample['prompt_id']}; run --stage decompose first")
        image_path = config.image_root / sample["image_path"]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        decomposition = decomposition["decomposition"]
        rendered = template.replace(
            "{{VERIFICATION_TEMPLATE_JSON}}",
            json.dumps(build_verification_template(decomposition), ensure_ascii=False, indent=2),
        )
        for _ in range(3):
            result = None
            try:
                result = encoder.generate(rendered, image_path)
                record["response"] = result["text"]
                verification, partial, issues = normalize_verification_to_template(
                    json.loads(result["text"]), decomposition,
                )
                feature_path = config.features_root / f"{sample['sample_id']}.pt"
                torch.save({
                    "version": "v2_pooled",
                    "sample_id": sample["sample_id"],
                    "model": "Qwen3.5-9B",
                    "embedding_pooled": result["embedding_pooled"],
                    "decode_hidden_states": result["decode_hidden_states"],
                }, feature_path)
                record.update(status="partial" if partial else "success", verification=verification,
                              issues=issues, feature_path=str(feature_path))
                record.pop("error", None)
                break
            except (ValueError, RuntimeError) as error:
                record["error"] = str(error)
            finally:
                del result
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        append_record(output_path, record)
        print(f"{sample['sample_id']}: {record['status']}", flush=True)
    return output_path


def main(config):
    from models.encoder import QwenEncoder

    config.output_dir.mkdir(parents=True, exist_ok=True)
    encoder = QwenEncoder(config.device)
    output_path = decompose(config, encoder) if config.stage == "decompose" else verify(config, encoder)
    print(f"Output: {output_path}")
    records = load_records(output_path, "prompt_id" if config.stage == "decompose" else "sample_id")
    failed = sum(record["status"] == "failed" for record in records.values())
    if failed:
        raise RuntimeError(f"{failed} records failed; rerun the same command to retry")


if __name__ == "__main__":
    main(set_prepare_args())

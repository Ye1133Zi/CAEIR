"""Generate answers from local Transformers vision-language checkpoints."""
import argparse
from pathlib import Path

from caeir.explanation.records import batch_arguments, run_batch


def load_predictor(args):
    import torch
    from PIL import Image
    from transformers import (
        AutoConfig,
        AutoProcessor,
        InternVLForConditionalGeneration,
        LlavaForConditionalGeneration,
        Qwen2_5_VLForConditionalGeneration,
    )

    classes = {
        "llava": LlavaForConditionalGeneration,
        "qwen2_5_vl": Qwen2_5_VLForConditionalGeneration,
        "internvl": InternVLForConditionalGeneration,
    }
    local = {"local_files_only": True, "trust_remote_code": False}
    kind = AutoConfig.from_pretrained(args.model, **local).model_type
    if kind not in classes:
        raise ValueError(f"Unsupported vision-language model: {kind}")
    processor = AutoProcessor.from_pretrained(args.model, **local)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = (
        classes[kind]
        .from_pretrained(
            args.model, dtype=dtype, device_map={"": str(device)}, use_safetensors=True, **local
        )
        .eval()
    )

    @torch.inference_mode()
    def predict(path, question):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question},
                ],
            }
        ]
        prompt = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        with Image.open(path) as image:
            batch = processor(text=[prompt], images=[image.convert("RGB")], return_tensors="pt")
        inputs = {
            k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
            for k, v in batch.items()
        }
        tokens = model.generate(
            **inputs,
            do_sample=False,
            num_beams=args.beams,
            max_new_tokens=args.max_new_tokens,
            return_dict_in_generate=False,
        )
        answer = tokens[0, inputs["input_ids"].shape[1] :]
        text = processor.tokenizer.decode(answer, skip_special_tokens=True).strip()
        return {"model": kind, "explanation": text}

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    batch_arguments(parser)
    run_batch(parser.parse_args(), load_predictor)


if __name__ == "__main__":
    main()

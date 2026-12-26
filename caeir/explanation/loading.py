"""Local LLaVA-1.5 LLaMA weights, modality projectors and language-only LoRA."""
import json
from copy import deepcopy
from pathlib import Path

import torch
from accelerate import init_empty_weights
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer

from ..utils.checkpoint import load_detector, read_weights
from .connector import Connector, Explainer


TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


TOWER = "model.vision_tower.vision_tower."


def base_config(base):
    raw = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if raw.get("model_type") not in {"llama", "llava", "llava_llama"} or "text_config" in raw:
        raise ValueError("Use a LLaMA-format LLaVA-1.5 base")
    return LlamaConfig.from_dict(raw)


def tensors(base, include):
    index = base / "model.safetensors.index.json"
    if index.exists():
        files = set(json.loads(index.read_text())["weight_map"].values())
    else:
        files = {"model.safetensors"}
    seen = set()
    for filename in sorted(files):
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("Invalid shard name")
        with safe_open(base / filename, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                if include(key):
                    if key in seen:
                        raise ValueError(f"Duplicate tensor: {key}")
                    seen.add(key)
                    yield key, shard.get_tensor(key)


def load_base(base, detector, device, dtype):
    config = base_config(base)
    tokenizer = LlamaTokenizer.from_pretrained(base, local_files_only=True)
    with init_empty_weights():
        language = LlamaForCausalLM(config)
    connector = Connector(config.hidden_size)
    expected = set(language.state_dict())
    state, tower, projections = {}, {}, {}
    prefixes = ("model.mm_projector.", "deepfake_projector.")
    if detector is not None:
        prefixes += (TOWER,)
    for key, value in tensors(base, lambda k: k in expected or k.startswith(prefixes)):
        if key in expected:
            state[key] = value.to(device=device, dtype=dtype)
        elif key.startswith(TOWER):
            tower[key.removeprefix(TOWER)] = value
        else:
            projections[key.removeprefix("model.")] = value
    language.load_state_dict(state, strict=True, assign=True)
    language.to(device=device, dtype=dtype).requires_grad_(False)
    if tower:
        detector.clip_vision_encoder.model.load_state_dict(tower, strict=True)
    return language, tokenizer, connector, projections


def load_projectors(connector, directory):
    path = directory / "projectors.safetensors"
    if path.is_file():
        state = load_file(str(path))
    else:
        raw = read_weights(directory / "non_lora_trainables.bin")
        state = {}
        for key, value in raw.items():
            key = key.removeprefix("base_model.model.").removeprefix("model.")
            state[key] = value
    connector.load_state_dict(state, strict=True)


def apply_lora(language, directory, trainable):
    if directory is None:
        config = LoraConfig(
            r=128,
            lora_alpha=256,
            lora_dropout=0.05,
            target_modules=TARGETS,
            bias="none",
            task_type="CAUSAL_LM",
        )
    else:
        config = LoraConfig.from_pretrained(str(directory), local_files_only=True)
    config.inference_mode = not trainable
    model = get_peft_model(language, config)
    if directory is not None:
        weights = load_file(str(directory / "adapter_model.safetensors"))
        expected = get_peft_model_state_dict(model, save_embedding_layers=False)
        if weights.keys() != expected.keys():
            raise ValueError("LoRA keys do not match the language model")
        set_peft_model_state_dict(model, weights)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if "lora_" not in name or ".layers." not in name:
                raise ValueError(f"Unexpected trainable language parameter: {name}")
            parameter.data = parameter.data.float()
    return model


def build_explainer(base, checkpoint, adapter=None, *, trainable=False, init_projectors=None):
    merged = getattr(base_config(base), "caeir_merged", False)
    if merged and (adapter is not None or trainable):
        raise ValueError("A merged CAEIR base is ready for inference without an adapter")
    if init_projectors is not None and (not trainable or adapter is not None):
        raise ValueError("Initial projectors are for training a new adapter")
    if not trainable and not merged and adapter is None:
        raise ValueError("Explanation inference requires an adapter")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    detector = load_detector(checkpoint, device)
    language, tokenizer, connector, projections = load_base(base, detector, device, dtype)
    if adapter is not None or init_projectors is not None:
        load_projectors(connector, adapter or init_projectors)
    elif merged:
        connector.load_state_dict(projections, strict=True)
    else:
        # An image-only LLaVA checkpoint supplies the frozen patch projection.
        # Its new evidence projection is trained alongside the language adapters.
        for name in ("mm_projector", "deepfake_projector"):
            part = {
                key.removeprefix(name + "."): value
                for key, value in projections.items()
                if key.startswith(name + ".")
            }
            if name == "mm_projector" and not part:
                raise ValueError("The base needs an image projector or an initial adapter")
            if part:
                getattr(connector, name).load_state_dict(part, strict=True)
    del projections
    connector.to(device)
    connector.mm_projector.requires_grad_(False)
    connector.deepfake_projector.requires_grad_(trainable)
    if not merged:
        language = apply_lora(language, adapter, trainable)
    if trainable:
        language.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return Explainer(detector, language, tokenizer, connector).train(trainable)


def save_adapter(model, directory):
    directory.mkdir(parents=True, exist_ok=False)
    config = deepcopy(model.language.peft_config["default"])
    config.base_model_name_or_path = None
    config.inference_mode = True
    config.save_pretrained(directory)
    weights = get_peft_model_state_dict(model.language, save_embedding_layers=False)
    save_file(weights, str(directory / "adapter_model.safetensors"))
    save_file(model.connector.state_dict(), str(directory / "projectors.safetensors"))

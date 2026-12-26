"""Project image patches and detector evidence into a LLaMA embedding sequence."""
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def evidence_tokens(logits, routes):
    """Return [batch, 5, 6] tokens ordered by decision, early, middle, late and mean."""
    if logits.ndim != 2 or logits.shape[1] != 2 or len(routes) != 9:
        raise ValueError("Expected two class logits and nine routing layers")
    if any(p.shape != (len(logits), 4) for p in routes):
        raise ValueError("Expected four expert probabilities per face and layer")
    routing = torch.stack(routes, dim=1).float()
    decision = F.pad(logits.float().softmax(-1), (0, 4)).unsqueeze(1)
    snapshots = torch.cat([routing[:, [0, 4, 8]], routing.mean(1, keepdim=True)], dim=1)
    return torch.cat([decision, F.pad(snapshots, (2, 0))], dim=1)


def projector(width, hidden):
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden))


class Connector(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.mm_projector = projector(1024, hidden)
        self.deepfake_projector = projector(6, hidden)

    def forward(self, vision, evidence):
        patches = self.mm_projector(vision[:, 1:].to(self.mm_projector[0].weight.dtype))
        tokens = self.deepfake_projector(evidence.to(self.deepfake_projector[0].weight.dtype))
        return patches, tokens


SYSTEM = (
    "A chat between a curious human and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the human's questions."
)
LABEL_PREFIX = re.compile(r"^The image looks (?:real|fake)\.", re.IGNORECASE)


class Explainer(nn.Module):
    def __init__(self, detector, language, tokenizer, connector):
        super().__init__()
        self.detector = detector.requires_grad_(False).eval()
        self.language = language
        self.tokenizer = tokenizer
        self.connector = connector

    def train(self, mode=True):
        super().train(mode)
        self.detector.eval()
        return self

    @torch.no_grad()
    def detect(self, images):
        vision = self.detector.clip_vision_encoder(images)
        logits, routes = self.detector(images, vision=vision)
        evidence = evidence_tokens(logits, routes)
        if not torch.isfinite(evidence).all():
            raise ValueError("Nonfinite detector evidence")
        return vision, evidence

    def _text(self, text, bos=False):
        embed = self.language.get_input_embeddings()
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if bos:
            ids.insert(0, self.tokenizer.bos_token_id)
        return embed(torch.tensor(ids, device=embed.weight.device, dtype=torch.long))

    def prompts(self, images, questions):
        if len(images) != len(questions):
            raise ValueError("Each question requires one image")
        vision, evidence = self.detect(images)
        patches, tokens = self.connector(vision, evidence)
        prefix = self._text(SYSTEM + " USER: ", bos=True)
        newline = self._text("\n")
        rows = []
        for image, bank, question in zip(patches, tokens, questions):
            question = question.replace("<image>", "").replace("<deepfake>", "").strip()
            if not question:
                raise ValueError("Empty question")
            suffix = self._text("\n" + question + " ASSISTANT:")
            rows.append(torch.cat([prefix, image.to(prefix), newline, bank.to(prefix), suffix]))
        return rows, evidence[:, 0, :2]

    def forward(self, images, dialogues, sample_weights, label_weight=6.0):
        prompts, _ = self.prompts(images, [dialogue[0][0] for dialogue in dialogues])
        embed = self.language.get_input_embeddings()
        sequences, labels, weights = [], [], []
        limit = min(2048, self.language.config.max_position_embeddings)
        for prompt, dialogue in zip(prompts, dialogues, strict=True):
            chunks = [prompt]
            labels_row = [-100] * len(prompt)
            weights_row = [0.0] * len(prompt)
            for turn, (question, answer) in enumerate(dialogue):
                if turn:
                    text = self._text(f" USER: {question} ASSISTANT:")
                    chunks.append(text)
                    labels_row.extend([-100] * len(text))
                    weights_row.extend([0.0] * len(text))
                ids = self.tokenizer.encode(answer, add_special_tokens=False)
                match = LABEL_PREFIX.match(answer)
                count = 0
                if match:
                    count = len(self.tokenizer.encode(match.group(), add_special_tokens=False))
                ids.append(self.tokenizer.eos_token_id)
                if len(labels_row) + len(ids) > limit:
                    raise ValueError(f"Example exceeds {limit} tokens including visual evidence")
                chunks.append(embed(torch.tensor(ids, device=images.device)))
                labels_row.extend(ids)
                weights_row.extend([label_weight] * count + [1.0] * (len(ids) - count))
            sequences.append(torch.cat(chunks))
            labels.append(torch.tensor(labels_row, device=images.device))
            weights.append(torch.tensor(weights_row, device=images.device))
        inputs = pad_sequence(sequences, batch_first=True)
        lengths = torch.tensor([len(s) for s in sequences], device=images.device)
        mask = torch.arange(inputs.size(1), device=images.device)[None, :] < lengths[:, None]
        result = self.language(inputs_embeds=inputs, attention_mask=mask.long(), use_cache=False)
        targets = pad_sequence(labels, batch_first=True, padding_value=-100)[:, 1:]
        scale = pad_sequence(weights, batch_first=True)[:, 1:]
        losses = F.cross_entropy(
            result.logits[:, :-1].float().transpose(1, 2), targets, reduction="none"
        )
        per_example = (losses * scale).sum(1) / scale.sum(1)
        return (per_example * sample_weights.to(per_example)).mean()

    @torch.inference_mode()
    def explain(self, image, question, max_new_tokens=96, beams=3):
        self.eval()
        rows, scores = self.prompts(image.unsqueeze(0), [question])
        inputs = rows[0].unsqueeze(0)
        if inputs.shape[1] + max_new_tokens > self.language.config.max_position_embeddings:
            raise ValueError("Prompt and requested response exceed the context window")
        generated = self.language.generate(
            inputs_embeds=inputs,
            attention_mask=torch.ones(inputs.shape[:2], dtype=torch.long, device=image.device),
            do_sample=False,
            num_beams=beams,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min(24, max_new_tokens),
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            pad_token_id=self.tokenizer.eos_token_id,
            use_cache=True,
        )
        # Only embeddings enter the decoder, so no text prompt IDs need to be stripped.
        text = self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        return text, scores[0].tolist()

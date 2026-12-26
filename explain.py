"""Generate a detector-conditioned explanation for a cropped face."""
import argparse
import json
from pathlib import Path

from caeir.datasets.faces import face
from caeir.explanation.loading import build_explainer
from caeir.utils.config import add_input_size


QUESTION = (
    "Describe the authenticity of the image based on the face, mouth, skin, eyebrows and eyes. "
    "Write three sentences. First state whether the face looks real or fake. "
    "Then describe visible facial evidence without inventing a manipulation method."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, help="Omit for a merged CAEIR base")
    parser.add_argument("--face", type=Path, required=True)
    add_input_size(parser)
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--beams", type=int, default=3)
    args = parser.parse_args()
    if min(args.beams, args.max_new_tokens) < 1:
        parser.error("Generation lengths and beam counts must be positive")
    image = face(args.face, args.input_size)
    model = build_explainer(args.base, args.checkpoint, args.adapter)
    device = next(model.detector.parameters()).device
    text, scores = model.explain(image.to(device), args.question, args.max_new_tokens, args.beams)
    print(json.dumps({"fake_probability": scores[1], "explanation": text}, ensure_ascii=False))


if __name__ == "__main__":
    main()

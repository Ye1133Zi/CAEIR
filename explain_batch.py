"""Generate CAEIR explanations for a question manifest."""
import argparse
from pathlib import Path

from caeir.datasets.faces import face
from caeir.explanation.loading import build_explainer
from caeir.explanation.records import batch_arguments, run_batch
from caeir.utils.config import add_input_size


def load_predictor(args):
    model = build_explainer(args.base, args.checkpoint, args.adapter)
    device = next(model.detector.parameters()).device

    def predict(path, question):
        text, scores = model.explain(
            face(path, args.input_size).to(device), question, args.max_new_tokens, args.beams
        )
        return {"fake_probability": scores[1], "explanation": text}

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    add_input_size(parser)
    batch_arguments(parser)
    run_batch(parser.parse_args(), load_predictor)


if __name__ == "__main__":
    main()

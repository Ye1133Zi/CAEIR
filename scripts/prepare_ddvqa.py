"""Convert DDVQA annotations to CAEIR training dialogues or inference questions."""
import argparse
import json
from pathlib import Path

from caeir.explanation.records import questions


def convert(args):
    output = []
    for row, _, answers in questions(args.data, args.image_root):
        if args.questions_only:
            output.append(row)
            continue
        if isinstance(answers, str):
            answers = [answers]
        if not isinstance(answers, list) or not answers:
            raise ValueError(f"Missing answers for {row['key']}")
        for index, answer in enumerate(answers):
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"Invalid answer for {row['key']}")
            output.append(
                {
                    "id": f"{row['key']}_{index}",
                    "image": row["image"],
                    "conversations": [
                        {"from": "human", "value": row["question"]},
                        {"from": "gpt", "value": answer.strip()},
                    ],
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        if args.questions_only:
            for row in output:
                print(json.dumps(row, ensure_ascii=False), file=stream)
        else:
            json.dump(output, stream, ensure_ascii=False, indent=2)
    print(f"Saved {len(output)} records to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--questions-only", action="store_true", help="Write inference JSONL")
    convert(parser.parse_args())


if __name__ == "__main__":
    main()

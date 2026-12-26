"""Question manifests shared by the local explanation runners."""
import json
from pathlib import Path


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix.lower() == ".jsonl":
            items = [json.loads(line) for line in stream if line.strip()]
        else:
            data = json.load(stream)
            items = data if isinstance(data, list) else [data]
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict) or not item:
            raise ValueError(f"Expected an object at record {index}")
        if "conversations" in item:
            turns = item["conversations"]
            if (
                not isinstance(turns, list)
                or len(turns) < 2
                or turns[0].get("from") != "human"
                or turns[1].get("from") != "gpt"
            ):
                raise ValueError(f"Invalid first dialogue turn at record {index}")
            text = turns[0]["value"].replace("<image>", "").replace("<deepfake>", "")
            yield f"{item.get('id', 'row')}_{index}", {
                "image": item["image"],
                "question": text,
                "answer": turns[1]["value"],
            }
            continue
        if "question" in item:
            key = item.get("key", item.get("id", index))
            if "ddvqa_key" in item and "question_id" in item:
                key = f"{item['ddvqa_key']}_{item['question_id']}"
                key += f"_{item.get('answer_idx', 0)}_{item.get('frame_idx', 0)}"
            yield str(key), item
            continue
        for key, value in item.items():
            if not isinstance(value, dict):
                raise ValueError(f"Invalid annotation for {key}")
            if "question" in value:
                # DDVQA test lists append a question number to each image ID.
                image, sep, _ = key.rpartition("_")
                default = {"image": image + ".jpg"} if sep else {}
                yield key, {**default, **value}
            else:
                if not value:
                    raise ValueError(f"Empty annotation for {key}")
                for number, pair in value.items():
                    yield f"{key}_{number}", {"image": key + ".jpg", **pair}


def questions(path, image_root):
    root = image_root.resolve()
    seen = set()
    for key, item in records(path):
        if not key.strip() or key in seen:
            raise ValueError(f"Missing or repeated question ID: {key}")
        seen.add(key)
        name, question = item.get("image"), item.get("question")
        if not isinstance(name, str) or Path(name).is_absolute():
            raise ValueError(f"Expected a relative image path for {key}")
        image = (root / name).resolve()
        if not image.is_relative_to(root) or not image.is_file():
            raise ValueError(f"Invalid image for {key}: {name}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Empty question for {key}")
        row = {"key": key, "image": name, "question": question.strip()}
        yield row, image, item.get("answer")
    if not seen:
        raise ValueError("Empty question list")


def batch_arguments(parser):
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--beams", type=int, default=3)


def run_batch(args, load_predictor):
    if min(args.max_new_tokens, args.beams) < 1:
        raise ValueError("Generation lengths and beam counts must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = list(questions(args.data, args.image_root))
    predict = load_predictor(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for row, image, _ in rows:
            answer = predict(image, row["question"])
            text = json.dumps({**row, **answer}, ensure_ascii=False, allow_nan=False)
            print(text, file=stream, flush=True)
    print(f"Saved {len(rows)} predictions to {args.output}")

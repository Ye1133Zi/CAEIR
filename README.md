# CAEIR

CAEIR detects facial manipulation in images and videos. It supports detector training, single-face inference, video evaluation and optional [natural-language explanations](#natural-language-explanations).

## Installation

The installation example assumes Python 3.10 with PyTorch 2.1.2 and torchvision 0.16.2 installed.

```bash
python -m pip install -r requirements.txt
python -m pip install packaging ninja
python -m pip install --no-build-isolation flash-attn==2.5.7 mamba-ssm==2.2.4
```

The [FlashAttention](https://github.com/Dao-AILab/flash-attention) and [Mamba](https://github.com/state-spaces/mamba) repositories include platform-specific build instructions.

## Check the installation

```bash
python scripts/check_env.py
python -m unittest discover -s tests -p 'test_checkpoint.py' -v
```

Both checks run without a dataset or detector weights. The environment check also supports `--require-cuda`.

## Score one face

```bash
python inference.py --checkpoint runs/model/last.pth --face data/face.png
```

Given a cropped face and a CAEIR checkpoint, the command prints the predicted probability of manipulation (`fake_probability`).

## Face cropping and online self-blending

The examples below run from the CAEIR root on Linux. Prepared face pairs and evaluation tensors can go directly into training or evaluation without SBI.

Face cropping and online self-blending use the [official implementation](https://github.com/mapooon/SelfBlendedImages) of [SBI](https://arxiv.org/abs/2204.08376) ([license](https://github.com/mapooon/SelfBlendedImages/blob/master/LICENSE)).

```bash
git clone https://github.com/mapooon/SelfBlendedImages.git third_party/SelfBlendedImages
git -C third_party/SelfBlendedImages checkout 9fe4efe1192cb7448fb51a2b97a54e1312188160
python -m pip install -r requirements.txt -r requirements-sbi.txt
```

The preparation scripts and `train.py --ffpp` accept `--sbi-root /path/to/SelfBlendedImages` for an existing checkout. The first run may download RetinaFace weights to the PyTorch cache. Building dlib from source requires CMake and a C++ compiler.

### FaceForensics++ C23

This example uses the original YouTube C23 videos and official training split from [FaceForensics++](https://github.com/ondyari/FaceForensics) with the [81-point landmark predictor](https://github.com/codeniko/shape_predictor_81_face_landmarks).

```text
data/FaceForensics++/
  train.json
  original_sequences/youtube/c23/videos/
    000.mp4
    001.mp4
    ...
weights/shape_predictor_81_face_landmarks.dat
```

```bash
python -m scripts.prepare_ffpp --ffpp data/FaceForensics++ \
  --predictor weights/shape_predictor_81_face_landmarks.dat
```

The script processes videos listed in `train.json` and creates `frames/`, `landmarks/` and `retina/` beside `videos/`. Existing SBI outputs with this layout are ready for training.

## Train

The online self-blending example uses preprocessed FF++ data and CLIP ViT-L/14 336 vision weights.

```bash
python train.py --config configs/caeir.yaml --ffpp data/FaceForensics++ \
  --vision-tower weights/vision_tower.pth --output runs/model
```

The detector checkpoint is saved as `runs/model/last.pth`. Additional options are listed in [the training configuration](configs/caeir.yaml) and `python train.py --help`.

### Prepared pairs

For prepared pairs, `--pairs data/train/pairs.csv` replaces `--ffpp data/FaceForensics++`. Image paths are relative to the CSV directory.

```csv
real,fake
real/001.png,fake/001.png
```

## Evaluate videos

### Detector weights

[Baidu Netdisk](https://pan.baidu.com/s/1tdSXGbawIDavGW_ikU-0cQ?pwd=sqht) · Access code `sqht`

The examples use `runs/model/last.pth`. The `--checkpoint` option also accepts the downloaded file’s original path.

### Celeb-DF v2

The [Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics) example uses this directory layout.

```text
data/Celeb-DF-v2/
  List_of_testing_videos.txt
  Celeb-real/
  Celeb-synthesis/
  YouTube-real/
```

```bash
python -m scripts.prepare_videos --celeb-df data/Celeb-DF-v2 --output data/test
```

The converter reads the listed paths and also accepts videos in a `videos/` subdirectory of each category. It converts the official labels (1 for real) to CAEIR labels (1 for fake).

### Other video collections

Video paths are relative to the CSV directory. Label 0 means real and 1 means fake.

```csv
video_id,path,label
00001,real/001.mp4,0
00002,fake/002.mp4,1
```

```bash
python -m scripts.prepare_videos --manifest data/videos.csv --output data/test
```

Both input modes write evaluation tensors to a new directory. ROC AUC requires both real and fake videos.

### Score prepared videos

The evaluator accepts the following files from the converter or an existing collection.

```text
data/
  test/
    labels.pt
    00001.pt
    00002.pt
```

The file `labels.pt` maps video IDs to labels, for example `{"00001": 0, "00002": 1}`. Each video file contains a dictionary with two fields.

| Key | Format |
| --- | --- |
| `tensor` | RGB face crops in a PyTorch tensor of shape `[N, 3, H, W]`, either uint8 or floats in [0, 1] |
| `idx_list` | N nondecreasing integer frame indices. Faces in the same frame share an index. |

```bash
python evaluate.py --checkpoint runs/model/last.pth --labels data/test/labels.pt --scores scores.csv
```

The command reports video and face-crop ROC AUC. The optional `--scores` argument saves per-video predictions to a new CSV file.

## Natural-language explanations

The explanation module uses a local [LLaVA-1.5](https://github.com/haotian-liu/LLaVA) model and a compatible CAEIR checkpoint.

```bash
python -m pip install -r requirements-explanation.txt
python scripts/check_env.py --explanation
```

### Explain one cropped face

The `--adapter` argument points to the trained adapter directory.

```bash
python explain.py --base weights/llava --checkpoint runs/model/last.pth \
  --adapter adapters/face --face data/face.png
```

The JSON output contains `fake_probability` and `explanation`. An optional `--question` sets a custom question. Generated explanations may be inaccurate.

### DDVQA conversion

[M2F2-Det’s DDVQA instructions](https://github.com/CHELSEA234/M2F2_Det#11-dataset) and the [DD-VQA project](https://github.com/Reality-Defender/Research-DD-VQA) describe the data and splits.

The converter reads DDVQA annotations grouped by image or individual question records. An image ID such as `0001` maps to `0001.jpg` under the image root. Each reference answer becomes a training example. For existing dialogues it extracts the first question and answer.

```bash
python -m scripts.prepare_ddvqa --data data/ddvqa/annotations.json \
  --image-root data/ddvqa/images --output data/ddvqa/train.json
python -m scripts.prepare_ddvqa --data data/ddvqa/test.jsonl --questions-only \
  --image-root data/ddvqa/test --output data/ddvqa/questions.jsonl
```

### LoRA fine-tuning

Existing LLaVA conversations can go directly into training. The example initializes the projectors separately. Training can also initialize them directly when `--init-projectors` is omitted.

```bash
python -m scripts.initialize_projector --base weights/llava --output adapters/init
python train_lora.py --base weights/llava --checkpoint runs/model/last.pth \
  --data data/ddvqa/train.json --image-root data/ddvqa/images \
  --init-projectors adapters/init --output adapters/face
```

### Merge an adapter

The merged directory serves as `--base` for single-image and batch inference without `--adapter`. The detector checkpoint stays separate.

```bash
python -m scripts.merge_lora --base weights/llava --adapter adapters/face --output weights/merged
python explain.py --base weights/merged --checkpoint runs/model/last.pth --face data/face.png
```

### Batch explanations

Each JSONL line pairs an image with a question. The output retains the question ID and adds the predicted probability and explanation.

```json
{"key":"q1","image":"face.jpg","question":"What visual details support your assessment?"}
```

```bash
python explain_batch.py --base weights/merged --checkpoint runs/model/last.pth \
  --data data/ddvqa/questions.jsonl --image-root data/ddvqa/test --output outputs/caeir.jsonl
```

### Other vision-language models

The same questions work with local Transformers checkpoints for LLaVA-1.5, Qwen2.5-VL and InternVL3.5. This runner generates text only. The example uses a separate environment with PyTorch and torchvision installed.

```bash
python -m pip install -r requirements-vlm.txt
python explain_vlm.py --model weights/qwen2.5-vl \
  --data data/ddvqa/questions.jsonl --image-root data/ddvqa/test --output outputs/qwen.jsonl
```

## Acknowledgments

The LoRA fine-tuning workflow for the explanation module draws on [M2F2-Det](https://github.com/CHELSEA234/M2F2_Det) ([MIT notice](licenses/M2F2-Det.txt)). We also thank the authors of [CLIP](https://github.com/openai/CLIP) and [timm](https://github.com/huggingface/pytorch-image-models).

# Preparing Evaluation Datasets

This guide lists where each evaluation dataset comes from and how to arrange it for the scripts in
[`eval/`](.). Several benchmarks download automatically. For the others you only need to download the
files once and pass their paths on the command line.

| Benchmark | What you need to download | Used by |
|---|---|---|
| FINER-CompreCap | Nothing (images are in the HF dataset) | `finer_benchmarks/inference.py` |
| FINER-DOCCI | DOCCI images | `finer_benchmarks/inference.py` |
| POPE / RePOPE | Annotation JSONs + COCO val2014 images | `pope_repope_dash/run_pope_repope.py` |
| DASH-B | Nothing (auto-downloaded) | `pope_repope_dash/run_dash.py` |
| HaloQuest | Nothing to score our answers; images only to generate new answers | `haloquest/eval/eval.sh` |
| MMHal-Bench | Nothing to score our answers; images only to generate new answers | `mmhal/eval/eval_mmhal.sh` |
| VLMEvalKit suites | Nothing (auto-downloaded) | `VLMEvalKit/run.py` |

> **Storage tip.** COCO val2014 (~6.6 GB) and DOCCI (~7.6 GB) are large, and Hugging Face / VLMEvalKit
> caches grow quickly. Point the caches to a large scratch disk instead of your home directory:
>
> ```bash
> export HF_HOME=/path/to/scratch/hf_cache
> export LMUData=/path/to/scratch/LMUData   # VLMEvalKit dataset cache (default: ~/LMUData)
> ```

---

## FINER benchmarks

### FINER-CompreCap

Hosted at [`xiaorui638/finer-comprecap`](https://huggingface.co/datasets/xiaorui638/finer-comprecap) with
images embedded, so `inference.py` loads everything through `datasets.load_dataset`. No manual download is
needed.

Splits: `multi_obj`, `multi_attr`, `multi_rel`, `wh`.

```bash
cd eval/finer_benchmarks
python inference.py --model_type qwen2_5_vl --model xiaorui638/FINER-Qwen2_5-VL-7B \
  --hf_dataset xiaorui638/finer-comprecap --hf_split multi_obj --out preds.csv
```

### FINER-DOCCI

The annotations are hosted at
[`xiaorui638/finer-docci`](https://huggingface.co/datasets/xiaorui638/finer-docci) (same four splits). Due to
the dataset's scale and the DOCCI license, the `image` column only stores the DOCCI file name (e.g.
`test_00000.jpg`), so you need to download the images from the official
[DOCCI release](https://google.github.io/docci/):

```bash
wget https://storage.googleapis.com/docci/data/docci_images.tar.gz   # ~7.6 GB
tar -xzf docci_images.tar.gz                                         # creates images/
```

Then pass the folder that directly contains `test_*.jpg` files:

```bash
python inference.py --model_type qwen2_5_vl --model xiaorui638/FINER-Qwen2_5-VL-7B \
  --hf_dataset xiaorui638/finer-docci --hf_split multi_obj \
  --images /path/to/docci/images --out preds.csv
```

---

## POPE / RePOPE

`run_pope_repope.py` needs two inputs:

1. **Annotations** (`--ann_dir`): one folder containing the six files below. The
   [RePOPE repository](https://github.com/YanNeu/RePOPE/tree/main/annotations) provides all of them (the
   original POPE files and the relabeled RePOPE files):

   ```text
   <ann_dir>/
   ├── coco_pope_random.json        coco_repope_random.json
   ├── coco_pope_popular.json       coco_repope_popular.json
   └── coco_pope_adversarial.json   coco_repope_adversarial.json
   ```

   ```bash
   git clone https://github.com/YanNeu/RePOPE.git
   # --ann_dir RePOPE/annotations
   ```

   Each file is JSON Lines (one `{"question_id", "image", "text", "label"}` object per line), despite the
   `.json` extension. Missing files are skipped with a warning, so you can also evaluate only POPE or only
   RePOPE.

2. **COCO val2014 images** (`--coco_images`):

   ```bash
   wget http://images.cocodataset.org/zips/val2014.zip   # ~6.6 GB
   unzip val2014.zip                                     # creates val2014/
   ```

   You can pass either the folder that contains `val2014/` or `val2014/` itself; the script checks both.

```bash
cd eval/pope_repope_dash
python run_pope_repope.py --model_type qwen25vl \
  --ann_dir /path/to/RePOPE/annotations --coco_images /path/to/coco --out_dir out/
```

## DASH-B

No preparation needed. `run_dash.py` loads [`YanNeu/DASH-B`](https://huggingface.co/datasets/YanNeu/DASH-B)
from Hugging Face on first run.

---

## HaloQuest

**Scoring our released answers** needs nothing extra. The question file
[`haloquest/haloquest-eval.jsonl`](haloquest/haloquest-eval.jsonl) (606 questions) is included in this repo.
It is converted from `haloquest-eval.csv` in the
[official HaloQuest repository](https://github.com/google/haloquest).

**Generating answers for a new model**: the image of each question is listed by name in the `image` field of
`haloquest-eval.jsonl`, and the download URL is in the `url` column of the official
[`haloquest-eval.csv`](https://github.com/google/haloquest/blob/main/haloquest-eval.csv). Write one JSON
object per line, keyed by the same `question_id`:

```json
{"question_id": 0, "text": "<model answer>"}
```

## MMHal-Bench

**Scoring our released answers** needs nothing extra. Each file in [`mmhal/answers/`](mmhal/answers)
already contains the question, the ground-truth answer and the image labels used by the judge.

**Generating answers for a new model**: download the benchmark from
[`Shengcao1006/MMHal-Bench`](https://huggingface.co/datasets/Shengcao1006/MMHal-Bench). Start from its
`response_template.json` (96 questions; images in `images/` or `test_data.zip`) and fill in the
`model_answer` field of each entry. Keep the original order, since the per-type scores rely on it.

---

## VLMEvalKit suites

AMBER, HallusionBench, CRPE_RELATION, MMStar, TextVQA, ChartQA, MMVP, NaturalBench and VStarBench are
downloaded automatically by VLMEvalKit on first use into `$LMUData` (default `~/LMUData`). Set `LMUData` to a
large disk before running (see the storage tip above). See the
[VLMEvalKit docs](https://github.com/open-compass/VLMEvalKit) for details.

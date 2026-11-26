# KCAL

Knowledge-Guided Cross-Modal Adaptive Learning for Multimodal Sentiment Analysis.

This repository provides the complete KCAL model for CMU-MOSI, CMU-MOSEI, and CH-SIMS.

- **HK-TSA**: Hierarchical Knowledge-Guided Text Semantic Alignment
- **KM-BiAML**: Knowledge-Modulated Bidirectional Adaptive Multimodal Learning
- **BCMI**: Bidirectional Cross-Modal Interaction unit within KM-BiAML

The training objective is mean squared error (MSE).

## Requirements

Python 3.11 and PyTorch. Install the listed dependencies with:

```bash
pip install -r requirements.txt
```

## Datasets

The [CMU Multimodal SDK](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK) provides the official access and processing workflow for CMU-MOSI and CMU-MOSEI. Its maintainers distribute processed features rather than raw videos.

For ready-to-use processed feature files for all three datasets, see the dataset section of [MMSA](https://github.com/thuiar/MMSA#2-datasets). It links to the [Google Drive feature package](https://drive.google.com/drive/folders/1A2S4pqCHryGmiqnNSPLv7rEg63WvjCSk?usp=sharing) and [Baidu Netdisk](https://pan.baidu.com/s/1a1bDX5htPsZjsRyHcvCKHw?pwd=qq0b). The Baidu access code is `qq0b`. Use the unaligned features expected by the provided configurations:

- CMU-MOSI: `MOSI/Processed/unaligned_50.pkl`
- CMU-MOSEI: `MOSEI/Processed/unaligned_50.pkl`
- CH-SIMS: `SIMS/Processed/unaligned_39.pkl`

Place these files under `data/mosi/`, `data/mosei/`, and `data/sims/`, respectively, or pass another location using `--data_path`.

## Affective knowledge

KCAL uses offline LLM-extracted knowledge. Following the paper's procedure, Qwen-Max receives each transcript without its ground-truth sentiment label and produces three structured fields: **Cue**, **Reason**, and **Prediction**. The extraction settings are temperature `0.3` and a maximum output length of `512` tokens; the prompt and output schema are shown in Figure 8 of the paper. The generated text is stored as JSON and tokenized with the same text encoder used by the dataset configuration.

This repository currently loads pre-generated knowledge from a JSON file or a token cache (`.pt`); it does not call the LLM API. Knowledge files are not included here. The SIMS configuration points to the author's local checkpoint at `/root/autodl-tmp/models/bert-base-chinese`; change `bert_pretrained` in `configs/sims.yaml` or override it with `--bert_pretrained` if your checkpoint is elsewhere.

## Training

Run from the repository root:

```bash
python train.py --config_file configs/mosi.yaml --gpu_id 0
python train.py --config_file configs/mosei.yaml --gpu_id 0
python train.py --config_file configs/sims.yaml --gpu_id 0
```

Use `--gpu_id -1` for CPU. Optional overrides include `--data_path`, `--knowledge_tokens_path`, `--knowledge_path`, `--bert_pretrained`, and `--seed`.

The configurations use 4 KM-BiAML layers for MOSI and SIMS, 6 for MOSEI, hidden dimension 256, and random seed 7. MOSEI uses early stopping with patience 10. The best checkpoint is selected by validation MAE; test metrics for that epoch are recorded in `training_results.json`.

## Acknowledgments

Data loading and evaluation utilities draw on [MMSA](https://github.com/thuiar/MMSA); shared transformer utilities draw on [pytorch-vit](https://github.com/gupta-abhay/pytorch-vit). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and license details.

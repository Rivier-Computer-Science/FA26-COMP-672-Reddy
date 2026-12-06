# Contextual vs. Lexical Representations for Multi-Class Emotion Classification in Social Media Text<br><sub><em>A Controlled Ablation of Pretrained DistilBERT Fine-Tuning vs. TF-IDF in PyTorch</em></sub>

**Reference Textbook:** Daniel Jurafsky and James H. Martin, _Speech and Language Processing_ (3rd ed., August 2026 draft), Chapters 2, 4, 6, 7, 9, and 11.

---

## 1. Project Overview & Experimental Question

This project investigates transfer learning and representation adaptation for five-class emotion recognition on English Reddit comments (`Joy`, `Anger`, `Sadness`, `Fear`, `Neutral`).

- **Experimental Question:** _Does adapting a pretrained contextual Transformer (`distilbert-base-uncased`) outperform a tuned lexical baseline (`TF-IDF + Logistic Regression`) on short social media comments, and how much does unfreezing the top two Transformer layers improve Macro F1 relative to training compute and inference latency?_
- **Pre-Test Success Criterion:** Achieving at least a `+0.08` Macro F1 gain over the TF-IDF baseline on the held-out test set with non-overlapping 95% paired bootstrap confidence intervals.
- **Empirical Finding Summary:** Feature extraction (`Frozen DistilBERT`, `0.5258 ± 0.0063` Macro F1) underperformed the lexical baseline (`0.6439` Macro F1) by `-0.1101` (`95% CI: [-0.1362, -0.0859]`), showing that unadapted `[CLS]` embeddings from masked language modeling do not directly separate affective states. Unfreezing the top two Transformer encoder layers (`Top-2 Unfrozen DistilBERT`, `0.6670 ± 0.0111` Macro F1) yielded a `+0.1405` gain over `Frozen` (`95% CI: [+0.1180, +0.1617]`) and a statistically significant `+0.0303` Macro F1 improvement over `TF-IDF + Logistic Regression` (`95% CI: [+0.0107, +0.0504]`), including a `+23.6` point F1 jump on the minority `Fear` class (`0.4044 -> 0.6404`).

---

## 2. Repository Structure

```text
FA26-COMP-672-Reddy/
├── README.md                                      # Project documentation, setup, and reproduction guide
├── pyproject.toml                                 # PEP 621 project metadata & src package configuration
├── uv.lock                                        # Exact locked dependency versions & hashes for uv
├── requirements.txt                               # Standard pip dependency specification
├── .gitignore                                     # Excludes .venv/, cache files, raw CSVs, and .pt weights
├── data/
│   └── processed/
│       ├── dataset_summary.txt                    # Deterministic mapping table, retention stats, and class counts
│       ├── data_train.csv                         # Generated training split (official train partition, filtered)
│       ├── data_validation.csv                    # Generated validation split (official dev partition, filtered)
│       └── data_test.csv                          # Generated held-out test split (n = 3,127 comments)
├── src/
│   ├── prepare_data.py                            # Step 1: GoEmotions ingestion, deterministic 5-class mapping & leak checks
│   ├── baseline.py                                # Step 2: TF-IDF (1,2)-gram + balanced Logistic Regression tuning & test eval
│   ├── dataset.py                                 # Step 3a: WordPiece tokenizer wrapper, boundary checks & inverse class weights
│   ├── model.py                                   # Step 3b: Hybrid DistilBERT + MLP head ('frozen' and 'top2' ablation modes)
│   ├── train.py                                   # Step 4: Multi-seed training loop (seeds 42, 100, 2026) & hardware logging
│   ├── evaluate.py                                # Step 5: Locked test evaluation, 1,000-iter paired bootstrap & error mining
│   └── plot_results.py                            # Step 6: Publication-ready figure generation script (300 DPI)
└── outputs/
    ├── baseline/
    │   ├── metrics_baseline.json                  # Baseline validation tuning logs, test metrics & latency
    │   └── predictions_baseline_test.csv          # Verifiable baseline test predictions keyed by GoEmotions ID
    ├── distilbert/
    │   ├── training_summary.json                  # Multi-seed validation metrics, GPU memory & runtime logs
    │   ├── test_evaluation_summary.json           # Held-out test metrics, confusion matrices & bootstrap 95% CIs
    │   ├── predictions_distilbert_test.csv        # Verifiable DistilBERT test predictions, probabilities & diagnostic flags
    │   └── failure_analysis_candidates.csv        # Extracted successes and categorized failures for qualitative inspection
    └── figures/
        ├── fig1_training_curves.png               # Validation loss & Macro F1 trajectories across epochs (Mean ± 1 SD)
        ├── fig2_model_comparison.png              # Held-out test Macro F1 comparison bar chart
        └── fig3_confusion_matrices.png            # Normalized and raw count confusion matrices (Frozen vs. Top-2)
```

---

## 3. Environment Setup & Hardware Specifications

### Software Requirements

- **Python:** `3.10+`
- **Dependency Files:** `pyproject.toml`, `uv.lock` (exact lockfile), and `requirements.txt`
- **Core Libraries:** `torch>=2.1.0`, `transformers>=4.38.0`, `datasets>=2.18.0`, `scikit-learn>=1.4.0`, `pandas>=2.1.0`, `numpy>=1.26.0`, `matplotlib>=3.8.0`

1. **Clone the repository and navigate to the project root:**

   ```bash
   git clone https://github.com/Rivier-Computer-Science/FA26-COMP-672-Reddy.git
   cd FA26-COMP-672-Reddy
   ```

2. **Install dependencies using either `uv` (recommended) or standard `venv` + `pip`:**
   - **Option A — Using `uv` (reproduces exact `uv.lock` environment):**
     ```bash
     uv sync --frozen
     ```
   - **Option B — Using standard `venv` and `pip`:**
     ```bash
     python -m venv .venv
     source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1
     pip install -e .                 # Or: pip install -r requirements.txt
     ```

### Hardware & Runtime Profile

- **Data Preparation & TF-IDF Baseline:** Executed on local CPU (`< 15 seconds` total runtime; baseline inference latency `< 2 ms` per 100 comments).
- **DistilBERT Multi-Seed Training & Evaluation:** Executed on a single **NVIDIA Tesla T4 GPU (16 GB VRAM)** via Google Colab:
  - `Frozen DistilBERT` (`99,077` trainable params / `0.15%`): `237.99s` average per 4-epoch seed (`338.19 MB` peak VRAM; `180.35 ms` per 100 test comments).
  - `Top-2 Unfrozen DistilBERT` (`14,274,821` trainable params / `21.48%`): `357.18s` average per 4-epoch seed (`627.93 MB` peak VRAM; `185.50 ms` per 100 test comments).

### Running on Google Colab (T4 GPU)

To reproduce the DistilBERT multi-seed training and evaluation on a free Google Colab T4 GPU:

1. Open a new Google Colab notebook and select **Runtime → Change runtime type → T4 GPU**.
2. Clone the repository and install dependencies in a notebook cell:
   ```python
   !nvidia-smi  # Confirm Tesla T4 GPU is active
   !git clone https://github.com/Rivier-Computer-Science/FA26-COMP-672-Reddy.git
   %cd FA26-COMP-672-Reddy
   !pip install -q -r requirements.txt
   ```
3. Run the deterministic data preparation, baseline, training, evaluation, and plotting pipeline:
   ```python
   !python src/prepare_data.py
   !python src/baseline.py
   !python -m src.train
   !python -m src.evaluate
   !python -m src.plot_results
   ```

---

## 4. Data Provenance & Deterministic Preprocessing Rules

- **Source Dataset:** Hugging Face `google-research-datasets/go_emotions`, configuration **`simplified`** (Demszky et al., 2020; CC-BY-4.0 / Apache-2.0 research release), preserving the official pre-defined `train`, `validation`, and `test` partitions.
- **Leakage Prevention:** Official split boundaries are strictly preserved and verified via set-disjointness assertions on unique comment `id`s (`assert train_ids.isdisjoint(val_ids)` and `isdisjoint(test_ids)`). All vocabulary fitting, class-weight calculations, and hyperparameter selections occur strictly on `train` and `validation`.
- **Deterministic 5-Class Mapping (`RAW_ID_TO_TARGET`):**
  - **Target 0 (`Joy`):** `1` (`amusement`), `13` (`excitement`), `17` (`joy`), `20` (`optimism`), `21` (`pride`), `23` (`relief`)
  - **Target 1 (`Anger`):** `2` (`anger`), `3` (`annoyance`), `10` (`disapproval`), `11` (`disgust`)
  - **Target 2 (`Sadness`):** `9` (`disappointment`), `12` (`embarrassment`), `16` (`grief`), `24` (`remorse`), `25` (`sadness`)
  - **Target 3 (`Fear`):** `14` (`fear`), `19` (`nervousness`)
  - **Target 4 (`Neutral`):** `27` (`neutral`)
  - **Excluded (`Unmapped`):** `0` (`admiration`), `4` (`approval`), `5` (`caring`), `6` (`confusion`), `7` (`curiosity`), `8` (`desire`), `15` (`gratitude`), `18` (`love`), `22` (`realization`), `26` (`surprise`)
- **Multi-Label & Imbalance Rules:** Comments with multiple raw labels are retained **if and only if** all labels map to the exact same target class; cross-category multi-labels or combinations with unmapped/neutral labels are discarded. `Neutral` is retained only when `[27]` is the sole annotation. Validation and test sets remain unresampled (`n = 3,127` test comments), while training imbalance is mitigated via inverse-frequency class weights in `nn.CrossEntropyLoss(weight=...)` and `class_weight="balanced"`.

---

## 5. Execution Order & Reproduction Commands

Run the following scripts in exact sequence from the repository root directory with your virtual environment activated _(if using `uv` without activating `.venv`, prefix each command with `uv run`, e.g., `uv run python -m src.train`)_:

```bash
# Step 1: Download GoEmotions ('simplified'), apply deterministic 5-class rules, and write summary audit
python src/prepare_data.py

# Step 2: Tune TF-IDF (1,2)-gram + Logistic Regression on validation and run locked test evaluation
python src/baseline.py

# Step 3: Verify DistilBERT model shapes, parameter counts, and boundary-case handling
python -m src.model

# Step 4: Train Frozen and Top-2 Unfrozen DistilBERT across seeds [42, 100, 2026]
python -m src.train

# Step 5: Evaluate best checkpoints on locked test set, run 1,000-iter bootstrap CIs & extract failures
python -m src.evaluate

# Step 6: Regenerate Figures 1, 2, and 3 (300 DPI)
python -m src.plot_results
```

### Pretrained Model & Hyperparameter Configuration

- **Pretrained Checkpoint:** `distilbert-base-uncased` (`revision="main"`, WordPiece vocabulary size `30,522`)
- **Architecture:** `DistilBERT [CLS] (768) -> Linear(768, 128) -> ReLU -> Dropout(0.2) -> Linear(128, 5)`
- **Hyperparameters:** `max_length = 64`, `batch_size = 32`, `epochs = 4`, `optimizer = AdamW(weight_decay=0.01)`, `lr = 1e-3` (`frozen`) / `5e-5` (`top2`), `seeds = [42, 100, 2026]`
- **Saved Weights:** Individual seed checkpoints (`outputs/distilbert/<mode>_seed<seed>/best_model.pt`) are excluded from Git tracking due to file size limits (`~268 MB` each) and are deterministically reproduced by Step 4.

---

## 6. Key Experimental Results & Visual Diagnostics

Evaluated on the locked held-out test split (`n = 3,127` comments; `0` truncated at `max_length = 64`):

| Model                                    |   Trainable Params    | Test Macro F1 (Mean ± SD) | Test Accuracy (Mean ± SD) | `Fear` F1 (`n=80`) | Inference Latency (ms / 100) |
| :--------------------------------------- | :-------------------: | :-----------------------: | :-----------------------: | :----------------: | :--------------------------: |
| **TF-IDF (1,2)-gram + LogReg (`C=1.0`)** |        125,005        |         `0.6439`          |         `0.6869`          |      `0.5967`      |         `0.0389 ms`          |
| **Frozen DistilBERT + MLP**              |   99,077 (`0.15%`)    |     `0.5258 ± 0.0063`     |     `0.5821 ± 0.0087`     |      `0.4044`      |         `180.35 ms`          |
| **Top-2 Unfrozen DistilBERT + MLP**      | 14,274,821 (`21.48%`) |   **`0.6670 ± 0.0111`**   |   **`0.6915 ± 0.0109`**   |    **`0.6404`**    |         `185.50 ms`          |

- **Paired Bootstrap Significance (`1,000` comment-level resamples, Seed 42):**
  - `Top-2 Unfrozen` vs. `Frozen DistilBERT`: **`+0.1405` Macro F1** (`95% CI: [+0.1180, +0.1617]`, significant).
  - `Top-2 Unfrozen` vs. `TF-IDF Baseline`: **`+0.0303` Macro F1** (`95% CI: [+0.0107, +0.0504]`, significant).
  - `Frozen DistilBERT` vs. `TF-IDF Baseline`: **`-0.1101` Macro F1** (`95% CI: [-0.1362, -0.0859]`, unadapted `[CLS]` underperforms lexical n-grams).

### Model Comparison & Validation Progression

![Held-Out Test Macro F1 Comparison](outputs/figures/fig2_model_comparison.png)

![Validation Loss and Macro F1 Curves](outputs/figures/fig1_training_curves.png)

### Confusion Matrix Shift (`Frozen` vs. `Top-2 Unfrozen`, Seed 42)

![Confusion Matrices](outputs/figures/fig3_confusion_matrices.png)

---

## 7. Acknowledgments & Attribution

- **Course Material:** Problem formulation, subword tokenization, linear classification, Transformer self-attention, and transfer learning design follow Jurafsky & Martin, _Speech and Language Processing_ (3rd ed., Aug 2026 draft).
- **External Libraries & Datasets:** Built using PyTorch, Hugging Face `transformers` and `datasets`, `scikit-learn`, `pandas`, `numpy`, and `matplotlib`. Dataset sourced from Google Research's GoEmotions release (Demszky et al., 2020).
- **Generative AI Assistance Disclosure:** Used Google Gemini for boilerplate code and related debugging.

---

## 8. Author

Vinay Reddy  
FA26-COMP-672 Speech and Language Processing Final Project

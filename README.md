# Deep Past Initiative: Akkadian to English Translation

This repository contains my solution for the Deep Past Initiative: Machine Translation Kaggle competition. The goal of this project is to translate ancient Akkadian transliterations into English using state-of-the-art sequence-to-sequence language models.

This notebook achieved a Public Score of 34.4 and a Private Score of 34.8, leveraging a heavily optimized 3-model ensemble of ByT5 models with advanced generation strategies.

## The Approach: 3-Model ByT5 Ensemble

Akkadian is a complex, low-resource language. To maximize translation quality and robustness, this solution doesn't rely on a single model. Instead, it uses an ensemble of three fine-tuned ByT5 models:

byt5-akkadian-optimized-34x

byt5-akkadian-model

byt5-akkadian-mbr

## Minimum Bayes Risk (MBR) Decoding

A mathematical approach to selecting the perfect translation.

Standard beam search often suffers from generating generic or "safe" text. To counter this, I implemented a highly optimized Minimum Bayes Risk (MBR) Selector.

Instead of just taking the most likely sequence from a single model, the engine generates a massive pool of candidate translations (up to 48 candidates per sample) across all three models using a mix of:

Beam Search (12 beams, 6 candidates) for high-probability structures.

Multinomial Sampling (Top-p: 0.90, Temp: 0.70) to inject lexical diversity.

The Math Behind the Magic:
The MBR selector evaluates the expected utility of every candidate against every other candidate in the pool. It mathematically searches for the candidate $x^*$ that maximizes the expected score under a weighted geometric metric:


$$Score(x, y) = (\text{chrF} + \epsilon)^{\alpha} \times (\text{BLEU} + \epsilon)^{\beta}$$


Where $\alpha = 0.8$ (favoring the character-level stability of chrF) and $\beta = 0.2$ (incorporating BLEU for exact word matching). This ensures the final chosen translation is the "consensus" translation among the diverse models!

## Advanced Preprocessing & Postprocessing

Working with transliterated cuneiform requires extreme attention to detail. This pipeline includes:

Logogram Hinting: Extracts deterministic commodity logograms (e.g., KÙ.BABBAR $\rightarrow$ silver, AN.NA $\rightarrow$ tin) and appends them as contextual hints to the ByT5 input.

Fraction Normalization: Mathematically canonicalizes messy decimal representations into exact textual fractions (e.g., 0.8333 $\rightarrow$ ⅚).

Gap Unification: Uses Regex to map the dozens of ways scholars denote broken tablet sections (e.g., ..., [ x ], <break>) into a unified <gap> token, preventing the model from hallucinating.

## Hardware Optimizations

To run this massive ensemble efficiently within Kaggle's GPU constraints, the notebook utilizes:

Mixed Precision (BF16): Leverages torch.bfloat16 to halve memory usage without vanishing gradients.

Bucket Batching: Groups input sequences of similar lengths together, drastically minimizing useless padding tokens during inference.

Adaptive Beams: Dynamically adjusts the beam size based on the attention mask—short/highly-damaged texts use fewer beams to save compute, while complex texts get the full 12 beams.

BetterTransformer: Fastpath execution for optimal PyTorch inference speed.

## Running the Code

Requirements

Ensure you have a GPU environment (like Kaggle or Colab) with the following installed:

torch (with CUDA support)

transformers

pandas, numpy, nltk

optimum (for BetterTransformer integration)

Directory Structure

If running locally or outside of Kaggle, adjust the OptimizedConfig dataclass to point to your local dataset and model weights:

@dataclass
class OptimizedConfig:
    test_data_path: str = "./data/test.csv"
    output_dir: str = "./working/"
    model_a_path: str = "path/to/model_a"
    # ...


Execution

Simply run the Jupyter Notebook top-to-bottom. The script will automatically initialize the environment, perform inference across all 3 models sequentially (clearing VRAM between phases), execute the MBR consensus selection, and output a submission.csv file.

## Results Summary

Public Leaderboard: 34.4

Private Leaderboard: 34.8

Inference Strategy: 3-Model Ensembling + Diverse Generation + MBR (chrF/BLEU)tput a submission.csv file.📈 Results SummaryPublic Leaderboard: 34.4Private Leaderboard: 34.8Inference Strategy: 3-Model Ensembling + Diverse Generation + MBR (chrF/BLEU)Built by a future AI Researcher! ✨

# JTransBERT

Can a model recognize the same function after a different compiler has rewritten its instructions? JTransBERT explores that question with a BERT encoder for x64 assembly. It learns from instruction tokens and the destinations of jumps, then represents each function with a vector for similarity search.

![A conditional jump from the sample function, its token representation, and the path from an assembly function to a retrieval score](docs/figures/jump-retrieval.svg)

The branch above comes from the included [`pcap_set_datalink` disassembly](binAI/test_real_verification/single_func_target.txt). Its destination is meaningful inside this function, even though its hexadecimal address can change between builds. During pretraining, **masked language modeling (MLM)** predicts hidden tokens. **Jump target prediction (JTP)** asks the encoder to recover the destination of a masked jump.

## Does learning jump targets help retrieval?

In the project's 256-token experiment, adding JTP improved **Recall@1 from 39.0% to 52.6%** with 32 sampled negatives. For that setting, the correct function from another compiler appeared first about 14 percentage points more often.

![Project results comparing MLM and MLM plus JTP at five evaluation pool settings. Recall at one is higher with JTP at all five settings.](docs/figures/recall-at-one.png)

*Original figure from the project report. The evaluation code treats each finite pool setting as the number of sampled negatives and adds the available positives. A positive shares the query’s function name, binary, architecture and optimization level, and comes from a different compiler.*

## Run an experiment

The checkout includes training and evaluation code and one example function. To reproduce a run, supply an assembly corpus for training, or a trained checkpoint and its tokenizer for retrieval.

From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r binAI/requirements.txt
```

**Train.** Set the corpus and output paths in [config.py](binAI/src/config.py). Use separate train and validation directories containing function-delimited assembly text in the [sample format](binAI/test_real_verification/single_func_target.txt). Relative training paths are resolved from the working directory.

```sh
(cd binAI && python run_pipeline.py train)
```

**Evaluate retrieval.** Set the checkpoint or experiment directory, evaluation data directory and output CSV in [inference_config.yaml](binAI/src/inference_config.yaml). From the repository root, run:

```sh
python -m binAI.src.evaluate_metrics
```

Use filenames such as `x64-clang-3.5-O0_clamconf.asm.txt` so the evaluator can identify compiler and build metadata. Include matching functions across compilers. The evaluator reports Recall@K, mean reciprocal rank and nDCG.

## Explore the implementation

- [Preprocessing](binAI/src/preprocess.py) and [normalization](binAI/src/utils.py) turn disassembly into model inputs.
- [The encoder and prediction heads](binAI/src/model.py) implement jump-aware embeddings and the two training objectives.
- [Inference](binAI/src/inference.py) extracts the final-layer `[CLS]` vector. [Evaluation](binAI/src/evaluate_metrics.py) ranks candidates by cosine similarity.

This project's architecture draws on [jTrans: Jump-Aware Transformer for Binary Code Similarity Detection](https://arxiv.org/abs/2205.12713).

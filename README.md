# JTransBERT

Can a model recognize the same function after a different compiler has rewritten its instructions? JTransBERT explores that question with a BERT encoder for x64 assembly. It learns from instruction tokens and the destinations of jumps, then represents each function with a vector for similarity search.

![Four-step animation following a real branch from its address to a training target, then showing how functions are encoded for retrieval](docs/figures/branch-walkthrough.gif)

[View the static diagram](docs/figures/jump-retrieval.svg) · [Inspect the original function](binAI/test_real_verification/single_func_target.txt)

## Follow one branch

In `pcap_set_datalink`, the instruction at `0x43a876` is `jge 0x43a881`. When the condition holds, execution skips the intervening `jmp` and lands on a `mov`. A compiler can place that block at another address in another build. The useful clue is **which instruction the branch reaches**.

1. **Resolve the target.** Preprocessing looks up the destination instruction and finds where its first token lands in the sequence. Call that position *i*. The branch operand becomes `[JUMP_i]`. An unresolved numeric destination falls back to `[CONST]`, without a jump-prediction label.
2. **Connect the two positions.** The encoder uses the learned embedding for `[JUMP_i]` both as the jump token’s word embedding and as the positional embedding at its destination. This gives the two positions a shared signal. The other parts of their input representations still differ.
3. **Turn it into a training question.** For selected jumps the dataset replaces `[JUMP_i]` with `[LOC]`. From the surrounding function, the jump target prediction head must recover *i*. Alongside this task, masked language modeling predicts hidden instruction tokens. One answer is a **position**. The other is a **vocabulary token**.

## How does a function become a search query?

At retrieval time, the encoder processes each function separately. Its final hidden state at `[CLS]` is the function vector. The evaluator normalizes these vectors, scores each candidate against the query by cosine similarity, and checks the ranking against build metadata.

```mermaid
flowchart TD
    Q["Clang build · query function"] --> E["Encode query → CLS vector"]
    C["Candidate functions from other builds"] --> V["Encode each candidate → one CLS vector each"]
    E --> R["Sort candidates by cosine similarity"]
    V --> R
    R --> H{"Does the first candidate match?"}
    H --> Y["Yes · contributes a top-1 hit"]
    H --> N["No · first correct rank still counts toward MRR"]
```

For example, consider a Clang query whose corresponding GCC function ranks **third**. This illustrative query misses Recall@1, hits Recall@5 and contributes **1/3** to mean reciprocal rank. The percentages below are measured across queries.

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

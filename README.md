# A Differentiable Semantic Loss from Finite-Domain Constraint Satisfaction Problems

This repository contains the code used for all experiments in the paper. It bundles three components:

| Directory | What it is | Role |
|---|---|---|
| `MiniCPBP/` | CP solver with belief propagation (third-party, modified) | computes the per-constraint weighted model counts and gradients |
| `ConsFormer/` | Iterative-refinement Transformer for CSPs (third-party, modified) | unsupervised experiments |
| `recurrent_transformer/` | Recurrent Transformer for CSPs (third-party, modified) | supervised experiments |

All three are existing public codebases. Our contribution is the bridge that connects the MiniCPBP solver to neural training.

---

## How the codebases interact

The semantic loss is computed by the CP solver in Java and consumed by the neural network in
Python, so the two halves talk to each other over a Py4J gateway:

```
   PyTorch forward pass                    JVM (MiniCPBP)
   ────────────────────                    ──────────────
   marginals p  (B, n, d)  ──── bytes ───▶  post the CSP's constraints
                                             per constraint c_j:
                                              gamma_j = weighted model count
                                              mu_{c_j→v} = constraint-to-
                                                           variable messages
   loss + gradients        ◀─── bytes ────  loss = sum_j -log gamma_j
   ────────────────────                      grad = -mu / gamma (Eq. 10)
   backward pass
```

The Java side is a long-running server while the Python side is a singleton client that finds it through the `JAVA_GATEWAY_PORT` environment variable (default `25333`). Every semantic-loss run is therefore two processes: start the server, then start training.

The bridge is only used during training. At inference the network runs on its own learned
weights, with no solver involved.

---

## Setup

**1. Java side.** Requires JDK 17 and Maven. Build the solver first: the Python side loads the jar it produces.

```bash
cd MiniCPBP
mvn install -Dmaven.test.skip=true    # produces target/minicpbp-1.0.jar
```

**2. Python side.** Python 3 with the packages in `ConsFormer/requirements`:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r ConsFormer/requirements
```

Versions are intentionally unpinned: the code does not depend on specific ones. Our runs used Python 3.10, PyTorch 2.6.0, NumPy 2.2.2, Py4J 0.10.9.9 and Java 17. PyTorch may instead be installed following the instructions at <https://pytorch.org/get-started/locally/> if a particular CUDA build is wanted.

That file covers the ConsFormer experiments. The Recurrent Transformer needs a few packages of
its own, `tqdm` and `matplotlib` among them. Its own `recurrent_transformer/README.md` lists
them under "Installation". Note that `wandb`, which appears in that list, is only needed if you
pass `--wandb`, and the Python version it suggests is older than the one we used.

Note that Py4J ships as two halves: the Python package installed above, and the Java library pinned in `MiniCPBP/pom.xml`. They need not be the same patch version.

**3. Data.** Unzip the ConsFormer datasets in place:

```bash
cd ConsFormer && unzip consformer-data.zip && mkdir -p saved_models results
```

This creates `ConsFormer/data/sudoku/` and `ConsFormer/data/graph_coloring/`, and the two folders ConsFormer writes its trained models and results to. The Nonogram dataset is already at `recurrent_transformer/data/nonogram/nonograms_15.csv`. The RRN Sudoku dataset used by the supervised experiments is not redistributed here, but `recurrent_transformer/sudoku/dataset.py` downloads and extracts it automatically on first run.

**4. Hardware.** You do not need a GPU. ConsFormer falls back to CPU when it cannot see one, and
the Recurrent Transformer commands below pass `--gpu -1`, which does the same. Training will simply be
slower. Our own runs used a single NVIDIA A100 or H100 GPU with 4 to 32 CPU cores and 32 to 128 GB of memory, depending on the experiment.

---

## Running the experiments

Each command below trains a model and then evaluates it on the test sets. The hyperparameters
are the ones used in the paper. To train with another seed, change `--seed`.

### Starting the Java server

The semantic loss for Sudoku and Nonogram is computed by a Java server, which has to be running
before training starts. Start it from inside `ConsFormer/` or `recurrent_transformer/`:

```bash
export JAVA_GATEWAY_PORT=25333
java -cp ../MiniCPBP/target/minicpbp-1.0.jar minicpbp.examples.SudokuLossServer $JAVA_GATEWAY_PORT &
```

Graph coloring does not need the server: its constraints are binary disequalities, whose
weighted count `gamma = 1 - p_u . p_v` is computed directly in PyTorch
(`CustomGCOLLossSemantic` in `ConsFormer/consformer/criterion.py`).

### ConsFormer: graph coloring

```bash
cd ConsFormer
python -u main_graph_coloring.py --vertices 50 --colors-used 5 --epochs 5000 \
    --hidden-size 128 --layer-count 4 --head-count 3 --threshold 0.7 --batch-size 512 \
    --learning-rate 0.0001 --rpe mask --loss Semantic --lmbda 0.05 --seed 0
```

The model is trained on 50-vertex graphs and evaluated on 50- and 100-vertex graphs with a
10-second limit per instance. To train with ConsFormer's original continuous penalty instead,
use `--loss MSE`.

### ConsFormer: Sudoku

With `SudokuLossServer` running:

```bash
cd ConsFormer
python -u main_sudoku.py --loss JavaSemantic --lmbda 0.1 \
    --epochs 5000 --batch-size 512 --learning-rate 0.0001 \
    --hidden-size 128 --layer-count 7 --head-count 3 --threshold 0.5 --rpe mask --seed 0
```

The model is evaluated on the SATNet and RRN test sets after up to 10,000 refinement steps.
To train with ConsFormer's original continuous penalty instead, use `--loss MSE` and drop
`--lmbda`.

**Exact permanent instead of the U3 bound.** By default the server approximates the weighted
counts of `AllDifferent` with the U3 upper bound. Starting it with

```bash
java -Dminicpbp.exactPermanentThreshold=8 -cp ../MiniCPBP/target/minicpbp-1.0.jar \
     minicpbp.examples.SudokuLossServer $JAVA_GATEWAY_PORT &
```

makes it compute the constraint-to-variable messages (permanents of 8x8 submatrices) exactly.
The weighted count of the full 9x9 matrix is above that threshold and still uses U3. This is
much slower, so the paper compares the two over 500 epochs (`--epochs 500`).

### Recurrent Transformer: Sudoku

The Recurrent Transformer is run from inside its task directory (`sudoku/` or
`nonogram/`), where the code expects to find `../data/`. With `SudokuLossServer` running:

```bash
cd recurrent_transformer/sudoku
python -u main.py --all_layers --n_layer 1 --n_recur 32 --n_head 4 \
    --epochs 300 --eval_interval 1 --dataset palm --n_train 9000 --n_test 1000 \
    --gpu -1 --seed 0 --data_seed 0 \
    --semantic_loss --sl_only_final_layer --lmbda 0.1 --sl_reduction mean
```

Here the semantic loss is added to the cross-entropy loss as a regularizer. `--data_seed 0`
keeps the same train/test split whatever `--seed` is. To train with cross-entropy only, drop
the last line; the server is then not needed.

### Recurrent Transformer: Nonogram

Each Nonogram has its own row and column clues, so its constraints change from one instance to
the next. The CSP has one `Regular` constraint per row and per column, built from the clue
(`NonogramDFA.java`, cached so that repeated clues are built only once). This task uses its own
server, which needs the board size:

```bash
cd recurrent_transformer
java -cp ../MiniCPBP/target/minicpbp-1.0.jar \
     minicpbp.examples.NonogramLossServer $JAVA_GATEWAY_PORT 15 5 &   # port, boardDim, maxNumPerHint
cd nonogram
python -u main.py --game_size 15 --epochs 200 --gpu -1 --seed 0 --data_seed 0 \
    --semantic_loss --sl_only_final_layer --lmbda 1e-9 --sl_reduction mean
```

As for Sudoku, dropping the last line trains with cross-entropy only.

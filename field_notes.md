# Deep Learning & PyTorch Foundations: Q&A Notes

These notes cover core concepts encountered while building a tabular Multi-Layer Perceptron (MLP) in PyTorch, designed as a reference guide for both standard neural networks and future LLM engineering.

---

## 1. Data Types: `float32` and Other Formats

> **Question:** Explain `float32` and other formats.

Computers represent numbers in binary using a fixed number of bits. The number after the type name (e.g., `32` in `float32`) tells you how many bits of memory each number consumes.

### Floating-Point Formats (Decimals)
A floating-point number splits its bits into three parts: **Sign** ($+$ or $-$), **Exponent** (range/magnitude), and **Mantissa/Fraction** (precision).

* **`float64` (Double Precision):** NumPy's default. Very high precision, but uses twice as much memory and is significantly slower on GPUs. Rarely needed in deep learning.
* **`float32` (Single Precision):** The standard default in PyTorch. Balances numerical stability with fast GPU matrix multiplication.
* **`float16` (Half Precision / FP16):** Uses half the memory of `float32` and runs much faster on modern GPUs (Tensor Cores). However, its narrow exponent range can cause gradients to underflow to zero or overflow to `NaN` during training.
* **`bfloat16` (Brain Float 16 / BF16):** Created by Google Brain and standard for training **LLMs**. It uses 16 bits like `float16`, but keeps the same wide exponent range as `float32` (sacrificing a bit of decimal precision instead). This prevents overflow/underflow without complex gradient scaling.
* **`fp8` / `int8` / `int4` (Quantized formats):** Used heavily in LLM inference (and modern training) to shrink massive models so they fit onto consumer GPUs.

### Integer Formats
* **`int64` (`torch.long`):** PyTorch's required type for class indices (e.g., multi-class classification labels `0, 1, 2`) and token IDs in LLMs.
* **`int32` / `int16` / `uint8`:** Used for compact storage (e.g., pixel values `0–255` in images are `uint8` before being normalized to `float32`).

---

## 2. Scikit-Learn: `fit_transform()` vs. `transform()`

> **Question:** What is the difference in sklearn between `transform()` and `fit_transform()`?

`StandardScaler` standardizes every feature column using the formula:

$$z = \frac{x - \mu}{\sigma}$$

where $\mu$ is the column mean and $\sigma$ is the column standard deviation.

* **`fit(X_train)`:** Computes and stores the parameters ($\mu$ and $\sigma$) from `X_train`. It does not modify the data yet.
* **`transform(X)`:** Applies the *already stored* $\mu$ and $\sigma$ to scale `X`.
* **`fit_transform(X_train)`:** A convenience shortcut that runs `fit(X_train)` followed immediately by `transform(X_train)`.

### Why never call `fit_transform()` on `X_test`?
If you call `fit_transform(X_test)`, the scaler recalculates a *new* $\mu$ and $\sigma$ from your test set:
1. **Data Leakage:** Information from your unseen test distribution leaks into your preprocessing pipeline.
2. **Distribution Mismatch:** Your model was trained expecting values scaled by the training $\mu$ and $\sigma$. In production, when a single new patient record arrives, you cannot compute a standard deviation over 1 row—you must reuse the saved training scaler (`scaler.transform(new_data)`).

---

## 3. Exploring the Dataset with Pandas

> **Question:** I want to see the dataset, could I use pandas and `describe()`?

Yes! `load_breast_cancer()` returns a Bunch object (similar to a dictionary) containing `.data`, `.target`, `.feature_names`, and `.target_names`. You can load it directly into a DataFrame or pass `as_frame=True`:

```python
import pandas as pd
from sklearn.datasets import load_breast_cancer

# Option A: Load directly as a Pandas DataFrame
bunch = load_breast_cancer(as_frame=True)
df = bunch.frame  # Includes all 30 features + 'target' column

# Inspect first 5 rows
print(df.head())

# Check summary statistics (count, mean, std, min, quartiles, max)
# .T transposes the table so 30 features are readable as rows
print(df.describe().T[["mean", "std", "min", "max"]])

# Check class balance (0 = malignant, 1 = benign)
print(df["target"].value_counts())
```

---

## 4. Tensor Shapes, `unsqueeze()`, and `DataLoader`

> **Question:** What is `unsqueeze` in `TensorDataset`? Give me a short guide on matrices and how to understand and change the size of my data to fit into a neural net. What is the purpose of `DataLoader()`?

### Understanding Tensor Shapes
Think of a tensor's `.shape` as reading dimensions from **outside to inside**:
* **0D Tensor (Scalar):** `shape: ()` — a single number, e.g., `tensor(3.14)`
* **1D Tensor (Vector):** `shape: (N,)` — a flat list of `N` numbers, e.g., `(455,)`
* **2D Tensor (Matrix):** `shape: (N, F)` — `N` rows (samples) by `F` columns (features), e.g., `(455, 30)`
* **3D Tensor (Common in LLMs/Sequences):** `shape: (B, T, D)` — Batch size `B`, sequence length (tokens) `T`, embedding dimension `D`.

### Why `unsqueeze(1)` was needed
* `X_train_scaled` is a 2D matrix with shape `(455, 30)`.
* `y_train` starts as a 1D vector with shape `(455,)`.
* Our MLP's final layer `nn.Linear(32, 1)` outputs a **2D matrix** of shape `(batch_size, 1)` (e.g., `(32, 1)`).
* `BCEWithLogitsLoss` expects predictions and targets to have the **exact same shape**. Calling `.unsqueeze(1)` inserts a new dimension of size `1` at index `1`, turning `(455,)` into `(455, 1)`.

### Mini Cheat Sheet for Reshaping Tensors
```python
x = torch.randn(32, 10)  # Shape: (32, 10)

# 1. Add a dimension of size 1
x.unsqueeze(0)  # -> (1, 32, 10)
x.unsqueeze(1)  # -> (32, 1, 10)
x.unsqueeze(-1)  # -> (32, 10, 1) (-1 always means "last axis")

# 2. Remove dimensions of size 1
y = torch.randn(32, 1, 10)
y.squeeze(1)  # -> (32, 10)
y.squeeze()  # removes ALL dimensions of size 1

# 3. Reshape / Flatten
z = torch.randn(32, 2, 5)
z.reshape(32, 10)  # -> (32, 10)
z.view(32, -1)  # -> (32, 10) (-1 tells PyTorch: "infer this dimension")
z.flatten(start_dim=1)  # -> (32, 10) (keeps batch dim 0, flattens the rest)

# 4. Swap axes (crucial in Attention / Transformers)
t = torch.randn(32, 10, 64)  # (Batch, SeqLen, Hidden)
t.transpose(1, 2)  # -> (32, 64, 10)
```

### The Purpose of `DataLoader()`
`TensorDataset` simply pairs `X` and `y` together so indexing `dataset[i]` returns `(X[i], y[i])`. `DataLoader` wraps that dataset to handle the mechanics of mini-batch gradient descent:
1. **Batching:** Slices the dataset into chunks of `batch_size` (e.g., 32 samples at a time) so you don't overload GPU memory.
2. **Shuffling (`shuffle=True`):** Randomizes sample order every epoch so the network doesn't memorize the sequence of rows.
3. **Parallel Loading (`num_workers`):** Can prefetch future batches on background CPU workers while the GPU is computing the current batch.

---

## 5. Type Hints in Python Functions (`in_features: int`)

> **Question:** Why when you create `__init__()` do the arguments have specs, like `in_features: int`? Could it just be `in_features`?

Yes! Your modified `def set_seed(seed):` works identically because Python is **dynamically typed**.

Syntax like `in_features: int`, `dropout: float = 0.2`, and `-> None` are **Type Hints** (introduced in PEP 484). Python completely ignores them at runtime—they do not enforce types or slow down execution.

### Why use them in production code?
1. **Self-Documentation:** When you revisit a function 6 months later, `hidden_dims: tuple[int, ...]` immediately tells you it expects a tuple of integers, not a single integer or string.
2. **IDE Autocomplete & Error Catching:** Editors (like VS Code or PyCharm) and static analyzers (like `mypy` or `pyright`) use type hints to warn you *before* you run your script if you accidentally pass a `float` where an `int` is expected.

---

## 6. Graphical Representation of `TabularMLP`

> **Question:** Can you make a graphical representation of the NN? We use 30 neurons in the input layer, then hidden uses ReLU and takes 64 activations with 0.2 dropout, then 32, and final linear binary outcome.

One subtle clarification on terminology:
* **Input Layer:** Not a computational layer with weights—it is simply the **30 raw feature values** entering the network for one sample.
* **Hidden Layer 1 (`nn.Linear(30, 64)`):** Contains **64 neurons**. Every single one of those 64 neurons receives all 30 input features (a dense/fully connected connection: $30 \times 64 = 1,920$ weights + $64$ biases), passes the sum through **ReLU**, and **Dropout(0.2)** randomly zeroes out 20% of those 64 outputs *during training only*.
* **Hidden Layer 2 (`nn.Linear(64, 32)`):** Contains **32 neurons**, each connected to all 64 outputs from Layer 1 ($64 \times 32 = 2,048$ weights + $32$ biases), followed by **ReLU** and **Dropout(0.2)**.
* **Output Layer (`nn.Linear(32, 1)`):** Contains **1 neuron** ($32 \times 1 = 32$ weights + $1$ bias) that outputs a single raw score (**logit**). No ReLU here because logits must be free to take negative or positive values before `BCEWithLogitsLoss` applies the sigmoid function.

```text
  INPUT FEATURES          HIDDEN LAYER 1             HIDDEN LAYER 2          OUTPUT LAYER
   (30 values)             (64 neurons)               (32 neurons)            (1 neuron)

   [ x_1  ] ───┐        ┌───> ( h1_1  ) ───┐        ┌───> ( h2_1  ) ───┐
   [ x_2  ] ───┼───┐    │     ( h1_2  ) ───┼───┐    │     ( h2_2  ) ───┼───> (  z  ) ──> Logit
   [ x_3  ] ───┼───┼────┼───> ( h1_3  ) ───┼───┼────┼───> ( h2_3  ) ───┘      (raw score)
     ...       │   │    │        ...       │   │    │        ...                 │
   [ x_30 ] ───┴───┴────┴───> ( h1_64 ) ───┴───┴────┴───> ( h2_32 )              ▼
                                                                          BCEWithLogitsLoss
                   │                               │                      (applies Sigmoid
                   ▼                               ▼                       internally -> p)
          Linear(30 -> 64)                Linear(64 -> 32)
              + ReLU                          + ReLU
          + Dropout(p=0.2)                + Dropout(p=0.2)
```

---

## 7. Role of the Optimizer & Adam vs. Others

> **Question:** Explain the role of the optimizer and the difference between Adam and others.

### Role of the Optimizer
After `loss.backward()` calculates the gradient $\frac{\partial \mathcal{L}}{\partial w}$ for every weight $w$ (telling us which direction increases the loss), **the optimizer actually updates the weights** to reduce the loss.

### Major Optimizer Families

1. **SGD (Stochastic Gradient Descent):**
   * **How it works:** Takes a fixed-size step directly opposite the gradient:
     $$w_{t+1} = w_t - \eta \cdot g_t$$
     where $\eta$ is the learning rate and $g_t$ is the gradient.
   * **Pros/Cons:** Uses minimal memory and can generalize very well with careful learning-rate scheduling, but uses the *same* learning rate for every parameter, making it slow on ill-conditioned loss landscapes.

2. **SGD + Momentum:**
   * **How it works:** Accumulates a moving average of past gradients (like a heavy ball rolling downhill) to smooth out noisy mini-batch updates and accelerate through flat regions.

3. **RMSprop / AdaGrad:**
   * **How it works:** Adapts the learning rate **individually per parameter** by dividing the learning rate by the root mean square of recent gradients. Parameters with huge, frequent gradients get smaller steps; parameters with small, rare gradients get larger steps.

4. **Adam (Adaptive Moment Estimation):**
   * **How it works:** Combines **Momentum** (1st moment: moving average of gradients) + **RMSprop** (2nd moment: moving average of squared gradients).
   * **Pros/Cons:** Works reliably out-of-the-box with minimal tuning (`lr=1e-3` is a classic baseline), which is why it became the default across deep learning. However, it stores 2 extra state variables per parameter (tripling optimizer memory).

5. **AdamW (Adam with Decoupled Weight Decay — used in our code & LLMs):**
   * **How it works:** Standard L2 regularization inside classic Adam interacts poorly with adaptive learning rates. **AdamW** decouples weight decay so weights are shrunk proportionally at every step independently of gradient scaling. It is the **universal standard optimizer for training Transformers and LLMs**.



## 8. What Are Dataclasses and Why Use Them?

A dataclass (@dataclass from Python's dataclasses module) is a class designed mainly to hold structured data with less boilerplate.

Normally, if you write a plain class with several settings, you have to manually write __init__ to assign every attribute (self.lr = lr, self.batch_size = batch_size, etc.), plus __repr__ if you want nice printing. @dataclass generates __init__, __repr__, and equality checks automatically from your annotated fields.
### Why use them in ML:

 - Clear defaults and types: Every hyperparameter or artifact bundle has a name, type hint, and sensible default in one spot.

 - Grouping related items: Instead of passing 5 loose variables around (train_loader, val_loader, test_loader, input_features, scaler), DataBundle keeps them together cleanly.

 - Early validation: __post_init__ lets you check constraints right when the config is created.

### 9. Why Do Some Functions Start With an Underscore?

A leading single underscore (like _make_loader) is a Python naming convention meaning "internal / helper detail for this module."

    Python does not strictly forbid calling _make_loader from outside data.py, so it is a signal to yourself and other readers rather than a hard lock.

    Why do it? It separates the public interface of data.py (like prepare_dataloaders(cfg) and DataBundle) from small internal helpers that only exist to keep the code readable and avoid repeating tensor-wrapping logic three times.

    As you refactor into production scripts, keeping public functions clean and small helpers prefixed with _ makes it immediately obvious what another file is meant to import.

### 10. What Is shuffle and Why Is It Important?

In DataLoader, shuffle=True randomly permutes the order of rows at the start of every epoch before slicing them into mini-batches.

    Why it matters:

        Prevents order bias: If your dataset is sorted by class (e.g., all 0s first, all 1s second) or grouped by source, unshuffled mini-batches can push gradients in lopsided directions within an epoch.

        Varies mini-batch combinations: Different epochs pair samples into different batches, giving slightly different gradient estimates and helping generalization.

    Why shuffle=False for validation and test? Evaluation does not update weights—keeping validation and test order fixed makes evaluation deterministic and repeatable across epochs and runs.

### 11 Weight DecayWhat 
it is: A penalty added during optimization that gently nudges model weights closer to zero on every update step. In AdamW, weight decay is applied cleanly to the weights themselves rather than tangled up with adaptive gradient updates.
Why it is important:Reduces overfitting: Very large weights let a network fit noisy quirks or memorise individual training rows, creating sharp predictions that fail on unseen data.Encourages smoother decision boundaries: Keeping weights modest prevents a single noisy feature from dominating a neuron's output.Watch out for over-regularizing: Too much weight_decay (for example 0.1 or 1.0 on a small tabular dataset) can pull weights down too hard and cause underfitting, where training performance itself stays low.

2. BatchNorm (nn.BatchNorm1d)Are we using it here? No. In our TabularMLP so far, each hidden block is nn.Linear -> nn.ReLU -> nn.Dropout.What it is: A layer (for tabular/1D features, nn.BatchNorm1d) that normalises activations across the items in a mini-batch so each feature channel has roughly zero mean and unit variance, then applies learned scale ($\gamma$) and shift ($\beta$) parameters.Why people use it (and why we skipped it first):Stabilises and speeds up training: Keeps hidden activations from drifting into extreme ranges as weights update, often allowing higher learning rates or deeper layers.Acts as mild regularisation: Because batch statistics vary slightly from batch to batch during training, it adds a small regularising effect—and like Dropout, it switches to running/stored population statistics during model.eval().Why we left it out at first: On a small 569-row dataset with shallow (64, 32) layers and StandardScaler already applied to inputs, Linear + ReLU + Dropout is simpler to inspect first. Once you run experiments, adding nn.BatchNorm1d(h_layer) (typically right after nn.Linear and before nn.ReLU) is a classic experiment to test.
.
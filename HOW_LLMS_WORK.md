# How an LLM Works — From the Ground Up

At its core, a Large Language Model (LLM) does one surprisingly simple thing:

> **Given a sequence of tokens so far, output a probability distribution over what token comes next.**

Everything—chatting, coding, reasoning, writing in your style—emerges from scaling that single loop and shaping *which* next tokens the model prefers.

This guide explains the full machine from raw text to serving an assistant, with visual diagrams and exact intuition for how every piece in this repo fits together.

---

## 0. The Full Machine at a Glance

```mermaid
flowchart TD
    T["Raw Text: 'The cat sat'"] --> TOK["1. Tokenizer (tokenizer.py): [464, 3797, 3332]"]
    TOK --> EMB["2. Token Embeddings + Position (transformer.py): (B, T, D)"]
    EMB --> BLK["3. N x Transformer Blocks"]

    subgraph BLK ["Transformer Block (repeated N times)"]
        direction TB
        N1["RMSNorm (nn_scratch.py)"] --> ATTN["Causal Self-Attention: tokens talk to past tokens"]
        ATTN --> R1["+ Residual Stream"]
        R1 --> N2["RMSNorm (nn_scratch.py)"]
        N2 --> MLP["SwiGLU MLP: each token thinks/transforms"]
        MLP --> R2["+ Residual Stream"]
    end

    BLK --> FN["4. Final RMSNorm + LM Head Linear (D -> V)"]
    FN --> LOG["Logits (B, T, V): raw scores for every vocab token"]
    LOG -->|"Training (train.py)"| LOSS["Cross-Entropy Loss -> Autograd (autograd.py) -> AdamW"]
    LOG -->|"Generation (generate.py)"| SAMP["Softmax(logits / T) + Top-k/Top-p -> Sample 1 Token"]
    SAMP -->|"Append & Repeat (with KV Cache)"| TOK
```

| What happens | File in `LLMshan` | Core question it answers |
|---|---|---|
| Device check (Stage 0) | `helpers.py` | Is PyTorch running on `mps`, `cuda`, or `cpu`? |
| Reverse-mode autograd | `autograd.py` | How does `.backward()` know how to nudge millions of weights? |
| Linear, RMSNorm, SwiGLU, AdamW | `nn_scratch.py` | What are the LEGO bricks and optimizer inside a neural net? |
| Char & BPE tokenization | `tokenizer.py` | How do we turn strings into integers and back without losing anything? |
| Attention, Blocks, MinimalLLM | `transformer.py` | How do tokens share context and predict the next token? |
| Pretraining loop | `train.py` | How does random noise turn into coherent language? |
| Sampling & KV cache | `generate.py` | How do we stream text efficiently one token at a time? |
| SFT & DPO | `post_train.py` | How does a text completer become a helpful chat assistant? |
| GRPO Reinforcement Learning | `rl_grpo.py` | How do reasoning models learn to think through verifiable problems? |
| HTTP API | `server.py` | How do we expose the finished model to the outside world? |

---

## 1. Text $\to$ Numbers: Tokenization & Embeddings

Neural networks can only multiply and add matrices of floating-point numbers. They cannot read characters directly.

### 1.1 Why Subword Tokens (BPE)?

- **Characters only:** Vocab is tiny (~100), *but* sequences become super long (`"understanding"` = 13 steps) and individual characters carry almost no meaning.
- **Whole words only:** Vocab explodes (hundreds of thousands of words + typos + code symbols + emojis), and any unseen word becomes `<UNK>`.
- **Subword BPE (Byte-Pair Encoding):** The sweet spot. Start from raw UTF-8 bytes (`0..255`—so *any* text, code, or emoji is representable), then iteratively merge the most frequent adjacent pairs into new token IDs:

```text
  Start (UTF-8 bytes):   [l] [o] [w] [ ] [l] [o] [w] [e] [r]
  Merge #1 (l, o -> lo): [lo] [w] [ ] [lo] [w] [e] [r]
  Merge #2 (lo, w->low): [low] [ ] [low] [e] [r]
```

Common words become 1 token (`"the"`), rare words split into meaningful pieces (`"un"`, `"believe"`, `"able"`), and nothing is ever out-of-vocabulary.

### 1.2 Token Embeddings: Turning IDs into Meaning Vectors

Token ID `3797` (`"cat"`) is just an index—`3797` is not "more" than `464`. So the very first layer is a lookup table `wte` of shape `(vocab_size, D)`:

```text
  Token IDs: [ 464,   3797,   3332 ]     ("The", " cat", " sat")
                |      |       |
                v      v       v
  wte table (V x D):
    row  464: [ 0.12, -0.45, ...,  0.88 ]  \
    row 3797: [ 0.91,  0.34, ..., -0.21 ]   }--> Tensor X of shape (T=3, D)
    row 3332: [-0.08,  0.77, ...,  0.14 ]  /
```

In this `D`-dimensional space (e.g., `D = 128` in our starter model, `D = 4096+` in frontier LLMs), geometry encodes meaning: vectors for `"cat"` and `"dog"` end up pointing in similar directions.

---

## 2. How the Model Knows Word Order (Positions & RoPE)

The core operation in a Transformer—Attention—compares every token to every other token. Without position info, it treats the input as an **unordered bag of words**: `"dog bit man"` and `"man bit dog"` would produce the exact same result!

Two common fixes:

1. **Learned Positional Embeddings (`wpe`):** Add a learned vector `wpe[pos]` of shape `(D,)` to each token at index `pos = 0, 1, ..., T-1`. Simple, works up to `max_seq_len`.
2. **RoPE (Rotary Position Embeddings, used in Llama/Qwen):** Instead of adding position to the embedding, **rotate** each token's Query and Key vector by an angle proportional to its position $t$:

```text
  pos 0:  ^  (0 deg)        pos 1:  /  (theta)      pos 2:  --> (2*theta)

  Dot product between Q at pos m and K at pos n depends ONLY on (m - n)!
```

Because rotating both vectors by the same amount doesn't change the angle between them, the model naturally learns **relative distance** (*"the word 2 tokens before me"*), not just absolute slot numbers.

---

## 3. The Heart of the LLM: Causal Self-Attention

In `"I deposited money at the bank"` vs `"I sat by the river bank"`, the token `"bank"` starts with the **same** embedding vector. How does the model figure out which `"bank"` it is?

**Attention lets every token look backward at earlier tokens and pull in relevant context.**

### 3.1 Queries, Keys, and Values ($Q, K, V$)

Every token $x_t \in \mathbb{R}^D$ creates three projections using learned linear layers:

- **Query ($q_t$):** *"What am I looking for right now?"* (e.g., `"bank"` asks: *"Are there water words or finance words before me?"*)
- **Key ($k_t$):** *"What kind of information do I advertise?"* (e.g., `"river"` advertises: *"I am a nature/water noun"*)
- **Value ($v_t$):** *"If you decide to pay attention to me, here is the payload to copy into your representation."*

### 3.2 Step-by-Step Attention Mechanics

For a sequence of $T$ tokens:

1. **Score every pair $(t, s)$:** Compute $A = \frac{Q K^\top}{\sqrt{d_{\text{head}}}}$.
   - High dot product $q_t \cdot k_s$ means token $t$'s question matches token $s$'s label.
   - Dividing by $\sqrt{d_{\text{head}}}$ prevents large dot products from pushing softmax into saturated `0` or `1` extremes where gradients vanish.

2. **Apply the Causal Mask (Crucial!):**
   During training, the model sees the entire sentence `[The, cat, sat, on, the, mat]` in one matrix at once. To stop token `"sat"` from cheating by peeking at `"on"`, we set all future positions ($s > t$) to $-\infty$ before softmax (`exp(-inf) = 0`):

```text
  Query \ Key |  The   cat   sat    on   the   mat
  ------------+-----------------------------------
  The         |  1.0  -inf  -inf  -inf  -inf  -inf   <- can only see "The"
  cat         |  0.3   0.7  -inf  -inf  -inf  -inf   <- can see "The", "cat"
  sat         |  0.1   0.6   0.3  -inf  -inf  -inf   <- attends strongly to "cat"!
  on          |  0.1   0.2   0.5   0.2  -inf  -inf
  the         |  0.1   0.1   0.2   0.4   0.2  -inf
  mat         |  0.1   0.3   0.2   0.2   0.1   0.1
```

3. **Softmax + Blend Values:**
   Each row sums to `1.0`. Multiply these attention weights $P$ by $V$ ($O = P V$): token `"sat"` becomes a weighted blend of `"cat"`'s value vector and its own, now carrying `"who sat"` inside its vector!

4. **Multi-Head Attention:**
   Instead of doing one big `D`-dim attention, we split `D` into `H` independent **heads** (each of size `d_head = D // H`). One head might track pronoun references (`"it" -> "cat"`), another tracks verb agreement, another tracks Python indentation or open brackets—all simultaneously.

---

## 4. The Transformer Block: Residual Stream, Norms & MLP

A Transformer is simply `N` identical blocks stacked on top of each other. Think of the data flowing from bottom to top as a **Residual Stream** (an information highway of shape `(B, T, D)`):

```text
       x  (Residual Stream: carries accumulated meaning across layers)
       |
       +-----> [ RMSNorm ] ---> [ Causal Self-Attention ] -----+
       |                                                       |
       +-------------------------( + )<------------------------+  (Attention writes context into stream)
       |
       +-----> [ RMSNorm ] ---> [ SwiGLU MLP ] ----------------+
       |                                                       |
       +-------------------------( + )<------------------------+  (MLP transforms/recalls facts into stream)
       |
       v  (Updated x -> next Block)
```

### Why These Three Pieces Matter

1. **Residual Connections (`x = x + sublayer(x)`):**
   - Each layer only adds a delta $\Delta x$ to the stream rather than overwriting everything.
   - During backprop, gradients flow straight back down the `+` highway without vanishing across 30–100 layers.

2. **Pre-Norm (`RMSNorm`):**
   - Rescales each token's `D`-dim vector so its root-mean-square stays around `1.0` (with learned per-dimension scale $\gamma$). Prevents activations from exploding or collapsing as layers stack up.

3. **SwiGLU MLP (Where "Thinking" & Fact Recall Happen):**
   - Attention moves information **between tokens** (across $T$).
   - The MLP runs **independently on each token** (across $D$):
     $$\text{SwiGLU}(x) = (\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})) W_{\text{down}}$$
   - It expands the vector to a wider hidden dimension (e.g., `~2.7x` or `4x`), applies non-linear gating (`W_gate` decides which features pass through), and projects back to `D`. In large models, MLP layers act like huge associative key-value memories storing facts and patterns.

---

## 5. From Hidden Vector to Next-Token Probabilities

After the final Transformer block and a final `RMSNorm`, we have a vector $h_t \in \mathbb{R}^D$ for every position $t$.

Now we run a **linear classifier** (the **LM Head**) projecting $D \to V$ (`vocab_size`):

```text
  h_t (D,)  @  LM_Head (D, V)  -->  logits (V,)  -->  softmax  -->  P(next token)
```

*(Often the LM head shares/ties weights with the input embedding table `wte`: if a hidden vector aligns closely with `"mat"`'s embedding vector, `"mat"` gets a high logit!)*

### 5.1 Why Softmax—and Not Something Else?

$$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^V e^{z_j}}$$

At first glance, exponentiating seems arbitrary. There are infinitely many ways to turn a list of numbers into weights that sum to `1`—why not `z / sum(z)`, `z^2 / sum(z^2)`, or `ReLU(z) / sum(ReLU(z))`?

Every simpler alternative breaks down:

| Candidate | Example on `z = [-2, 1, 3]` | Why it breaks |
|---|---|---|
| `z / sum(z)` | `[-1.0, 0.5, 1.5]` | Produces negative "probabilities"; divides by `0` if `sum(z) == 0`. |
| `z^2 / sum(z^2)` | `[0.29, 0.07, 0.64]` | Huge **negative** scores (`-10`) get **high** probability! |
| `ReLU(z) / sum(ReLU(z))` | `[0.0, 0.25, 0.75]` | Gives exact `0.0` to negative scores $\implies$ dead gradients and $-\log(0) = \infty$ loss. |
| **`softmax(z)`** | `[0.006, 0.118, 0.876]` | Positive, order-preserving, smooth everywhere, and shift-invariant. |

More deeply, Softmax isn't an ad-hoc hack—**four independent requirements force you straight to $e^{z_i} / \sum_j e^{z_j}$**:

1. **Shift invariance (only *differences* between scores should matter):**
   If you add `+10` to every token's score, the relative ranking hasn't changed, so probabilities shouldn't change either. Because `exp(z + c) = exp(c) * exp(z)`, the `exp(c)` factor cancels between numerator and denominator:
   $$\text{softmax}(z + c) = \text{softmax}(z)$$
   *(ReLU-normalize and squaring fail this!)* Practically, this means logits only need to represent relative log-preferences ("`"cat"` is +2 better than `"dog"`"), and it is also why subtracting `max(z)` fixes floating-point overflow without changing the answer.

2. **Smooth, differentiable `argmax`:**
   `argmax` gives `[0, 0, 1]` and has `0` slope almost everywhere—gradients cannot flow backward through it. `exp` stretches gaps so the largest logit wins most of the mass while keeping every entry strictly $> 0$ and infinitely differentiable.

3. **Unique Maximum-Entropy Solution (Why `exp` Specifically?):**
   In the 2-class case ($z_1, z_2$), Softmax reduces **exactly** to the logistic sigmoid $\sigma(z_1 - z_2)$, where logits are literally log-odds: $\log \frac{p_1}{p_2} = z_1 - z_2$.

   More generally, **entropy** $H(p) = -\sum_i p_i \log p_i$ measures how spread-out and uncommitted a distribution is (`0` when all mass is on one token; maximal when uniform). Why does maximizing entropy mean **"least hidden bias"**?
   - **No unstated assumptions (Loaded Die example):** Suppose you know a 6-sided die's average roll is `4.5`, and *nothing else*. Picking `[0, 0, 0, 0.5, 0.5, 0]` also averages `4.5`, *but* it sneaks in a huge bias—claiming `1, 2, 3, 6` are impossible without any evidence! Maximizing entropy keeps every outcome alive and spreads probability as evenly as possible while hitting average `4.5`, giving `[0.054, 0.079, 0.114, 0.165, 0.240, 0.347]` (exponential weights—Softmax!).
   - **Combinatorics:** Over $N$ trials, the number of distinct sequences matching probabilities $p$ grows like $e^{N \cdot H(p)}$. Higher entropy literally means *"can happen in overwhelmingly more ways"* without excluding possibilities arbitrarily.

   Now suppose you want probabilities $p$ that **prefer high linear scores** ($\sum_i p_i z_i$) **without making any extra hidden assumptions** (stay as spread-out/uncommitted as possible, scaled by temperature $T$):

   $$\max_{p} \; \underbrace{\sum_i p_i z_i}_{\text{reward high scores}} \;+\; T \cdot \underbrace{\left(-\sum_i p_i \log p_i\right)}_{\text{stay unbiased (entropy bonus)}} \quad \text{subject to } \sum_i p_i = 1$$

   Taking the derivative with respect to $p_i$ and setting it to zero gives:
   $$z_i - T(\log p_i + 1) - \lambda = 0 \implies \log p_i = \frac{z_i}{T} - \text{const} \implies p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

   Because entropy is strictly concave, this solution has **only one global maximum**. That means Softmax ($T=1$) isn't an arbitrary curve—it is the **unique** distribution that balances "pick high-scoring tokens" against "stay maximally non-committal everywhere else." (And it immediately explains temperature $T$: as $T \to 0$ the entropy bonus vanishes and you get `argmax`; as $T \to \infty$ only entropy matters and you get uniform random guessing.)

   *(**KL Divergence connection:** Maximizing entropy $H(p)$ is mathematically identical to minimizing KL divergence against a **uniform** baseline $u_i = 1/V$, because $D_{\text{KL}}(p \,\|\, u) = \log V - H(p)$. Even better: if you replace the uniform baseline with a non-uniform reference model $\pi_{\text{ref}}$ and maximize expected reward minus $T \cdot D_{\text{KL}}(p \,\|\, \pi_{\text{ref}})$, the exact same derivation gives $p_i \propto \pi_{\text{ref}}(i)\, e^{z_i / T}$—which is the core equation behind DPO and RLHF in Section 8!)*

4. **Exact cancellation with Cross-Entropy:**
   Because Softmax uses $\exp(\cdot)$ and Cross-Entropy uses $-\log(\cdot)$, they are inverses. When you differentiate $-\log(\text{softmax}(z)_y)$, all the messy chain-rule terms collapse into the cleanest possible error signal: $\frac{\partial \mathcal{L}}{\partial z} = P - Y_{\text{one-hot}}$ (*predicted minus target*).

### 5.2 Why Training Is Parallel (All Positions at Once!)

Suppose the training sequence is `[The, cat, sat, on, the, mat]`. Thanks to the causal mask:
- Position 0 (`[The]`) predicts `"cat"`
- Position 1 (`[The, cat]`) predicts `"sat"`
- Position 2 (`[The, cat, sat]`) predicts `"on"`
- ...
- Position 4 (`[The, cat, sat, on, the]`) predicts `"mat"`

In **one** forward pass on `(B, T)`, the model makes `B * T` simultaneous next-token predictions!

---

## 6. How the Model Actually Learns (Loss, Autograd & AdamW)

### 6.1 Cross-Entropy Loss = Surprise (Why Not MSE?)

For each position $t$, if the true next token is $y_t$, the loss is:

$$\mathcal{L}_t = -\log P(y_t)$$

- Confident & right ($P = 0.95$) $\implies$ loss $\approx 0.05$
- Confident & wrong ($P = 0.01$) $\implies$ loss $\approx 4.61$
- At initialization (random weights, uniform $1/V$ guessing), loss $\approx \ln(V)$ (e.g., $\ln(65) \approx 4.17$ for char-level, $\ln(50257) \approx 10.82$ for GPT-2).

**Why $-\log P$ instead of squared error $(1 - P)^2$?** With squared error, getting $P = 0.0001$ vs $P = 0.1$ looks almost equally wrong (`0.9998` vs `0.81`), and the softmax derivative near `0` squashes the gradient so learning stalls. With $-\log P$, the $\log$ cancels softmax's $\exp$, giving a linear, un-vanishing error gradient $P - Y_{\text{one-hot}}$ and heavily penalizing confident mistakes.

### 6.2 Backpropagation (`autograd.py`)

Every `+`, `*`, `@`, `softmax`, and `log` during the forward pass is recorded in a computation graph. Calling `loss.backward()` walks that graph in **reverse topological order**, applying the chain rule so every single parameter accumulates `.grad = d(loss)/d(param)`.

At the LM head, that gradient starts with the remarkably clean error signal:

$$\frac{\partial \mathcal{L}}{\partial z} = P - Y_{\text{one-hot}}$$

*"Push down the score of wrong tokens the model liked; pull up the score of the true next token."* Backprop propagates that exact blame all the way back through the MLP, Attention heads, and embeddings.

### 6.3 AdamW & Learning-Rate Schedule

Raw gradient descent (`w -= lr * grad`) struggles because some weights (rare tokens) get tiny infrequent gradients while others (common norms/projections) get noisy large ones.

**AdamW** maintains two running averages per weight:
- **First moment ($m_t$):** smoothed momentum of recent gradients (keeps moving steadily through noisy batches).
- **Second moment ($v_t$):** smoothed magnitude of recent squared gradients (automatically shrinks the step size for volatile weights and boosts it for quiet ones).
- **Decoupled weight decay:** gently pulls weights toward zero so they don't grow unboundedly.

Combined with **linear warmup** (start with a tiny LR while gradients are chaotic) and **cosine decay** (gradually cool LR down to polish the final solution), training converges smoothly.

---

## 7. Generating Text & the KV Cache (`generate.py`)

Training runs over all $T$ tokens in parallel. **Inference (generation)** runs one token at a time in an autoregressive loop:

```text
  Step 1:  "The cat"      --> model --> sample "sat"  --> append
  Step 2:  "The cat sat"  --> model --> sample "on"   --> append
  Step 3:  "The cat sat on" -> ...  until <|eos|> or max_tokens
```

### 7.1 Decoding Controls (Turning Logits into Choices)

Before sampling from `softmax(logits / T)`:
- **Temperature ($T$):**
  - $T \to 0$ (or `argmax`): always picks the #1 token (deterministic, factual, can get repetitive).
  - $T = 0.7 - 1.0$: balanced diversity.
  - $T > 1.2$: flattens probabilities (creative, or incoherent if too high).
- **Top-$k$:** Keep only the $k$ highest-scoring tokens and zero out the long tail of weird tokens.
- **Top-$p$ (Nucleus):** Keep the smallest set of top tokens whose cumulative probability reaches $p$ (e.g., `0.9`)—adapts dynamically when the model is very certain vs uncertain.

### 7.2 Why KV Cache Makes Generation Fast

Without caching, generating token 100 recomputes $Q, K, V$ for tokens `1..99` all over again—even though tokens `1..99` never change!

```text
  Without KV Cache:  Token 100 runs Attention on ALL 100 tokens -> O(T^2) work!
  With KV Cache:     Tokens 1..99's (K, V) are already stored in memory!
                     Token 100 computes ONLY q_100, k_100, v_100 (length 1),
                     appends k_100, v_100 to cache, and attends over cached K, V!
```

This turns generation from painfully slow recomputation into fast streaming.

---

## 8. Post-Training: From Base Model to Assistant & Reasoner

A pretrained LLM (`train.py`) is only a **document completer**. If you feed it `"What is 2+2?"`, it might continue with `" What is 3+3? What is 4+4?"` because that looks like a worksheet from its training data!

Modern LLMs go through three post-training stages to become useful assistants:

```mermaid
flowchart LR
    BASE["1. Pretrained Base Model: predicts internet text"] --> SFT["2. SFT (post_train.py): learns chat format & helpful answers"]
    SFT --> DPO["3. DPO (post_train.py): learns style/preference (chosen vs rejected)"]
    DPO --> RL["4. Reasoning RL / GRPO (rl_grpo.py): learns trial-and-error thinking on verifiable tasks"]
```

### 8.1 Supervised Fine-Tuning (SFT)
- Wrap dialogues in special role tokens:
  `<|user|> What is 2+2? <|assistant|> 4 <|eos|>`
- **Loss masking (`ignore_index=-100`):** Compute cross-entropy loss **only** on `<|assistant|>` tokens and `<|eos|>`. The model reads the `<|user|>` prompt as context, but never wastes gradient updates trying to predict what the user typed.
- *(This is also how Stage 6B teaches the model your texting voice using `<|friend1|>`, `<|friend2|>`, and `<|me|>`!)*

### 8.2 Preference Alignment (DPO — Direct Preference Optimization)
- Sometimes two answers are both grammatically valid, but one is clearer, safer, or sounds more like you.
- Given `(prompt, chosen, rejected)`, DPO keeps a frozen copy of the SFT model ($\pi_{\text{ref}}$) and directly nudges the policy $\pi_\theta$ to assign higher relative probability to `chosen` over `rejected`, without drifting too far from $\pi_{\text{ref}}$.

### 8.3 Reasoning RL (GRPO — Group Relative Policy Optimization)
- For math, logic, or code, you don't need human labels—you have a **verifier** (`reward = 1.0` if right, `0.0` if wrong).
- For each prompt, sample a group of $G$ candidate solutions, score them with the verifier, and reinforce whichever candidates beat the group average. Over thousands of rollouts, the model discovers helpful intermediate "scratchpad" reasoning behaviors because those traces win higher rewards!

---

## 9. How This Connects to Building `LLMshan`

Every concept above is something you will build directly in this repo:

1. **Foundations (`autograd.py`, `nn_scratch.py`):** Build the backprop engine, `Linear`, `RMSNorm`, `SwiGLU`, and `AdamW` from scratch so nothing feels like magic.
2. **Language Engine (`tokenizer.py`, `transformer.py`, `train.py`, `generate.py`):** Wire those bricks into BPE + Causal Attention + Blocks, verify zero future-token leakage, overfit 1 batch, train on real text, and sample with a KV cache.
3. **Assistant & Serving (`prepare_chat.py`, `post_train.py`, `rl_grpo.py`, `server.py`):** Specialize the model on chat/group-chat data or reasoning tasks, then wrap it in FastAPI so you can ping it from anywhere.

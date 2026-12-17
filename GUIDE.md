# Building a Minimal LLM from the Basics

This guide walks you through building a working, GPT/Llama-style Large Language Model from scratch in Python and PyTorch—following the core technical progression of **CMU 10-202 (Introduction to Modern AI)** while skipping Colab/marimo notebooks and `mugrade` submission boilerplate.

Each stage gives you:
1. **What to build** (files, components, tensor shapes)
2. **Core concepts** (the math and mechanics)
3. **Self-checks** (tests to verify your code without an autograder)

---

## Suggested Repo Layout

Keep each stage modular so you can test pieces independently and swap in faster PyTorch primitives once you've implemented a component yourself:

```text
LLMshan/
├── .gitignore            # Ignore data/, .venv/, and *.pt checkpoints (keep chats private!)
├── GUIDE.md              # This roadmap
├── helpers.py            # Stage 1: basic tensor & math utilities
├── autograd.py           # Stage 2: minimal reverse-mode autograd engine
├── nn_scratch.py         # Stage 3: Linear, Norm, Activations, AdamW from scratch
├── tokenizer.py          # Stage 4: char-level + Byte-Pair Encoding (BPE)
├── transformer.py        # Stage 5: Causal Attention, Transformer Block, GPT/Llama LM
├── train.py              # Stage 6: pretraining loop, LR schedule, checkpointing
├── generate.py           # Stage 6: sampling (temperature, top-k/top-p, KV cache)
├── prepare_chat.py       # Stage 7B: Pixel Google Messages XML export parser & cleaner
├── post_train.py         # Stage 7: Chat SFT + DPO
├── rl_grpo.py            # Stage 8: Reasoning RL (GRPO on verifiable tasks)
├── server.py             # Stage 9: FastAPI server to ping LLMshan externally
└── data/                 # Raw chat exports & processed datasets (gitignored)
```

---

## Stage 0: Environment Setup

Set up a local Python virtual environment with PyTorch and NumPy. On Apple Silicon Macs, PyTorch's `mps` backend accelerates training significantly over `cpu`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch numpy requests
```

Verify your device:

```python
import torch

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
print("Using device:", device)
```

---

## Stage 1: Tensors, Linear Algebra & Linear Classification

**Goal:** Build intuition for shapes, broadcasting, matrix multiplication, softmax, and cross-entropy loss before using neural network layers.

### What to implement (`helpers.py`)
1. **Basic ops** (finish `helpers.py` using NumPy or PyTorch tensors):
   - Vector/matrix addition, dot product, matrix multiplication (`@`), broadcasting checks.
2. **Numerically stable Softmax:**
   - Given logits $z \in \mathbb{R}^{B \times C}$:
     $$\text{softmax}(z_i) = \frac{\exp(z_i - \max_j z_j)}{\sum_k \exp(z_k - \max_j z_j)}$$
   - Subtracting $\max(z)$ prevents `exp` overflow (`inf`/`nan`).
3. **Cross-Entropy Loss (via Log-Sum-Exp):**
   - For logits $z$ and integer targets $y \in \{0, \dots, C-1\}$:
     $$\mathcal{L}(z, y) = -\log \text{softmax}(z)_y = -z_y + \log \sum_k \exp(z_k)$$
4. **Linear Classifier with Manual Gradients:**
   - Model: $\hat{y} = XW + b$, where $X \in \mathbb{R}^{B \times D}, W \in \mathbb{R}^{D \times C}, b \in \mathbb{R}^C$.
   - Derive and code the analytical gradients $\nabla_W \mathcal{L}$ and $\nabla_b \mathcal{L}$ without `.backward()`, then run a gradient-descent loop on synthetic 2D blobs (e.g., 3 Gaussian clusters).

### Self-checks
- `softmax(z).sum(dim=-1)` is `1.0` for all rows, even when `z` contains values like `[1000.0, 1001.0, 999.0]`.
- Compare your analytical $\nabla_W \mathcal{L}$ against finite differences: `(L(W + eps) - L(W - eps)) / (2 * eps)`.
- Loss on your 2D synthetic classification dataset drops close to `0` and accuracy reaches `> 95%`.

---

## Stage 2: Automatic Differentiation from Scratch

**Goal:** Understand how `loss.backward()` actually works under the hood before relying on `torch.autograd`.

### What to implement (`autograd.py`)
Build a minimal `Value` (scalar) or `Tensor` (NumPy-backed) class with:
- `.data`: the forward value
- `.grad`: accumulated gradient (initialized to `0`)
- `._prev`: set of input nodes that produced this node
- `._backward`: closure that propagates $\frac{\partial \mathcal{L}}{\partial \text{out}}$ into each input's `.grad`

Implement forward + backward rules for:
- Addition (`+`), multiplication (`*`), power/negation/subtraction
- Matrix multiplication (`@`) and `.sum()` (if building a `Tensor` autograd)
- Activation: `tanh` or `relu`
- `exp` and `log`

Implement `backward()` on the root loss node:
1. Build a **topological ordering** of the computation graph via DFS.
2. Set `root.grad = 1.0`.
3. Iterate in **reverse** topological order and call `node._backward()`.
   *(Critical detail: always **accumulate** `+=` into `.grad`, never overwrite `=`, because a variable used twice receives gradients from both paths.)*

### Self-checks
- Build a small expression like `y = (a * b + c).tanh()`, call `y.backward()`, and assert `a.grad`, `b.grad`, `c.grad` match `torch.tensor(..., requires_grad=True)` within `1e-5`.
- Train a tiny 2-layer MLP on XOR or 2D spirals using **only** your `autograd.py`.

> **Note:** From Stage 3 onward, use `torch.Tensor` with PyTorch's native autograd so your LLM trains in seconds/minutes instead of hours, while still writing the layers, attention, and training loops yourself.

---

## Stage 3: Neural Network Building Blocks & Optimizers

**Goal:** Implement the core layers and optimizers from raw `torch.Tensor` operations (`torch.nn.Module` optional for parameter tracking, but avoid `nn.Linear`, `nn.LayerNorm`, `nn.MultiheadAttention`, and `torch.optim`).

### What to implement (`nn_scratch.py`)
1. **`Linear(in_features, out_features)`**
   - Initialize `W` with scaled random normal (e.g., $\mathcal{N}(0, 1/\sqrt{d_{\text{in}}})$) and `b` with zeros.
   - Forward: `x @ W + b`.
2. **Normalization — `RMSNorm(dim)` (and/or `LayerNorm`)**
   - Modern LLMs (Llama, Qwen, Gemma) prefer `RMSNorm`:
     $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$
   - Keep `gamma` as a learnable parameter initialized to `ones(dim)`.
3. **Activations — `GELU` and `SwiGLU`**
   - $\text{SiLU}(x) = x \cdot \sigma(x)$
   - SwiGLU FFN block: $\text{SwiGLU}(x) = (\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})) W_{\text{down}}$.
4. **Optimizer — `AdamW`**
   - Maintain per-parameter first moment $m_t$, second moment $v_t$, and step $t$:
     - $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$
     - $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$
     - Bias-corrected $\hat{m}_t = m_t / (1 - \beta_1^t)$, $\hat{v}_t = v_t / (1 - \beta_2^t)$
     - Decoupled weight decay: $\theta \leftarrow \theta - \eta \lambda \theta - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$

### Self-checks
- Compare `RMSNorm` output against `torch.nn.RMSNorm` (if available) or manual formula on random `(2, 4, 8)` tensors.
- Train a 3-layer MLP with your `Linear` + `SwiGLU` + `RMSNorm` + `AdamW` on a non-linear 2D spiral dataset and verify smooth convergence.

---

## Stage 4: Tokenization (Char-Level + BPE)

**Goal:** Convert raw text into integer token IDs and back.

### Step 4A: Character-Level Tokenizer (Fast Start)
Implement a quick char-level tokenizer first so you can test your Transformer in Stage 5 immediately:
- Collect `sorted(set(text))` as vocabulary (`vocab_size` ~65 on TinyShakespeare).
- `encode(s: str) -> list[int]`
- `decode(ids: list[int]) -> str`

### Step 4B: Minimal Byte-Pair Encoding (BPE) (`tokenizer.py`)
Real LLMs operate on subword tokens learned via BPE over UTF-8 bytes (`list(text.encode("utf-8"))`, base vocab `0..255`):
1. Start with a sequence of integer token IDs (bytes `0..255`).
2. Count frequency of every adjacent pair `(id_a, id_b)`.
3. Pick the most frequent pair and assign it a new token ID (`256`, `257`, ..., up to `vocab_size`).
4. Replace all occurrences of `(id_a, id_b)` with the new ID and store `merges[(id_a, id_b)] = new_id`.
5. For `encode(text)`: start from UTF-8 bytes and repeatedly apply learned merges in creation order (earliest merge first).
6. For `decode(ids)`: map each ID back to its byte sequence using the vocab dictionary and `.decode("utf-8", errors="replace")`.

### Self-checks
- `decode(encode(s)) == s` on ASCII, punctuation, whitespace, and emojis/Unicode.
- Compression ratio: BPE with `vocab_size=512` or `1024` produces noticeably fewer tokens than `len(text.encode("utf-8"))`.

---

## Stage 5: The Decoder-Only Transformer

**Goal:** Implement the architecture shared by GPT, Llama, and modern open-weights LLMs.

### Shape Conventions
- `B`: batch size
- `T`: sequence length (context window)
- `D`: model embedding dimension (`d_model`)
- `H`: number of attention heads (`d_head = D // H`)

### What to implement (`transformer.py`)
1. **Causal Self-Attention (`CausalSelfAttention`)**
   - Project input $x \in \mathbb{R}^{B \times T \times D}$ to $Q, K, V \in \mathbb{R}^{B \times T \times D}$.
   - Reshape and transpose to `(B, H, T, d_head)`.
   - *(Optional upgrade)* Apply **RoPE** (Rotary Position Embeddings) to $Q$ and $K$ instead of learned positional embeddings.
   - Compute attention scores:
     $$A = \frac{Q K^\top}{\sqrt{d_{\text{head}}}} \in \mathbb{R}^{B \times H \times T \times T}$$
   - Apply **causal mask** so token $t$ cannot attend to positions $> t$:
     set upper triangle (`torch.triu(..., diagonal=1)`) to `-inf` before `softmax`.
   - Attention weights $P = \text{softmax}(A, \text{dim}=-1)$, output $O = P V$.
   - Transpose & reshape back to `(B, T, D)` and apply output projection $W_O$.
2. **Pre-Norm Transformer Block (`Block`)**
   ```python
   x = x + self.attn(self.norm1(x))
   x = x + self.mlp(self.norm2(x))
   ```
3. **Full Language Model (`MinimalLLM`)**
   - Token embedding table `wte`: `(vocab_size, D)`
   - Positional embedding `wpe`: `(max_seq_len, D)` *(omit if using RoPE)*
   - Stack of `n_layers` `Block`s
   - Final `RMSNorm(D)`
   - LM head `Linear(D, vocab_size, bias=False)` (optionally tie weights with `wte.weight`)
   - Forward returns `logits` of shape `(B, T, vocab_size)` and, if `targets` are passed, cross-entropy loss over flattened `(B*T, vocab_size)` logits and `(B*T,)` targets.

### Self-checks (Crucial!)
1. **Shape check:** Input `(2, 16)` produces logits `(2, 16, vocab_size)`.
2. **Causal leakage test (never skip this!):**
   - Run `logits_1 = model(x)` for `x` of shape `(1, 16)`.
   - Modify `x[:, 10:]` to random tokens and run `logits_2 = model(x)`.
   - Assert `torch.allclose(logits_1[:, :10], logits_2[:, :10], atol=1e-6)`.
   - If this fails, your causal mask or normalization has future-token leakage!
3. **Initial loss sanity check:** At initialization, logits are roughly uniform, so initial cross-entropy loss should be close to $\ln(\text{vocab\_size})$ (e.g., for `vocab_size=65`, $\ln(65) \approx 4.17$).

---

## Stage 6: Pretraining & Text Generation

**Goal:** Train your Transformer on real text and generate samples from it.

### Recommended Starter Config (Fast on Mac MPS / CPU)
Start small so you can iterate in under 2–5 minutes:
- Dataset: **TinyShakespeare** (~1.1 MB text, download via `requests` into `data/input.txt`)
- `vocab_size`: ~65 (char-level) or `512–2048` (your BPE tokenizer)
- `max_seq_len` (`T`): `128` (or `256`)
- `n_layers`: `4`
- `n_heads`: `4`
- `d_model`: `128` (or `256`)
- `batch_size`: `32`

### What to implement (`train.py`)
1. **Batch sampler:** Split data 90% train / 10% val. Sample random offsets `i` and slice:
   - `x = data[i : i + T]`
   - `y = data[i + 1 : i + T + 1]`
2. **Training loop:**
   - Forward pass -> `loss`
   - `optimizer.zero_grad()` -> `loss.backward()`
   - Gradient clipping (`clip_grad_norm_(params, 1.0)`)
   - `optimizer.step()`
   - Warmup + cosine learning-rate decay (e.g., peak LR `3e-4` to `1e-3` for small models)
3. **Periodic evaluation & checkpointing:** Every ~100–250 steps, evaluate mean val loss over 20 batches with `torch.no_grad()` and save model weights (`torch.save`).

### What to implement (`generate.py`)
1. **Autoregressive decoding loop:**
   - Start with prompt token IDs `(1, t)`.
   - Crop to last `max_seq_len` tokens, run forward, take `logits[:, -1, :]`.
   - Apply **temperature** scaling (`logits / temp`), optional **top-k** or **top-p (nucleus)** filtering, `softmax`, and `torch.multinomial`.
   - Append sampled token and repeat.
2. *(Optional systems upgrade)* **KV Cache:** Cache `K` and `V` tensors per layer during decoding so generating token `t+1` only runs attention for the single new token `(1, 1, D)` against cached `(1, H, t, d_head)` keys/values instead of recomputing the whole prefix.

### Self-checks
1. **Overfit 1 batch:** Before training on the full dataset, train on a single fixed batch `(B=4, T=32)` for 200 steps. Loss must drop below `0.1`. If it doesn't, debug your optimizer, residual connections, or loss reshaping first.
2. **Full run:** Val loss on TinyShakespeare should drop from `~4.17` down to `< 1.6` (char-level), and samples should form recognizable words, speaker names, and line breaks.

---

## Stage 7: Post-Training — Chat SFT & DPO

**Goal:** Turn a next-token base model into a chat/instruction follower, then align preferences.

*(Note: A tiny 1M–10M parameter model trained from scratch on TinyShakespeare won't have broad world knowledge, so for Stage 7 & 8 you can either use a tiny synthetic task—like arithmetic, Q&A patterns, or reversing strings—or fine-tune a small pretrained checkpoint like `GPT-2 small` / `Qwen` later.)*

### Part A: Supervised Fine-Tuning (SFT) (`post_train.py`)
1. **Chat Template & Special Tokens:**
   Add special tokens like `<|user|>`, `<|assistant|>`, `<|eos|>`:
   ```text
   <|user|>Reverse the word "hello"<|assistant|>olleh<|eos|>
   ```
2. **Loss Masking:**
   - You want the model to learn *how to answer*, not *how to repeat user prompts*.
   - Set target labels to `-100` (`ignore_index=-100` in cross-entropy) for all user prompt tokens, and keep real target token IDs only for `<|assistant|>` response tokens + `<|eos|>`.
3. **Training:** Fine-tune your Stage 6 checkpoint with a lower learning rate (e.g., `1e-4` or `5e-5`) for a few epochs.

### Part B: Direct Preference Optimization (DPO) (`post_train.py`)
Given triples `(prompt, chosen_response, rejected_response)`:
1. Keep a frozen copy of your SFT model as the **reference policy** $\pi_{\text{ref}}$.
2. Write a helper `sequence_logprob(model, input_ids, response_mask)` that sums the log-probabilities of only the response tokens.
3. Compute the DPO loss:
   $$\mathcal{L}_{\text{DPO}} = -\log \sigma\left( \beta \left[ (\log \pi_\theta(y_w|x) - \log \pi_{\text{ref}}(y_w|x)) - (\log \pi_\theta(y_l|x) - \log \pi_{\text{ref}}(y_l|x)) \right] \right)$$
   where $y_w$ is `chosen`, $y_l$ is `rejected`, and $\beta \approx 0.1$.

### Self-checks
- **SFT:** Prompting with `<|user|>...<|assistant|>` produces the expected style/format and stops cleanly at `<|eos|>`.
- **DPO:** `log_prob(chosen) - log_prob(rejected)` increases over training steps while KL divergence from $\pi_{\text{ref}}$ stays bounded.

---

## Stage 7B (Group Chat Track): Make It Sound Like You

**Goal:** Adapt Stage 7 SFT to a real 3-person text group chat from your Pixel so the bot replies in your voice.

> **Important expectation check:** Training purely from random weights on one group chat (usually a few hundred KB to a few MB) only teaches surface-level phrasing/slang ("style mimicry"), not real English comprehension. To get a bot that actually understands context *and* texts like you:
> - **Learn the mechanics first** on your Stage 5–6 from-scratch model.
> - **For a real bot**, either pretrain on a larger general corpus first, or load **GPT-2 (124M)** weights into your Stage 5 Transformer (same decoder-only layout with `LayerNorm`, `GELU`, and `tiktoken` BPE) and fine-tune it on your group chat.

### Step 1: Export the Group Chat from Your Pixel (Google Messages)
Google Messages on Pixel is separate from Google Chat, so **Google Takeout will not include it**. Use one of these two methods:

1. **SMS Backup & Restore (Recommended — full XML export):**
   - Install **SMS Backup & Restore** (by SyncTech) from the Google Play Store.
   - Tap **Set Up a Backup** → turn **off** Call Logs → under **Advanced Options**, turn **off** MMS media/attachments so you only export text.
   - Run the backup locally (or to Google Drive) and copy the `.xml` file into `data/` (or use the app's **Export from Backups → Specific Conversations** for just that thread).
   - *(Group texts and RCS threads in Google Messages are stored as `<mms>` entries containing participant addresses and text `<part>` elements.)*
2. **Google Messages for Web (Alternative for shorter histories):**
   - Open `messages.google.com/web`, pair your Pixel via QR code, open the group chat, scroll up to load history, and scrape visible message elements from the browser DevTools console into JSON.

**Privacy first:** Add `data/` and `*.pt` to `.gitignore` immediately so private messages never get committed to GitHub.

### Step 2: Parse & Clean the Export (`prepare_chat.py`)
1. Parse the XML with Python's built-in `xml.etree.ElementTree`, filter to your 3-person thread, and sort chronologically by timestamp.
2. Map participant phone numbers/addresses to stable tags: `<|friend1|>`, `<|friend2|>`, and `<|me|>`.
3. Clean up messaging artifacts:
   - Strip tapback/reaction stubs (e.g., `Liked "..."`, `Laughed at "..."`), empty media-only rows, and tracking URLs.
   - Merge consecutive texts sent by the same person within ~2–3 minutes into one turn.
4. Slice into sliding context windows ending with a `<|me|>` reply + `<|eos|>`:
   ```text
   <|friend1|> yo where are we eating
   <|friend2|> idk maybe tacos
   <|me|> down for tacos, gimme 10 min<|eos|>
   ```

### Step 3: Speaker-Masked SFT (`post_train.py`)
- Apply the same Stage 7 loss masking (`ignore_index=-100`) to all `<|friend1|>` and `<|friend2|>` tokens so the model reads their messages as context but **only trains to predict `<|me|>`'s replies**.
- At inference, pass the last several group messages ending with `<|me|>` and stop generation at `<|eos|>` (or if it starts generating another speaker's tag).

---

## Stage 8: Reasoning Models & Reinforcement Learning (GRPO)

**Goal:** Teach a model to improve on verifiable tasks via trial-and-error RL (the core idea behind modern reasoning models).

### What to implement (`rl_grpo.py`)
1. **Verifiable Environment:** Pick a task where Python can score answers deterministically with reward `1.0` or `0.0` (e.g., 2-digit addition, simple algebra, or sorting a short list inside `<answer>...</answer>` tags).
2. **GRPO Loop (Group Relative Policy Optimization):**
   For each prompt $x$ in a batch:
   - Sample a **group** of $G$ completions $\{o_1, \dots, o_G\}$ from the current policy $\pi_\theta$ (with temperature $> 0$).
   - Score each completion with your verifier: $r_i \in \{0.0, 1.0\}$.
   - Compute **group-relative advantages** (no separate value/critic network needed!):
     $$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r) + \epsilon}$$
   - Update $\theta$ using the clipped surrogate objective over the completion tokens + a small KL penalty against the frozen SFT reference $\pi_{\text{ref}}$.

### Self-checks
- Track **mean reward** and **pass@1 accuracy** on held-out prompts across RL steps.
- Verify the model doesn't collapse to degenerate constant outputs (watch entropy / KL from $\pi_{\text{ref}}$).

---

## Stage 9: Serve `LLMshan` Externally (`server.py`)

**Goal:** Wrap your trained model in a lightweight HTTP API so you (or friends) can ping `LLMshan` from outside your laptop.

### 1. Install Server Dependencies
```bash
pip install fastapi uvicorn pydantic
```

### 2. Build the API (`server.py`)
1. **Load once on startup:** Load your tokenizer and best checkpoint (`model.eval()`) inside FastAPI's `lifespan` handler so requests don't reload weights every time.
2. **Endpoints:**
   - `GET /health`: returns `{"status": "ok"}` for quick uptime/ping checks.
   - `POST /chat`: accepts JSON like `{"messages": [{"sender": "friend1", "text": "yo"}], "temperature": 0.8, "max_tokens": 80}`, formats the prompt ending with `<|me|>`, runs generation inside `with torch.no_grad():` (with a `threading.Lock()` if needed), and returns `{"reply": "..."}`.
3. **Require an API key before exposing publicly:**
   - Check an `Authorization: Bearer <token>` header against an environment variable (`LLMSHAN_API_KEY`) and return `401` on mismatch.
   - Clamp `max_tokens` (e.g., `<= 200`) and input length so nobody can trigger an OOM.

Run locally:
```bash
export LLMSHAN_API_KEY="pick-a-strong-secret"
uvicorn server:app --host 0.0.0.0 --port 8000
```

### 3. Make It Pingable from Outside
Pick whichever matches how you want to use it:
- **Fastest (instant HTTPS URL from your Mac):**
  - **Cloudflare Quick Tunnel:** `cloudflared tunnel --url http://localhost:8000` (no account needed for quick tests; gives an instant `https://*.trycloudflare.com` URL).
  - Or **ngrok:** `ngrok http 8000`.
- **Private (only your phone / devices can reach it):**
  - **Tailscale:** Install Tailscale on your Mac and Pixel; ping `http://<mac-tailscale-ip>:8000/chat` directly (or use Tailscale Funnel for public HTTPS).
- **Always-on 24/7 (doesn't sleep when your Mac closes):**
  - Package `server.py`, `transformer.py`, `tokenizer.py`, and your saved `.pt` weights onto a small cloud VM / container host (Fly.io, Railway, Render, or a cheap VPS). A small 10M–124M parameter model runs text generation fine on CPU without a GPU.

### Self-checks
- Local health check: `curl http://localhost:8000/health` returns `{"status":"ok"}`.
- Auth check: `POST /chat` without the Bearer token returns `401`.
- External ping (from your phone off Wi-Fi or another machine):
  ```bash
  curl -X POST https://<your-public-url>/chat \
    -H "Authorization: Bearer $LLMSHAN_API_KEY" \
    -H "Content-Type: application/json" \
    -d '{"messages": [{"sender": "friend1", "text": "where we going tonight"}]}'
  ```

---

## Recommended Order of Execution

If you want the fastest feedback loop:
1. **Stage 1 + Stage 2** (`helpers.py`, `autograd.py`) — 1–2 sessions to master gradients & backprop.
2. **Stage 3 + Stage 4A** (`nn_scratch.py`, char tokenizer) — 1 session to get layers & optimizer ready.
3. **Stage 5 + Stage 6** (`transformer.py`, `train.py`, `generate.py`) — get your first real text-generating LLM running!
4. **Stage 4B + Stage 7 / 7B + Stage 8** (`tokenizer.py` BPE, `prepare_chat.py`, `post_train.py`, `rl_grpo.py`) — add BPE, train on your Pixel group chat, and try DPO/GRPO.
5. **Stage 9** (`server.py`) — expose `LLMshan` over HTTP + a tunnel or VPS so you can ping it from anywhere.

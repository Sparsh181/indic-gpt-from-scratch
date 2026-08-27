# Phase 2 Model Architecture & Specification

## 1. Architectural Philosophy & Constraints

In compliance with the project guidelines:
- Fully implemented from primitive PyTorch modules (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`).
- Zero reliance on pre-built Transformer packages (no `nn.TransformerEncoder`, `nn.TransformerDecoder`, or HuggingFace model abstractions).
- Two completely independent models with distinct tokenizers, independent weights, and dedicated vocabulary sizes (~26.68M parameters each).

---

## 2. Mathematical Formulations & Tensor Transformations

### 2.1 Input Representation Layer
$$\text{Input: } X \in \{0, \dots, V-1\}^{B \times T}$$
$$\text{Token Embedding: } E_{tok} = W_E[X] \in \mathbb{R}^{B \times T \times d}$$
$$\text{Position Embedding: } E_{pos} = W_{pos}[0 \dots T-1] \in \mathbb{R}^{1 \times T \times d}$$
$$E = \text{Dropout}(E_{tok} + E_{pos}) \in \mathbb{R}^{B \times T \times d}$$

### 2.2 Multi-Head Causal Self-Attention
For sequence representation $H \in \mathbb{R}^{B \times T \times d}$:
$$Q = H W_Q, \quad K = H W_K, \quad V = H W_V \quad (W_Q, W_K, W_V \in \mathbb{R}^{d \times d})$$
$$\text{Reshape & Transpose: } (B, T, d) \rightarrow (B, h, T, d_k), \quad d_k = d / h = 64$$
$$\text{Raw Scores: } S = \frac{Q K^\top}{\sqrt{d_k}} \in \mathbb{R}^{B \times h \times T \times T}$$
$$\text{Causal Masking: } S_{ij}^{masked} = \begin{cases} S_{ij} & \text{if } j \le i \\ -10^9 & \text{if } j > i \end{cases}$$
$$\text{Attention Probabilities: } A = \text{Softmax}(S^{masked}, \text{dim}=-1) \in \mathbb{R}^{B \times h \times T \times T}$$
$$\text{Context Heads: } C_{heads} = A V \in \mathbb{R}^{B \times h \times T \times d_k}$$
$$\text{Concatenation & Output: } C = \text{Transpose}(C_{heads}) \in \mathbb{R}^{B \times T \times d}$$
$$\text{Output: } \text{MHA}(H) = \text{Dropout}(C W_O) \in \mathbb{R}^{B \times T \times d}$$

### 2.3 Position-Wise Feed-Forward Network
$$\text{FFN}(x) = \text{Dropout}( \text{GELU}( x W_1 + b_1 ) W_2 + b_2 )$$
$$W_1 \in \mathbb{R}^{d \times d_{ff}}, \quad W_2 \in \mathbb{R}^{d_{ff} \times d}, \quad d_{ff} = 4 \times d = 1536$$

### 2.4 Pre-Layer Normalization Decoder Block
$$\tilde{x} = x + \text{MHA}(\text{LN}_1(x))$$
$$\text{Block}(x) = \tilde{x} + \text{FFN}(\text{LN}_2(\tilde{x}))$$

---

## 3. Parameter Breakdown Table

| Layer Component | Tensor Shape | Model H (Hindi) | Model L (Assamese) |
| :--- | :--- | :---: | :---: |
| **Token Embeddings** | $(V, d)$ | $32000 \times 384 = 12,288,000$ | $16000 \times 384 = 6,144,000$ |
| **Positional Embeddings** | $(T_{max}, d)$ | $512 \times 384 = 196,608$ | $512 \times 384 = 196,608$ |
| **Attention $W_Q, W_K, W_V$** | $8 \times 3 \times (d, d)$ | $8 \times 3 \times (384 \times 384 + 384) = 3,548,160$ | $3,548,160$ |
| **Attention Output $W_O$** | $8 \times (d, d)$ | $8 \times (384 \times 384 + 384) = 1,176,576$ | $1,176,576$ |
| **FFN Intermediate $W_1$** | $8 \times (d, d_{ff})$ | $8 \times (384 \times 1536 + 1536) = 4,732,416$ | $4,732,416$ |
| **FFN Projection $W_2$** | $8 \times (d_{ff}, d)$ | $8 \times (1536 \times 384 + 384) = 4,713,984$ | $4,713,984$ |
| **Block LayerNorms** | $8 \times 2 \times 2d$ | $8 \times 2 \times (2 \times 384) = 24,576$ | $24,576$ |
| **Final LayerNorm** | $2d$ | $2 \times 384 = 768$ | $768$ |
| **LM Output Head** | $(d, V)$ | $0$ (Tied with Token Embeddings) | $16000 \times 384 = 6,144,000$ (Untied) |
| **TOTAL PARAMETERS** | — | **26,681,088** (**26.68M**) | **26,681,088** (**26.68M**) |

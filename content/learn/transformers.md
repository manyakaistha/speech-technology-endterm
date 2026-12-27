After [RNNs, LSTMs and attention](learn-rnn.html), you already know how attention lets a decoder look back at every encoder frame instead of squeezing a whole utterance into one fixed vector. The open problem is the recurrence underneath it: because hidden state $h_t$ waits for $h_{t-1}$, training cannot run all time steps at once, and distant tokens still communicate through a long chain of steps. A **Transformer** keeps the attention, drops the recurrence, and lets every token talk directly to every other token in one step. Here you learn self-attention with queries, keys, and values, why we scale by $\sqrt{d_k}$, multi-head attention, masking and parallelism, cross-attention, positional encoding, residual blocks with layer normalisation and feed-forward networks, the full encoder-decoder diagram, and what changes when the input is speech.

:::pre Before you start
- Dot products, matrix multiplication and shapes, variance, softmax, and gradients: [Maths you need first](learn-foundations.html).
- ReLU, linear layers, softmax with cross-entropy, and gradient flow: [Neural network basics](learn-nets.html).
- Sliding filters, stride, and shrinking a 16 kHz waveform into frames: [CNNs for speech](learn-cnn.html).
- Hidden states, encoder-decoder models, and additive attention (Bahdanau): [RNNs, LSTMs and attention](learn-rnn.html).
- Acoustic frames and log-mel features as sequence inputs: [Spectrograms and MFCCs](learn-features.html).
:::

## Self-attention: query, key, and value

**The problem.** Suppose you say "the bank by the river was flooded" and the recogniser turns it into a sequence of word vectors. An RNN reads left to right, so the vector for "bank" only hears about "river" if a chain of hidden states carries that clue across three steps without fading. Meanwhile, ordinary encoder-decoder attention only connects a decoder to an encoder; it does not let tokens inside the same sentence reshape each other directly.

**The idea.** Think of a soft dictionary lookup. Each token holds three cards at once: a **query** stating what it is looking for, a **key** advertising what it contains, and a **value** holding the actual information it will pass along if picked. Unlike a strict dictionary that grabs one exact entry, **self-attention** compares one token's query against every token's key, turns those match scores into weights that sum to $1$, and returns a weighted blend of all the values. Every token gets to pull context straight from every other token in a single step, whether they are neighbours or fifty words apart.

**The mechanism.** Pack a sequence of $T$ token vectors into a matrix $X$ with $T$ rows and $d_{\text{model}}$ columns. Each row $x_i$ is one token's embedding (for example, a word vector or a speech frame vector). The layer stores three learned projection matrices: $W^Q$ for queries, $W^K$ for keys, and $W^V$ for values. Multiply every token vector by those same matrices:

$$q_i = x_i W^Q, \qquad k_i = x_i W^K, \qquad v_i = x_i W^V.$$

In matrix form, all $T$ positions are projected at once:

$$Q = X W^Q, \qquad K = X W^K, \qquad V = X W^V.$$

Notice what stays fixed and what changes. Each position $i$ has a different input row $x_i$, so its query $q_i$, key $k_i$, and value $v_i$ are unique to position $i$. The learned matrices $W^Q$, $W^K$, and $W^V$ have no position index $i$: they are **shared across all positions** in the sequence. That parameter sharing lets the same attention layer accept a 3-token phrase or a 300-frame utterance without inventing extra weights for each slot.

Let $d_k$ be the length of each query and key vector, and $d_v$ be the length of each value vector. Self-attention then runs four steps:

1. **Score similarity:** compute the dot product between every query row and every key row via $Q K^\top$. Entry $(i, j)$ is $q_i \cdot k_j$: large and positive when query $i$ matches key $j$, near zero or negative when they disagree.
2. **Scale:** divide every score by $\sqrt{d_k}$. The next section proves why this keeps training alive when $d_k$ is large.
3. **Normalise with softmax:** apply $\operatorname{softmax}$ along each row (across all keys $j$ for a fixed query $i$). Now every row contains non-negative **attention weights** that sum to $1$.
4. **Blend values:** multiply the weight matrix by $V$. Row $i$ of the output is a weighted sum of all value rows $v_j$.

Put together, the equation is:

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V.$$

**Worked example.** Take three tokens ($T = 3$) with $d_{\text{model}} = 2$ and $d_k = d_v = 2$. Start from the input matrix $X$ and three shared weight matrices:

$$X = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}, \quad W^Q = \begin{bmatrix} 1 & 0 \\ 1 & 2 \end{bmatrix}, \quad W^K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \quad W^V = \begin{bmatrix} 2 & 0 \\ 0 & 3 \end{bmatrix}.$$

First project every token using the same $W^Q, W^K, W^V$:

$$Q = X W^Q = \begin{bmatrix} 1 & 0 \\ 1 & 2 \\ 2 & 2 \end{bmatrix}, \quad K = X W^K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \\ 1 & 2 \end{bmatrix}, \quad V = X W^V = \begin{bmatrix} 2 & 0 \\ 0 & 3 \\ 2 & 3 \end{bmatrix}.$$

Check row 3 of $Q$: $[1, 1]\begin{bmatrix}1 & 0\\1 & 2\end{bmatrix} = [1\cdot 1 + 1\cdot 1,\; 1\cdot 0 + 1\cdot 2] = [2, 2]$.

Next compute raw dot-product scores $Q K^\top$ (shape $3 \times 3$):

$$Q K^\top = \begin{bmatrix} 1 & 0 \\ 1 & 2 \\ 2 & 2 \end{bmatrix} \begin{bmatrix} 1 & 0 & 1 \\ 1 & 1 & 2 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 1 \\ 3 & 2 & 5 \\ 4 & 2 & 6 \end{bmatrix}.$$

Check row 2: $[1, 2]\cdot[1, 1] = 3$, $[1, 2]\cdot[0, 1] = 2$, and $[1, 2]\cdot[1, 2] = 5$.

Now divide every entry by $\sqrt{d_k} = \sqrt{2} \approx 1.4142$:

$$\frac{Q K^\top}{\sqrt{2}} \approx \begin{bmatrix} 0.7071 & 0.0000 & 0.7071 \\ 2.1213 & 1.4142 & 3.5355 \\ 2.8284 & 1.4142 & 4.2426 \end{bmatrix}.$$

Apply softmax to each row separately:

- **Row 1:** $e^{0.7071} \approx 2.0281$, $e^0 = 1$, $e^{0.7071} \approx 2.0281$. Sum $\approx 5.0562$. Dividing gives $[0.4011,\; 0.1978,\; 0.4011]$. Notice tokens 1 and 3 tie because both have identical scores.
- **Row 2:** $e^{2.1213} \approx 8.3421$, $e^{1.4142} \approx 4.1133$, $e^{3.5355} \approx 34.3133$. Sum $\approx 46.7687$. Dividing gives $[0.1784,\; 0.0879,\; 0.7337]$.
- **Row 3:** $e^{2.8284} \approx 16.9188$, $e^{1.4142} \approx 4.1133$, $e^{4.2426} \approx 69.5914$. Sum $\approx 90.6235$. Dividing gives $[0.1867,\; 0.0454,\; 0.7679]$.

Each row sums to $1.0000$. Finally multiply the weight matrix by $V$:

$$\text{output} = \begin{bmatrix} 0.4011 & 0.1978 & 0.4011 \\ 0.1784 & 0.0879 & 0.7337 \\ 0.1867 & 0.0454 & 0.7679 \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 0 & 3 \\ 2 & 3 \end{bmatrix} \approx \begin{bmatrix} 1.6044 & 1.7967 \\ 1.8241 & 2.4649 \\ 1.9092 & 2.4399 \end{bmatrix}.$$

Check row 1: first column is $0.4011(2) + 0.1978(0) + 0.4011(2) = 1.6044$; second column is $0.4011(0) + 0.1978(3) + 0.4011(3) = 1.7967$. Look at what happened for token 2: its highest weight ($0.7337$) lands on token 3, so its output $[1.8241,\; 2.4649]$ moves close to $v_3 = [2, 3]$.

Try entering the query `1, 2`, keys `2, 1; 0, 1`, and values `4, 0; 0, 2` in the interactive box below. Toggle "Divide by $\sqrt{d}$" from No to Yes and notice how scaling pulls the two weights closer together and moves the output slightly away from the winning value vector.

{{widget:attention}}

:::check Given one query $q = [1, 2]$, keys $K = \begin{bmatrix} 2 & 1 \\ 0 & 1 \end{bmatrix}$, and values $V = \begin{bmatrix} 4 & 0 \\ 0 & 2 \end{bmatrix}$, compute the unscaled attention weights and output. What changes if you divide by $\sqrt{2}$?
Raw scores: $q K^\top = [1(2) + 2(1),\; 1(0) + 2(1)] = [4, 2]$.
Unscaled softmax: $e^4 \approx 54.5982$, $e^2 \approx 7.3891$, sum $\approx 61.9873$. Weights are $[0.8808,\; 0.1192]$.
Output: $0.8808[4, 0] + 0.1192[0, 2] \approx [3.5232,\; 0.2384]$.
With $\sqrt{2}$ scaling, the scores drop to $[2.8284,\; 1.4142]$, weights soften to $[0.8044,\; 0.1956]$, and the output shifts to $[3.2177,\; 0.3911]$. Key 1 still wins, but the distribution is less extreme.
:::

:::note Follow the exam prompt on scaling
In a calculation question, read carefully whether it asks for $Q K^\top / \sqrt{d_k}$ or just $Q K^\top$. Always follow the formula printed in the prompt, and add one short sentence noting the standard scaling factor if the prompt omits it.
:::

{{pyq:M25_12}}

{{pyq:M25_5}}

## Scaling dot products and keeping shapes straight

**The problem.** When $d_k = 2$, dividing by $\sqrt{2} \approx 1.414$ barely changes the numbers. In a real Transformer head where $d_k = 64$ or $d_k = 512$, leaving out that division breaks training: the softmax outputs slam against $0$ and $1$, and the gradients flowing backwards shrink close to zero.

**The idea.** Think of a dot product as adding $d_k$ random coin-flip steps together. The more steps you add, the wider the sum spreads out. Dividing by $\sqrt{d_k}$ shrinks the spread right back down to size $1$, keeping softmax in its sensitive middle zone where small changes in a score still change the weights.

**The mechanism.** Suppose the entries of a query $q$ and a key $k$ are independent random numbers with mean $0$ and variance $1$. Each product $q_r k_r$ has mean $0$ and variance $1$. Because the $d_k$ terms are independent, the variance of their sum adds up:

$$\operatorname{Var}(q \cdot k) = \operatorname{Var}\!\left(\sum_{r=1}^{d_k} q_r k_r\right) = d_k.$$

The standard deviation is therefore $\sqrt{d_k}$. When you divide by $\sqrt{d_k}$, variance scales by the square of the divisor:

$$\operatorname{Var}\!\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = \frac{d_k}{(\sqrt{d_k})^2} = 1.$$

Large variance kills softmax gradients. For a softmax probability $p_i$, the derivative with respect to its own input logit $s_i$ is $p_i (1 - p_i)$. When one score is much larger than the rest, $p_i \approx 1$ and the others are near $0$, so $p_i(1 - p_i) \approx 0$. The network stops learning how to adjust the scores.

While checking variance, always keep matrix shapes straight. For a single sequence with $T$ query positions and $S$ key-value positions (for self-attention, $S = T$):

| Matrix | Shape | Role |
| :--- | :---: | :--- |
| Input $X$ | $T \times d_{\text{model}}$ | One row per token |
| $W^Q, W^K$ | $d_{\text{model}} \times d_k$ | Query and key projections |
| $W^V$ | $d_{\text{model}} \times d_v$ | Value projection |
| $Q$ | $T \times d_k$ | Queries for $T$ tokens |
| $K, V$ | $S \times d_k,\; S \times d_v$ | Keys and values for $S$ tokens |
| Scores $Q K^\top / \sqrt{d_k}$ | $T \times S$ | One score per (query, key) pair |
| Attention weights | $T \times S$ | Rows sum to $1$ |
| Output | $T \times d_v$ | One blended value row per query |

If you process a mini-batch of $B$ sequences together, add $B$ at the front of the activations: $Q$ is $(B, T, d_k)$, weights are $(B, T, S)$, and the output is $(B, T, d_v)$.

**Worked example.** Compare two score vectors. When $d_k = 1$, a typical gap between a winning key and two weaker keys might be $[2, 0, 0]$. When $d_k = 64$, the standard deviation grows by $\sqrt{64} = 8$, turning that same relative gap into $[16, 0, 0]$. Run a short Python check:

```python
import math

def softmax(scores):
    exps = [math.exp(s) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]

for name, raw in [("small d_k", [2.0, 0.0, 0.0]),
                  ("large d_k (x8)", [16.0, 0.0, 0.0]),
                  ("large d_k / 8", [2.0, 0.0, 0.0])]:
    p = softmax(raw)
    print(f"{name:15s} -> p1={p[0]:.6f}, p1*(1-p1)={p[0]*(1-p[0]):.6f}")
```

Actual output:

```text
small d_k       -> p1=0.786986, p1*(1-p1)=0.167639
large d_k (x8)  -> p1=1.000000, p1*(1-p1)=0.000000
large d_k / 8   -> p1=0.786986, p1*(1-p1)=0.167639
```

Without scaling, $p_1$ rounds to $1.000000$ and its slope $p_1(1 - p_1)$ vanishes to $0.000000$. Dividing by $\sqrt{64} = 8$ restores the exact same probability ($0.786986$) and healthy gradient ($0.167639$).

In a Monte Carlo check across 2,000 random standard-normal pairs, unscaled dot products had variance $2.02$ at $d_k = 2$, $63.89$ at $d_k = 64$, and $513.74$ at $d_k = 512$. After dividing by $\sqrt{d_k}$, those variances dropped to $1.01$, $1.00$, and $1.00$.

:::check Suppose $d_k = 4$ and raw scores for two keys are $[4, 0]$. Compute softmax and the slope $p_1(1 - p_1)$ both without scaling and after dividing by $\sqrt{d_k}$.
Without scaling: $e^4 \approx 54.5982$, $e^0 = 1$, sum $\approx 55.5982$, so $p = [0.9820,\; 0.0180]$. The slope is $0.9820 \times 0.0180 \approx 0.0177$.
With scaling by $\sqrt{4} = 2$, scores become $[2, 0]$: $e^2 \approx 7.3891$, $e^0 = 1$, sum $\approx 8.3891$, so $p = [0.8808,\; 0.1192]$. The slope rises nearly sixfold to $0.8808 \times 0.1192 \approx 0.1050$.
:::

## Multi-head self-attention and shared weights

**The problem.** One self-attention pass gives each token a single row of attention weights. A single average struggles when a token needs to track two things at once: for instance, the verb "was" in a sentence needs to match its nearby subject "bank" while also tracking the plural/singular cues further away. In speech, one frame may care both about the adjacent formant transition and about a repeated syllable seconds earlier.

**The idea.** Instead of one large spotlight, aim several smaller spotlights in parallel. **Multi-head self-attention** runs $h$ independent attention **heads** at the same time. Each head works in its own smaller projected space, so different heads can specialise in different relationships without averaging them together prematurely.

**The mechanism.** Start from $X$ of shape $(T \times d_{\text{model}})$. Pick $h$ heads and set the per-head sizes to:

$$d_k = d_v = \frac{d_{\text{model}}}{h}.$$

For each head $i = 1, \dots, h$, define its own learned matrices $W_i^Q, W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ and $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$. Compute each head independently:

$$Q_i = X W_i^Q, \qquad K_i = X W_i^K, \qquad V_i = X W_i^V,$$

$$\operatorname{head}_i = \operatorname{Attention}(Q_i, K_i, V_i) = \operatorname{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}}\right) V_i.$$

Each $\operatorname{head}_i$ has shape $(T \times d_v)$. Stack all $h$ head outputs side by side along the feature axis (**concatenation**) to form a matrix of shape $(T \times h d_v)$, which equals $(T \times d_{\text{model}})$. Finally, multiply by a learned output projection matrix $W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$ that mixes information across all heads:

$$\operatorname{MultiHead}(X) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h)\, W^O.$$

Splitting into $h$ heads costs about the same compute as one full-size head. Count the parameters in $Q, K, V$:
- One full head uses three matrices of size $d_{\text{model}} \times d_{\text{model}}$, totaling $3 d_{\text{model}}^2$ weights.
- $h$ heads each use three matrices of size $d_{\text{model}} \times (d_{\text{model}}/h)$, totaling $h \cdot 3 d_{\text{model}} (d_{\text{model}}/h) = 3 d_{\text{model}}^2$ weights, identical.
- Adding the output projection $W^O$ adds $d_{\text{model}}^2$ weights, bringing the whole layer to $4 d_{\text{model}}^2$ weights (ignoring biases). For $d_{\text{model}} = 512$ and $h = 8$, the $Q, K, V$ projections take $786{,}432$ weights and $W^O$ takes $262{,}144$, for $1{,}048{,}576$ total.

Keep the parameter-sharing rule crisp:
- **Shared across token positions:** inside any one head, every token uses the same $W_i^Q, W_i^K, W_i^V$.
- **Not shared across heads:** head 1 and head 2 have distinct $W_i^Q, W_i^K, W_i^V$ so they can learn different lookup rules.
- **Not shared across layers:** layer 1 and layer 2 each own their own matrices.

<figure><svg viewBox="0 0 700 320" role="img" aria-label="Multi-head self-attention splits input X into h parallel attention heads, concatenates their outputs, and multiplies by W_O">
<defs>
<marker id="tr-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#9691a5"/></marker>
<marker id="tr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#c4b2ff"/></marker>
</defs>
<rect x="14" y="122" width="102" height="68" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
<text x="65" y="152" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Input X</text>
<text x="65" y="174" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">T &#215; d_model</text>
<path d="M 116 156 L 144 156 L 144 54 L 166 54" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-arr)"/>
<path d="M 116 156 L 166 156" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-arr)"/>
<path d="M 116 156 L 144 156 L 144 258 L 166 258" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-arr)"/>
<rect x="170" y="20" width="212" height="68" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
<text x="276" y="47" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600">Head 1: Q1, K1, V1</text>
<text x="276" y="70" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">scaled attn (T &#215; d_v)</text>
<rect x="170" y="122" width="212" height="68" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
<text x="276" y="149" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600">Head 2: Q2, K2, V2</text>
<text x="276" y="172" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">scaled attn (T &#215; d_v)</text>
<text x="276" y="210" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="16">&#8230;</text>
<rect x="170" y="224" width="212" height="68" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
<text x="276" y="251" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600">Head h: Qh, Kh, Vh</text>
<text x="276" y="274" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">scaled attn (T &#215; d_v)</text>
<path d="M 382 54 L 410 54 L 410 142 L 430 142" fill="none" stroke="#c4b2ff" stroke-width="2" marker-end="url(#tr-acc)"/>
<path d="M 382 156 L 430 156" fill="none" stroke="#c4b2ff" stroke-width="2" marker-end="url(#tr-acc)"/>
<path d="M 382 258 L 410 258 L 410 170 L 430 170" fill="none" stroke="#c4b2ff" stroke-width="2" marker-end="url(#tr-acc)"/>
<rect x="434" y="114" width="96" height="84" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="482" y="148" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Concat</text>
<text x="482" y="172" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">T &#215; h&#183;d_v</text>
<path d="M 530 156 L 556 156" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-arr)"/>
<rect x="560" y="114" width="126" height="84" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
<text x="623" y="143" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="16" font-weight="600">Linear W_O</text>
<text x="623" y="165" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Output</text>
<text x="623" y="185" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">T &#215; d_model</text>
<text x="350" y="313" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Each head has its own W_Q, W_K, W_V (shared across token positions)</text>
</svg><figcaption>Multi-head self-attention runs $h$ smaller attention heads in parallel, joins their outputs side by side, and mixes them with $W^O$ back to $d_{\text{model}}$.</figcaption></figure>

**Worked example.** Take $T = 2$ tokens, $d_{\text{model}} = 4$, and $h = 2$ heads, so $d_k = d_v = 2$. Let:

$$X = \begin{bmatrix} 1 & 0 & 0 & 1 \\ 0 & 1 & 1 & 0 \end{bmatrix}.$$

Head 1 selects the first two columns of $X$ (scaling the second value column by $2$):

$$Q_1 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad K_1 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad V_1 = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}.$$

Its scaled scores are $\frac{1}{\sqrt{2}}\begin{bmatrix}1 & 0\\0 & 1\end{bmatrix} \approx \begin{bmatrix}0.7071 & 0\\0 & 0.7071\end{bmatrix}$. Since $e^{0.7071} \approx 2.0281$ and $e^0 = 1$ (sum $3.0281$), softmax gives weights $\begin{bmatrix}0.6698 & 0.3302\\0.3302 & 0.6698\end{bmatrix}$: each token prefers itself. Multiplying by $V_1$:

$$\operatorname{head}_1 = \begin{bmatrix} 0.6698 & 0.6605 \\ 0.3302 & 1.3395 \end{bmatrix}.$$

Head 2 reads the last two columns of $X$, and its $W_2^K$ swaps those two columns:

$$Q_2 = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}, \quad K_2 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad V_2 = \begin{bmatrix} 0 & 1 \\ 3 & 0 \end{bmatrix}.$$

Its scaled scores are $\begin{bmatrix}0 & 0.7071\\0.7071 & 0\end{bmatrix}$, so its weights flip to $\begin{bmatrix}0.3302 & 0.6698\\0.6698 & 0.3302\end{bmatrix}$: each token prefers the *other* token. Multiplying by $V_2$:

$$\operatorname{head}_2 = \begin{bmatrix} 2.0093 & 0.3302 \\ 0.9907 & 0.6698 \end{bmatrix}.$$

Concatenate side by side (shape $2 \times 4$):

$$\operatorname{Concat}(\operatorname{head}_1, \operatorname{head}_2) \approx \begin{bmatrix} 0.6698 & 0.6605 & 2.0093 & 0.3302 \\ 0.3302 & 1.3395 & 0.9907 & 0.6698 \end{bmatrix}.$$

Finally apply the mixing matrix $W^O = \begin{bmatrix}1&0&1&0\\0&1&0&0\\0&0&1&0\\1&0&0&1\end{bmatrix}$:

$$\text{output} = \operatorname{Concat}(\operatorname{head}_1, \operatorname{head}_2)\, W^O \approx \begin{bmatrix} 1.0000 & 0.6605 & 2.6790 & 0.3302 \\ 1.0000 & 1.3395 & 1.3210 & 0.6698 \end{bmatrix}.$$

Column 1 mixes head 1's first feature with head 2's second feature ($0.6698 + 0.3302 = 1.0000$), showing how $W^O$ lets heads combine what they found. Notice the output shape $(2 \times 4)$ matches the input $X$ $(2 \times 4)$, so layers can stack cleanly.

:::check A Transformer has $d_{\text{model}} = 512$ and $h = 8$ heads, processing $T = 20$ tokens. Give the shapes of $W_1^Q$, $\operatorname{head}_1$, the concatenated matrix, and $W^O$.
$d_k = d_v = 512 / 8 = 64$.
$W_1^Q$ is $512 \times 64$. $\operatorname{head}_1$ is $20 \times 64$. Concatenating all 8 heads gives $20 \times 512$. $W^O$ is $512 \times 512$, returning $20 \times 512$.
:::

## Masking, training, and parallel computation

**The problem.** In an encoder, every token may read every other token, left and right, because the whole input sentence or audio clip is already available. In a decoder predicting the next word, that freedom is cheating: during training you feed the whole target sentence at once for speed, so position 1 would peek straight at the true word at position 2 and learn to copy it instead of predicting it.

**The idea.** Place a blindfold over future columns inside the decoder's self-attention. That blindfold is a **causal mask**: position $i$ can attend only to positions $j \le i$ (itself and earlier tokens). Everything to the right ($j > i$) gets erased before softmax.

**The mechanism.** Add a mask matrix $M$ to the scaled score matrix right *before* softmax:

$$\operatorname{MaskedAttention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V,$$

where $M_{ij} = 0$ if $j \le i$, and $M_{ij} = -\infty$ if $j > i$. Because $e^{-\infty} = 0$, future positions receive exact weight $0$, and softmax automatically redistributes the full $1.0$ across the allowed past positions. (Do not multiply the final weights by $0$ after softmax, because then rows would no longer sum to $1$.)

**Worked example.** Suppose a 3-token decoder produces the score matrix below (after dividing by $\sqrt{d_k}$):

$$S = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 1 & 4 \\ 0 & 1 & 2 \end{bmatrix}, \qquad M = \begin{bmatrix} 0 & -\infty & -\infty \\ 0 & 0 & -\infty \\ 0 & 0 & 0 \end{bmatrix}.$$

Adding gives:

$$S + M = \begin{bmatrix} 1 & -\infty & -\infty \\ 2 & 1 & -\infty \\ 0 & 1 & 2 \end{bmatrix}.$$

Now apply softmax row by row:
- **Row 1:** only column 1 survives, so weight is $[1.0000,\; 0,\; 0]$.
- **Row 2:** $e^2 \approx 7.3891$, $e^1 \approx 2.7183$, sum $\approx 10.1073$. Dividing gives $[0.7311,\; 0.2689,\; 0]$.
- **Row 3:** $e^0 = 1$, $e^1 \approx 2.7183$, $e^2 \approx 7.3891$, sum $\approx 11.1073$. Dividing gives $[0.0900,\; 0.2447,\; 0.6652]$.

Every row sums to $1$, and no token ever sees a future column.

Now separate **training** from **generation** for parallelism:
- **Encoder (training and inference):** no causal mask and no recurrence. Given $X \in \mathbb{R}^{T \times d_{\text{model}}}$, all $T$ positions are computed simultaneously in one parallel pass.
- **Decoder layer during training (teacher forcing):** the entire target sequence (shifted right by one token, starting with a start symbol) is already known. The causal mask prevents future leakage inside one matrix multiplication, so a single decoder layer computes all $T$ hidden representations simultaneously.
- **Decoder loop during generation (inference):** you do not yet know token $y_t$ until step $t - 1$ finishes. Therefore generation runs sequentially, one new token at a time, feeding each predicted token back into the decoder.

:::trap Decoder layer in training vs autoregressive generation
When a true/false question asks whether a Transformer *decoder* layer computes all time steps simultaneously, state your reasoning clearly. In **training** (with teacher forcing and a causal mask), one decoder layer computes all positions in parallel (True). During **generation** (inference), producing new tokens one by one is sequential because each step needs the previous output token (False). For the **encoder**, there is no ambiguity: it is fully parallel (True).
:::

:::check Why must a causal mask add $-\infty$ before softmax instead of setting future attention weights to $0$ after softmax?
Adding $-\infty$ before softmax makes $e^{-\infty} = 0$, so softmax divides only by the sum of allowed exponentials and every row still sums to $1$. Zeroing weights after softmax throws away probability mass (for row 1, weight $[0.09, 0.24, 0.67]$ would turn into $[0.09, 0, 0]$), shrinking the blended value vector toward zero and breaking the weighted average.
:::

{{pyq:S22_6}}

## Cross-attention: linking source and target

**The problem.** Inside an encoder, self-attention lets audio frames compare with audio frames. Inside a decoder, masked self-attention lets past words compare with past words. Neither step lets the decoder listen to the audio.

**The idea.** Use the same scaled dot-product formula, but let the two sides play different roles. In **cross-attention** (also called **encoder-decoder attention**), the decoder asks the questions ($Q$) and the encoder holds the notes to search ($K$ and $V$).

**The mechanism.** Let $H_{\text{enc}} \in \mathbb{R}^{S \times d_{\text{model}}}$ be the final output of the encoder (for $S$ source tokens or speech frames), and let $H_{\text{dec}} \in \mathbb{R}^{T \times d_{\text{model}}}$ be the output of the decoder's masked self-attention sublayer (for $T$ target tokens). Cross-attention projects:

$$Q = H_{\text{dec}} W^Q \quad (T \times d_k), \qquad K = H_{\text{enc}} W^K \quad (S \times d_k), \qquad V = H_{\text{enc}} W^V \quad (S \times d_v).$$

Compute $\operatorname{softmax}(Q K^\top / \sqrt{d_k}) V$. The weight matrix has shape $(T \times S)$: one row per target word, one column per source frame. No causal mask is needed here because the entire source utterance is already finished in the encoder. Notice the output has shape $(T \times d_v)$: one source-informed vector for every target step, even when $S$ is 400 audio frames and $T$ is 12 words.

**Worked example.** Suppose the decoder has $T = 2$ target steps querying $S = 3$ encoded audio frames, with $d_k = d_v = 2$:

$$Q = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix}, \quad K = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 0 & 1 \end{bmatrix}, \quad V = \begin{bmatrix} 1 & 0 \\ 0.5 & 0.5 \\ 0 & 1 \end{bmatrix}.$$

Multiply $Q K^\top$ (shape $2 \times 3$):

$$Q K^\top = \begin{bmatrix} 2 & 2 & 0 \\ 0 & 2 & 2 \end{bmatrix}, \qquad \frac{Q K^\top}{\sqrt{2}} \approx \begin{bmatrix} 1.4142 & 1.4142 & 0 \\ 0 & 1.4142 & 1.4142 \end{bmatrix}.$$

Since $e^{1.4142} \approx 4.1133$ and $e^0 = 1$, each row sums to $4.1133 + 4.1133 + 1 = 9.2265$. Softmax gives:

$$W = \begin{bmatrix} 0.4458 & 0.4458 & 0.1084 \\ 0.1084 & 0.4458 & 0.4458 \end{bmatrix}.$$

Target step 1 pulls mostly from frames 1 and 2; target step 2 pulls mostly from frames 2 and 3. Multiplying $W V$ (shape $2 \times 2$):

$$\text{output} = \begin{bmatrix} 0.6687 & 0.3313 \\ 0.3313 & 0.6687 \end{bmatrix}.$$

Check row 1: $0.4458(1) + 0.4458(0.5) + 0.1084(0) = 0.6687$.

Because exams also ask you to compare Transformer attention with the LSTM encoder-decoder attention you saw in [RNNs, LSTMs and attention](learn-rnn.html), keep this side-by-side table in mind:

| Feature | LSTM + attention (Bahdanau) | Transformer attention |
| :--- | :--- | :--- |
| Recurrence | Reads one token at a time | No recurrence; attention only |
| Training speed | Sequential across time steps | Parallel across all positions |
| Where attention sits | Usually cross-attention only | Self-attn (enc), masked self-attn (dec), cross-attn |
| Typical score function | Additive $v^\top \tanh(W_s s_{t-1} + W_h h_i)$ | Scaled dot product $Q K^\top / \sqrt{d_k}$ |
| Number of heads | Usually 1 alignment map per step | $h$ parallel heads in different subspaces |
| Token order source | Built into hidden state updates | Explicit positional encoding added to input |
| Path length between tokens | $O(T)$ sequential steps | $O(1)$ direct connection |

:::check In speech recognition with an encoder-decoder Transformer, the encoder outputs 300 audio frames and the decoder is predicting 10 words. Which matrix holds the 300 frames, which holds the 10 words, and what is the shape of the cross-attention weight matrix?
The encoder supplies $K$ and $V$ (300 rows each). The decoder supplies $Q$ (10 rows). The score matrix $Q K^\top$ and resulting attention weights have shape $10 \times 300$: one probability distribution over the 300 audio frames for each of the 10 target words.
:::

{{pyq:M25_6}}

{{pyq:D23A_10}}

## Positional encoding: giving attention a sense of order

**The problem.** Take our 3-token self-attention example from the first section and swap the rows of $X$ into a new order, say `[token 3, token 1, token 2]`. Because every token uses the same $W^Q, W^K, W^V$ and dot products compare all pairs simultaneously, the layer computes the *exact same* output vectors, just shuffled into the same new order. That property is **permutation equivariance**. To pure self-attention, "dog bit man" and "man bit dog" look identical as a bag of tokens.

We ran this in Python: permuting the input rows `[0, 1, 2]` to `[2, 0, 1]` and recomputing self-attention matched the permuted original output to machine precision ($4.44 \times 10^{-16}$ difference).

An **RNN** avoids this problem through its update equation:

$$h_t = f(W_h h_{t-1} + W_x x_t + b).$$

Step 2 takes $h_1$ as input, step 3 takes $h_2$, and so on. Sequence order is baked straight into the wiring. Swapping $x_1$ and $x_2$ immediately changes $h_1$ and $h_2$. (Vanishing gradients can still make an RNN forget very distant clues, so order is structurally present even when long-range memory is weak.)

**The idea.** Since a Transformer treats its inputs symmetrically, stamp a unique position vector onto every token embedding before the first layer. **Positional encoding** uses sine and cosine waves of different speeds, like the hands of a clock: the fast hand changes every step and distinguishes neighbours, while the slow hand barely moves and distinguishes early positions from late ones.

**The mechanism.** Add a vector $\text{PE}_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$ directly to the embedding at integer position $\text{pos} = 0, 1, 2, \dots$. In the original Transformer, even coordinates use sine and odd coordinates use cosine:

$$\text{PE}_{(\text{pos},\; 2i)} = \sin\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right), \qquad \text{PE}_{(\text{pos},\; 2i+1)} = \cos\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right),$$

where $i = 0, 1, \dots, d_{\text{model}}/2 - 1$ indexes the frequency pair. Three reasons designers picked sinusoids:
1. Every value stays bounded between $-1$ and $+1$, so adding it will not swamp the learned embedding.
2. There are no extra position parameters to limit sequence length; the formula works for any integer $\text{pos}$.
3. For any fixed offset $\Delta$, $\text{PE}_{\text{pos} + \Delta}$ is a fixed rotation (linear function) of $\text{PE}_{\text{pos}}$ by the angle-addition rules for $\sin$ and $\cos$. That makes it easy for attention to learn relative offsets such as "two frames earlier".

(Modern Transformers also use learned positional embeddings or relative position schemes such as RoPE, which apply rotation inside $Q$ and $K$.)

<figure><svg viewBox="0 0 700 252" role="img" aria-label="Fast and slow sinusoidal waves giving each token position a unique pair of coordinates">
<rect x="20" y="20" width="446" height="172" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<line x1="48" y1="110" x2="452" y2="110" stroke="#9691a5" stroke-width="1.5" stroke-dasharray="4 4"/>
<line x1="48" y1="40" x2="48" y2="180" stroke="#9691a5" stroke-width="1.5"/>
<text x="41" y="50" text-anchor="end" fill="#bebaca" font-family="inherit" font-size="15">+1</text>
<text x="41" y="115" text-anchor="end" fill="#bebaca" font-family="inherit" font-size="15">0</text>
<text x="41" y="178" text-anchor="end" fill="#bebaca" font-family="inherit" font-size="15">-1</text>
<text x="48" y="218" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">0</text>
<text x="149" y="218" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">3</text>
<text x="250" y="218" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">6</text>
<text x="351" y="218" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">9</text>
<text x="452" y="218" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">12</text>
<text x="250" y="242" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Token position (pos)</text>
<path fill="none" stroke="#c4b2ff" stroke-width="2.5" d="M48.0 110.0 L54.7 98.1 L61.5 86.6 L68.2 76.1 L74.9 67.0 L81.7 59.5 L88.4 54.1 L95.1 50.9 L101.9 50.0 L108.6 51.6 L115.3 55.4 L122.1 61.5 L128.8 69.5 L135.5 79.1 L142.3 89.9 L149.0 101.5 L155.7 113.5 L162.5 125.3 L169.2 136.6 L175.9 146.7 L182.7 155.4 L189.4 162.3 L196.1 167.1 L202.9 169.6 L209.6 169.8 L216.4 167.5 L223.1 163.0 L229.8 156.4 L236.6 147.9 L243.3 137.9 L250.0 126.8 L256.8 115.0 L263.5 103.0 L270.2 91.3 L277.0 80.4 L283.7 70.6 L290.4 62.4 L297.2 56.1 L303.9 51.9 L310.6 50.1 L317.4 50.6 L324.1 53.6 L330.8 58.7 L337.6 65.9 L344.3 74.9 L351.0 85.3 L357.8 96.6 L364.5 108.5 L371.2 120.5 L378.0 132.0 L384.7 142.6 L391.4 152.0 L398.2 159.7 L404.9 165.4 L411.6 168.9 L418.4 170.0 L425.1 168.8 L431.8 165.2 L438.6 159.4 L445.3 151.6 L452.0 142.2"/>
<path fill="none" stroke="#7fd6e0" stroke-width="2.5" d="M48.0 110.0 L54.7 107.0 L61.5 104.0 L68.2 101.0 L74.9 98.1 L81.7 95.2 L88.4 92.3 L95.1 89.4 L101.9 86.6 L108.6 83.9 L115.3 81.2 L122.1 78.6 L128.8 76.1 L135.5 73.7 L142.3 71.3 L149.0 69.1 L155.7 67.0 L162.5 64.9 L169.2 63.0 L175.9 61.2 L182.7 59.5 L189.4 58.0 L196.1 56.5 L202.9 55.2 L209.6 54.1 L216.4 53.1 L223.1 52.2 L229.8 51.5 L236.6 50.9 L243.3 50.4 L250.0 50.2 L256.8 50.0 L263.5 50.0 L270.2 50.2 L277.0 50.5 L283.7 51.0 L290.4 51.6 L297.2 52.3 L303.9 53.2 L310.6 54.3 L317.4 55.4 L324.1 56.8 L330.8 58.2 L337.6 59.8 L344.3 61.5 L351.0 63.3 L357.8 65.3 L364.5 67.3 L371.2 69.5 L378.0 71.7 L384.7 74.1 L391.4 76.5 L398.2 79.1 L404.9 81.7 L411.6 84.4 L418.4 87.1 L425.1 89.9 L431.8 92.8 L438.6 95.6 L445.3 98.6 L452.0 101.5"/>
<circle cx="48.0" cy="110.0" r="4.5" fill="#c4b2ff"/>
<circle cx="48.0" cy="110.0" r="4.5" fill="#7fd6e0"/>
<circle cx="149.0" cy="101.5" r="4.5" fill="#c4b2ff"/>
<circle cx="149.0" cy="69.1" r="4.5" fill="#7fd6e0"/>
<circle cx="250.0" cy="126.8" r="4.5" fill="#c4b2ff"/>
<circle cx="250.0" cy="50.2" r="4.5" fill="#7fd6e0"/>
<circle cx="351.0" cy="85.3" r="4.5" fill="#c4b2ff"/>
<circle cx="351.0" cy="63.3" r="4.5" fill="#7fd6e0"/>
<circle cx="452.0" cy="142.2" r="4.5" fill="#c4b2ff"/>
<circle cx="452.0" cy="101.5" r="4.5" fill="#7fd6e0"/>
<rect x="480" y="20" width="206" height="172" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<line x1="496" y1="52" x2="524" y2="52" stroke="#c4b2ff" stroke-width="3"/>
<text x="532" y="57" fill="#eeedf3" font-family="inherit" font-size="15">fast wave (low i)</text>
<line x1="496" y1="84" x2="524" y2="84" stroke="#7fd6e0" stroke-width="3"/>
<text x="532" y="89" fill="#eeedf3" font-family="inherit" font-size="15">slow wave (high i)</text>
<text x="496" y="122" fill="#bebaca" font-family="inherit" font-size="15">Like clock hands:</text>
<text x="496" y="145" fill="#bebaca" font-family="inherit" font-size="15">fast repeats often,</text>
<text x="496" y="168" fill="#bebaca" font-family="inherit" font-size="15">slow breaks ties.</text>
<text x="583" y="218" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Illustrative frequencies</text>
</svg><figcaption>Different sine dimensions oscillate at different speeds, so every token position receives its own vector signature.</figcaption></figure>

**Worked example.** Set $d_{\text{model}} = 4$, so $i = 0$ and $i = 1$. The denominators are:
- $i = 0$: $10000^{0/4} = 1$, angle rate $\omega_0 = 1$ rad per step (fast).
- $i = 1$: $10000^{2/4} = 100$, angle rate $\omega_1 = 0.01$ rad per step (slow).

Plug in $\text{pos} = 0, 1, 2$ (angles in radians):

| $\text{pos}$ | $\sin(\text{pos})$ | $\cos(\text{pos})$ | $\sin(0.01\,\text{pos})$ | $\cos(0.01\,\text{pos})$ |
| :---: | :---: | :---: | :---: | :---: |
| $0$ | $0.0000$ | $1.0000$ | $0.0000$ | $1.0000$ |
| $1$ | $0.8415$ | $0.5403$ | $0.0100$ | $1.0000$ |
| $2$ | $0.9093$ | $-0.4161$ | $0.0200$ | $0.9998$ |

Check the linear shift rule with $\Delta = 1$ on the first pair: $\sin(2) = \sin(1)\cos(1) + \cos(1)\sin(1) = 2(0.8415)(0.5403) \approx 0.9093$, and $\cos(2) = \cos(1)\cos(1) - \sin(1)\sin(1) \approx -0.4161$. The exact same $2 \times 2$ rotation matrix turns $\text{PE}_{\text{pos}}$ into $\text{PE}_{\text{pos}+1}$ at every position.

:::check Suppose you feed the exact same word vector twice at positions $0$ and $2$ without positional encoding, and then with sinusoidal positional encoding. What happens to their inputs into layer 1?
Without positional encoding, both rows are identical, so self-attention cannot tell which occurrence came first. With positional encoding, position $0$ adds $[0, 1, 0, 1]$ while position $2$ adds $[0.9093, -0.4161, 0.0200, 0.9998]$, giving two distinct vectors before the first projection.
:::

{{pyq:D23A_6}}

## Inside a block: residuals, layer norm, and feed-forward

**The problem.** Attention alone is only a weighted average of value vectors. If you stack six attention layers back to back without anything else, there is no per-token nonlinear transformation to build richer features, and gradients weaken or explode as depth grows.

**The idea.** Wrap every attention and feed-forward step in two safety tools (**Add & Norm**), and follow attention with a small private neural network (**FFN**) applied identically to each token. The **residual skip** creates a direct highway for gradients from the top of the network straight back to the bottom. **Layer normalisation** keeps each token's numbers centred with predictable spread.

**The mechanism.** Every sublayer inside an encoder or decoder block uses:

$$y = \operatorname{LayerNorm}\bigl(x + \operatorname{Sublayer}(x)\bigr).$$

Here:
1. **Residual connection ($x + \operatorname{Sublayer}(x)$):** adds the sublayer's input straight to its output, so the sublayer only has to learn the *change* (residual) instead of re-learning the entire vector. Both vectors must share the same dimension $d_{\text{model}}$.
2. **Layer normalisation:** for *one* token vector $z = (z_1, \dots, z_d)$, compute its mean $\mu = \frac{1}{d}\sum_j z_j$ and variance $\sigma^2 = \frac{1}{d}\sum_j (z_j - \mu)^2$ across the feature dimension (not across the batch, which is why it works cleanly for variable-length sequences). Normalise and apply learned scale $\gamma$ and shift $\beta$:
$$\operatorname{LayerNorm}(z) = \gamma \odot \frac{z - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta.$$

(Many newer Transformers place LayerNorm *before* each sublayer, called Pre-LN, for smoother training. The original 2017 diagram places it *after* the add, called Post-LN.)
3. **Position-wise feed-forward network (FFN):** runs the same two-layer MLP independently on every token position (no mixing across time):
$$\operatorname{FFN}(x) = \max(0,\, x W_1 + b_1)\, W_2 + b_2.$$

In the base Transformer, $W_1$ expands $d_{\text{model}} = 512$ up to $d_{\text{ff}} = 2048$ (four times wider), ReLU zeros out negatives, and $W_2$ projects back down to $512$. That one FFN holds $2 \times 512 \times 2048 + 2048 + 512 = 2{,}099{,}712$ weights, about twice as many as the multi-head attention layer next to it.

**Worked example.** Trace one 4-number token vector $x = [3, 2, 1, 0]$ when an attention sublayer outputs $\operatorname{Sublayer}(x) = [1, 2, -1, 0]$ (set $\gamma = 1$, $\beta = 0$, $\epsilon = 10^{-5}$):

1. **Residual add:** $z = x + \operatorname{Sublayer}(x) = [4, 4, 0, 0]$.
2. **LayerNorm:**
   - Mean: $\mu = (4 + 4 + 0 + 0) / 4 = 2$.
   - Variance: $\sigma^2 = \bigl((4-2)^2 + (4-2)^2 + (0-2)^2 + (0-2)^2\bigr) / 4 = 16 / 4 = 4$, so $\sigma \approx 2$.
   - Normalised vector: $\hat{z} = \frac{[4,4,0,0] - 2}{2} = [1, 1, -1, -1]$. Mean is $0$ and variance is $1$.
3. **Tiny FFN ($d_{\text{model}} = 4 \to d_{\text{ff}} = 2 \to 4$):** use $W_1 = \begin{bmatrix}1&-1\\0&1\\1&0\\0&-1\end{bmatrix}$, $b_1 = [0, 0]$, $W_2 = \begin{bmatrix}1&0&-1&0\\0&1&0&1\end{bmatrix}$, $b_2 = [0.5, 0, 0, -0.5]$.
   - First linear: $\hat{z} W_1 + b_1 = [1+0-1+0,\; -1+1+0+1] = [0, 1]$.
   - ReLU: $\max(0, [0, 1]) = [0, 1]$.
   - Second linear: $[0, 1] W_2 + b_2 = [0, 1, 0, 1] + [0.5, 0, 0, -0.5] = [0.5, 1.0, 0.0, 0.5]$.

The output is still length $4$, ready for the next Add & Norm.

:::check Does LayerNorm average across different tokens in a batch, or across the feature numbers inside one token? Why does that matter for speech?
Across the feature numbers inside one single token vector. Speech utterances vary wildly in length and get padded to fit a batch; because LayerNorm looks only within one frame's vector, padding frames and batch size never corrupt a token's mean or variance.
:::

## The full Transformer block diagram

Now every piece sits in one picture. On a pen-and-paper exam, draw the diagram from the bottom up in five quick passes:
1. Draw the left column (**Encoder**) frame marked $N\times$: two sublayers inside (**Multi-Head Self-Attention** then **FFN**), each followed by **Add & Norm** with a residual arrow curving around the left side.
2. Below the encoder, draw **Source tokens**, **Input Embedding**, and a $+$ circle taking **Pos. Enc.** from the side.
3. Draw the right column (**Decoder**) frame marked $N\times$: three sublayers inside (**Masked Multi-Head Self-Attention**, **Cross-Attention**, and **FFN**), each followed by **Add & Norm** with a residual arrow curving around the right side.
4. Below the decoder, draw **Target tokens (shifted right)**, **Output Embedding**, and a $+$ circle taking **Pos. Enc.**. Above the decoder, add **Linear** and **Softmax** to produce next-token probabilities.
5. Draw the bridge arrow **last** so it stays neat: exit the top of the encoder, label it **`K, V (source)`**, and feed it into the side of decoder **Cross-Attention**. Label the arrow coming up from the decoder's masked self-attention Add & Norm as **`Q`**.

<figure><svg viewBox="0 0 700 660" role="img" aria-label="Full encoder-decoder Transformer block diagram with embeddings, positional encoding, N encoder layers, N decoder layers, cross-attention arrows, Add and Norm, feed-forward networks, linear layer, and softmax">
<defs>
<marker id="tr-b-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#9691a5"/></marker>
<marker id="tr-b-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#c4b2ff"/></marker>
<marker id="tr-b-sec" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#7fd6e0"/></marker>
</defs>
<rect x="46" y="242" width="234" height="240" rx="12" fill="none" stroke="#4b475c" stroke-width="2" stroke-dasharray="6 4"/>
<text x="23" y="366" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="16" font-weight="600">N&#215;</text>
<text x="48" y="232" text-anchor="start" fill="#7fd6e0" font-family="inherit" font-size="16" font-weight="600">Encoder</text>
<rect x="366" y="138" width="250" height="344" rx="12" fill="none" stroke="#4b475c" stroke-width="2" stroke-dasharray="6 4"/>
<text x="642" y="314" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="16" font-weight="600">N&#215;</text>
<text x="368" y="128" text-anchor="start" fill="#c4b2ff" font-family="inherit" font-size="16" font-weight="600">Decoder</text>
<text x="170" y="642" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Source tokens (inputs)</text>
<path d="M 170 622 L 170 602" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="84" y="560" width="172" height="38" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="170" y="584" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Input Embedding</text>
<path d="M 170 560 L 170 536" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<circle cx="170" cy="520" r="14" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
<text x="170" y="526" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="18" font-weight="600">+</text>
<text x="86" y="525" text-anchor="end" fill="#bebaca" font-family="inherit" font-size="15">Pos. Enc.</text>
<path d="M 94 520 L 152 520" fill="none" stroke="#7fd6e0" stroke-width="2" marker-end="url(#tr-b-sec)"/>
<path d="M 170 506 L 170 468" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="84" y="420" width="172" height="44" rx="7" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
<text x="170" y="447" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Multi-Head Self-Attn</text>
<path d="M 170 420 L 170 400" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="84" y="366" width="172" height="30" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="170" y="386" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Add &amp; Norm</text>
<path d="M 170 475 L 62 475 L 62 381 L 80 381" fill="none" stroke="#9691a5" stroke-width="1.8" marker-end="url(#tr-b-arr)"/>
<path d="M 170 366 L 170 340" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="84" y="302" width="172" height="34" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="170" y="324" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Feed-Forward (FFN)</text>
<path d="M 170 302 L 170 284" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="84" y="250" width="172" height="30" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="170" y="270" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Add &amp; Norm</text>
<path d="M 170 352 L 62 352 L 62 265 L 80 265" fill="none" stroke="#9691a5" stroke-width="1.8" marker-end="url(#tr-b-arr)"/>
<path d="M 170 250 L 170 202 L 324 202 L 324 318 L 386 318" fill="none" stroke="#7fd6e0" stroke-width="2.5" marker-end="url(#tr-b-sec)"/>
<text x="247" y="192" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15" font-weight="600">K, V (source)</text>
<text x="484" y="642" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Target tokens (shifted right)</text>
<path d="M 484 622 L 484 602" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="390" y="560" width="188" height="38" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="484" y="584" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Output Embedding</text>
<path d="M 484 560 L 484 536" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<circle cx="484" cy="520" r="14" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
<text x="484" y="526" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="18" font-weight="600">+</text>
<text x="572" y="525" text-anchor="start" fill="#bebaca" font-family="inherit" font-size="15">Pos. Enc.</text>
<path d="M 564 520 L 502 520" fill="none" stroke="#c4b2ff" stroke-width="2" marker-end="url(#tr-b-acc)"/>
<path d="M 484 506 L 484 468" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="390" y="420" width="188" height="44" rx="7" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
<text x="484" y="439" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Masked Multi-Head</text>
<text x="484" y="456" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">Self-Attention</text>
<path d="M 484 420 L 484 402" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="390" y="368" width="188" height="30" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="484" y="388" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Add &amp; Norm</text>
<path d="M 484 475 L 600 475 L 600 383 L 582 383" fill="none" stroke="#9691a5" stroke-width="1.8" marker-end="url(#tr-b-arr)"/>
<path d="M 484 368 L 484 344" fill="none" stroke="#c4b2ff" stroke-width="2.5" marker-end="url(#tr-b-acc)"/>
<text x="470" y="359" text-anchor="end" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600">Q</text>
<rect x="390" y="296" width="188" height="44" rx="7" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
<text x="484" y="315" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Cross-Attention</text>
<text x="484" y="332" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">(Enc&#8211;Dec Attn)</text>
<path d="M 484 296 L 484 278" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="390" y="244" width="188" height="30" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="484" y="264" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Add &amp; Norm</text>
<path d="M 484 358 L 600 358 L 600 259 L 582 259" fill="none" stroke="#9691a5" stroke-width="1.8" marker-end="url(#tr-b-arr)"/>
<path d="M 484 244 L 484 222" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="390" y="186" width="188" height="32" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="484" y="207" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Feed-Forward (FFN)</text>
<path d="M 484 186 L 484 174" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="390" y="146" width="188" height="24" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="484" y="163" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Add &amp; Norm</text>
<path d="M 484 232 L 600 232 L 600 158 L 582 158" fill="none" stroke="#9691a5" stroke-width="1.8" marker-end="url(#tr-b-arr)"/>
<path d="M 484 146 L 484 118" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="412" y="82" width="144" height="32" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="484" y="103" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Linear</text>
<path d="M 484 82 L 484 64" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#tr-b-arr)"/>
<rect x="412" y="28" width="144" height="32" rx="7" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
<text x="484" y="49" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600">Softmax</text>
<text x="484" y="17" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Next-token probabilities</text>
</svg><figcaption>Complete Transformer encoder-decoder architecture. The decoder receives $K$ and $V$ from the final encoder layer and creates $Q$ from its own previous sublayer.</figcaption></figure>

Original **base Transformer** sizes (Vaswani et al., 2017):

| Hyperparameter | Base value | Meaning |
| :--- | :---: | :--- |
| Stacked layers $N$ | $6$ | $6$ encoder blocks and $6$ decoder blocks |
| Model width $d_{\text{model}}$ | $512$ | Embedding and residual stream size |
| Attention heads $h$ | $8$ | Parallel heads per attention sublayer |
| Per-head width $d_k = d_v$ | $64$ | $d_{\text{model}} / h = 512 / 8$ |
| FFN inner width $d_{\text{ff}}$ | $2048$ | $4 \times d_{\text{model}}$ hidden dimension |

Remember why the target input says **shifted right**. To predict `"the cat sat"`, the decoder receives `"<s> the cat"` so position 1 predicts `"the"`, position 2 predicts `"cat"`, and position 3 predicts `"sat"`.

:::check Name the three sublayers inside one Transformer decoder block from bottom to top, and state what enters $Q, K, V$ in each.
1. **Masked multi-head self-attention:** $Q, K, V$ all come from the decoder's input (causal mask blocks future tokens).
2. **Multi-head cross-attention:** $Q$ comes from the decoder's previous Add & Norm; $K$ and $V$ come from the final encoder output.
3. **Position-wise feed-forward network (FFN):** no $Q, K, V$; runs identically on each token vector. Each sublayer ends with Add & Norm.
:::

{{pyq:S22_15}}

## Adapting Transformers for speech

**The problem.** Text is short: a 3-second spoken sentence is about 10 words, which makes a tiny $10 \times 10$ attention table. Audio is much longer: at 16 kHz, 1 second is $16{,}000$ samples, and even 10 ms acoustic frames run at $100$ frames per second. For a 10-second clip, $T = 1{,}000$ frames, so a single self-attention head must compute $T^2 = 1{,}000{,}000$ attention scores. Worse, raw self-attention ignores the strong local smoothness of speech, where neighbouring frames describe the same vowel or consonant transition.

:::extra Speech-specific additions (not directly asked in these exam papers)
Two ideas bridge standard Transformers to modern speech encoders, which return in [End-to-end recognition: CTC and RNN-T](learn-e2e.html) and [Learning from unlabelled audio](learn-ssl.html):

- **Convolutional subsampling:** instead of feeding 100 fps frames straight into attention, a small stack of strided convolutions (from [CNNs for speech](learn-cnn.html)) shrinks the time axis by $2\times$ or $4\times$ right at the front end. Look at the attention-table arithmetic for a 10-second clip:
  - At $100$ fps: $T = 1{,}000$, so $T^2 = 1{,}000{,}000$ scores per head.
  - At $50$ fps: $T = 500$, so $T^2 = 250{,}000$ scores ($4\times$ smaller).
  - At $25$ fps: $T = 250$, so $T^2 = 62{,}500$ scores ($16\times$ smaller).
- **Conformer block:** replaces the plain Transformer encoder block in many ASR systems by sandwiching a local **convolution module** between multi-head self-attention and two half-step feed-forward layers (half FFN $\to$ MHSA $\to$ depthwise Convolution module $\to$ half FFN $\to$ LayerNorm). Self-attention captures long-range global context across the whole sentence, while the convolution module captures crisp local patterns like formant transitions and stop bursts.
:::

:::check A 12-second utterance starts as 100 frames per second. You add a 2-layer convolutional front end, each with stride 2. How many frames enter the Transformer, and by what factor does $T^2$ shrink?
Input frames: $12 \times 100 = 1{,}200$. Each stride-2 layer halves the rate, so total stride is $4$: $1{,}200 / 4 = 300$ frames enter the Transformer. The attention matrix shrinks from $1{,}200^2 = 1{,}440{,}000$ to $300^2 = 90{,}000$, a factor of $16$ smaller.
:::

## What gets asked

This table covers six end terms and seven quizzes. Across that set, Transformers carried $7$ of $50$ marks in the two recent end terms (May 2025 and January 2026), $21$ of $160$ marks in the four older end terms (2022 and 2023), and $0$ marks in the seven quizzes. That is a small sample, so treat the counts carefully rather than as a strict ranking.

| What the question asks | Where it appeared | Marks |
| :--- | :--- | :---: |
| Multi-head self-attention and comparison with LSTM attention | September 2023 end term (afternoon) | 10 |
| Self-attention roles and numerical calculation by hand | May 2025 end term | 5 |
| Drawing and explaining the full Transformer block diagram | September 2022 end term | 5 |
| Parallel computation in an encoder or decoder layer (true/false) | September 2023 (morning), January 2023 (afternoon), September 2022 end terms | 2, 1, 1 |
| Why RNNs do not need positional encoding | September 2023 end term (afternoon) | 2 |
| Which quantities are shared across token positions | May 2025 end term | 1 |
| Which mechanism transfers source information to the target | May 2025 end term | 1 |

## How to write the answer

**For a 10-mark comparison with LSTM attention plus multi-head self-attention:**
1. Contrast LSTM encoder-decoder attention with Transformer attention in five crisp points: recurrence vs parallel processing, cross-attention only vs self-attention + masked self-attention + cross-attention, additive score vs scaled dot-product, implicit order vs positional encoding, and one alignment head vs multiple heads with $O(1)$ path length.
2. Define input projections $Q_i = X W_i^Q$, $K_i = X W_i^K$, $V_i = X W_i^V$ and state the shapes with $d_k = d_v = d_{\text{model}} / h$.
3. Write the scaled dot-product formula per head and explain *why* we divide by $\sqrt{d_k}$ (keeps dot-product variance near $1$ so softmax does not saturate).
4. Write the concatenation and output projection: $\operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h) W^O$, giving the shape of $W^O$.
5. Explain why multiple heads help: different subspaces track different clues simultaneously at roughly the same cost as one full-dimension head.

**For a 5-mark block diagram and explanation:**
1. Draw the complete encoder-decoder diagram: embeddings + positional encoding at both bottoms, $N\times$ encoder (self-attn, Add & Norm, FFN, Add & Norm), $N\times$ decoder (masked self-attn, Add & Norm, cross-attn, Add & Norm, FFN, Add & Norm), and Linear + Softmax at the top.
2. Label target inputs as **shifted right** and draw the bridge arrow from encoder top into decoder cross-attention labelled `K, V`, with decoder's own input labelled `Q`.
3. Add one short numbered line explaining each of the eight components: input/output embeddings, positional encoding (with the sine/cosine formula), multi-head self-attention, masked self-attention (causal $-\infty$ mask), cross-attention, Add & Norm (residual + LayerNorm), position-wise FFN (with ReLU formula), and Linear + Softmax.

## Do not lose marks here

- **Wrong:** "Queries, keys, and values are shared across positions." **Right:** the learned weight matrices $W^Q, W^K, W^V$ are shared across positions; each token gets its own distinct $q_i, k_i, v_i$ vectors.
- **Wrong:** "In cross-attention, $Q$ comes from the encoder and $K, V$ come from the decoder." **Right:** the decoder asks the question ($Q$), and the encoder supplies the memory ($K, V$).
- **Wrong:** forgetting $\sqrt{d_k}$ when writing the standard formula, or forgetting to check if the prompt skips it. **Right:** always write $1/\sqrt{d_k}$ in theory answers, and follow the prompt exactly in numeric questions (adding a one-line note if it omits the scale).
- **Wrong:** ending multi-head attention at $\operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h)$. **Right:** multiply by the learned output projection $W^O$ to mix heads back into $d_{\text{model}}$.
- **Wrong:** saying a causal mask zeros out future weights *after* softmax. **Right:** it adds $-\infty$ to future scores *before* softmax so $e^{-\infty} = 0$ and allowed rows still sum to $1$.
- **Wrong:** claiming a Transformer decoder is always sequential, or always parallel. **Right:** training with teacher forcing and a mask is parallel across time; autoregressive generation at test time is sequential one token at a time.
- **Wrong:** claiming "RNNs remember exact positions forever." **Right:** RNNs encode order structurally through $h_{t-1}$ without positional encoding, even though vanishing gradients weaken memory over very long gaps.
- **Wrong:** omitting residual skip connections, Add & Norm, or "shifted right" target inputs from the block diagram. **Right:** label every sublayer's Add & Norm wrapper, the $N\times$ stack markers, and the shifted target input.

## Quick recap

- Self-attention turns each token into a query, key, and value using shared weight matrices $W^Q, W^K, W^V$, then computes $\operatorname{softmax}(QK^\top / \sqrt{d_k}) V$.
- Dividing by $\sqrt{d_k}$ keeps dot-product variance near $1$, preventing large logits from saturating softmax and killing gradients.
- Multi-head attention splits $d_{\text{model}}$ into $h$ subspaces of width $d_k = d_v = d_{\text{model}}/h$, runs attention in parallel, concatenates, and projects through $W^O$.
- Across positions inside a head, $W^Q, W^K, W^V$ are shared; across different heads and layers, they are separate.
- Causal masking adds $-\infty$ to future columns ($j > i$) before softmax so training stays parallel without leaking future targets.
- Cross-attention takes $Q$ from the decoder and $K, V$ from the encoder, producing a $(T \times S)$ alignment matrix for $T$ target tokens and $S$ source frames.
- Self-attention is permutation-equivariant, so Transformers add sinusoidal (or learned) positional encodings; RNNs get order from recurrence.
- Every sublayer is wrapped in Add & Norm ($\operatorname{LayerNorm}(x + \operatorname{Sublayer}(x))$), paired with a position-wise ReLU feed-forward network.
- Encoders and masked decoder layers train in parallel; autoregressive generation runs step by step.
- Speech Transformers typically add convolutional subsampling (shrinking $T^2$) and local convolution modules (Conformers).

## Key terms

- **Self-attention**: An attention layer where queries, keys, and values all come from the same sequence so every token blends context from all positions.
- **Query (Q)**: The projected vector stating what information a token is searching for during attention.
- **Key (K)**: The projected vector advertising what a token contains so queries can score similarity with it.
- **Value (V)**: The projected vector holding the actual content passed forward in the weighted sum.
- **Scaled dot-product attention**: Computing $\operatorname{softmax}(QK^\top / \sqrt{d_k}) V$ so dot-product variance stays near one as dimension grows.
- **Multi-head attention**: Running several smaller attention projections in parallel, concatenating their outputs, and mixing them with an output matrix $W^O$.
- **Parameter sharing**: Reusing the same learned projection matrices $W^Q, W^K, W^V$ at every sequence position so variable lengths need no extra parameters.
- **Causal mask**: An upper-triangular matrix adding $-\infty$ to future score positions before softmax so a decoder cannot see ahead.
- **Cross-attention**: Encoder-decoder attention that takes queries from the decoder and keys and values from the encoder output.
- **Permutation equivariance**: Swapping input token positions swaps the output vectors in the exact same way, showing the layer has no built-in sense of order.
- **Positional encoding**: Sinusoidal or learned vectors added to embeddings to inject token order into a Transformer.
- **Residual connection**: Adding a sublayer's input directly to its output so gradients flow easily through deep stacks.
- **Layer normalisation**: Re-centering and rescaling each individual token vector across its feature dimension to stabilise activations.
- **Position-wise feed-forward network**: A two-layer ReLU MLP applied identically and independently to every token position after attention.
- **Teacher forcing**: Feeding the known target sequence (shifted right) into the decoder during training so all steps run in parallel.
- **Conformer**: A speech encoder block that sandwiches a local convolution module between multi-head self-attention and half-step feed-forward layers.

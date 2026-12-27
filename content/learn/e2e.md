After [representing words as vectors](learn-embeddings.html), every piece of a classic speech recogniser can be built from neural networks. Still, the [classic ASR pipeline](learn-asr.html) stitches together separate acoustic models, pronunciation dictionaries, language models, and forced alignments. Every hand-built boundary introduces errors and extra engineering. **End-to-end (E2E) speech recognition** replaces that chain with one neural network that maps audio features straight to text, trained from `(audio, transcript)` pairs alone. Here you learn the three major E2E families: **CTC**, **RNN-T**, and **attention-based encoder-decoders**, how they combine in a hybrid model, and the full path from a WAV file to a recognised sentence.

:::pre Before you start
- Logs, products, sums, probability, and chain rule: [Maths you need first](learn-foundations.html).
- Framing, windowing, STFT, and log-Mel filterbanks: [Spectrograms and MFCCs](learn-features.html).
- Forward table dynamic programming and log-domain sums: [Hidden Markov models](learn-hmm.html).
- Word Error Rate (WER), forced alignment, and language models: [Building a classic speech recogniser](learn-asr.html).
- Cross-entropy loss, softmax, and gradient descent: [Neural network basics](learn-nets.html).
- Strided convolutions and subsampling: [CNNs for speech](learn-cnn.html).
- Encoder-decoder models and soft attention weights: [RNNs, LSTMs and attention](learn-rnn.html).
- Self-attention, cross-attention, positional encoding, and masking: [Transformers](learn-transformers.html).
:::

## The alignment problem

**The problem.** Picture a 3-second recording of someone saying "speech". With a 10 ms frame hop, the audio becomes $T = 300$ feature vectors. The text `speech` has only $U = 6$ letters. Standard frame-level cross-entropy loss demands one target label for every single frame $t = 1, \dots, 300$. Without knowing which exact millisecond starts the `p`, which frames hold the stretched `ee`, and where the `ch` ends, you cannot compute cross-entropy. People speak at different speeds and stretch vowels differently, so labelling frame boundaries by hand is expensive and ambiguous.

**The idea.** Instead of forcing a human or an old HMM to mark timestamps before training, let the neural network consider every sensible alignment between the $T$ audio frames and the $U$ output tokens at once. Think of grading a spelling quiz spoken on a recording: you care whether the right letters appear in the right order, not which exact millisecond each letter started.

**The mechanism.** Classic systems solved alignment in stages: build a pronunciation lexicon, train monophone HMMs, run forced alignment to stamp every frame, then train a stronger model on those fixed stamps. End-to-end training drops the frame stamps completely. The training set contains only unaligned pairs $(X, Y)$, where $X = (x_1, \dots, x_T)$ is a sequence of acoustic feature frames and $Y = (y_1, \dots, y_U)$ is a sequence of characters, subwords, or phonemes.

Whenever an input stream is longer than its label sequence, the output order is **monotonic** (left to right in time), and frame-level labels are missing, the same alignment trick applies. Common applications of **Connectionist Temporal Classification (CTC)** include:

- **Automatic Speech Recognition (ASR):** audio frames to characters, subwords, or phonemes.
- **Handwriting recognition and OCR:** scanned image columns or pen strokes to text lines without cutting out single letters.
- **Lip reading (visual speech recognition):** video frames of moving lips to text.
- **Sign language and gesture recognition:** video or sensor streams to glosses or words.
- **Keyword spotting and phoneme recognition:** finding target words or phone strings directly in continuous speech.

It is less suited to tasks like machine translation, where word order swaps between languages instead of marching strictly left to right.

**Worked example.** Suppose an utterance has $T = 120$ frames for the 3-letter word `cat`. One speaker might say a quick `c`, a long `a`, and a short `t`: 10 frames of `c`, 90 of `a`, and 20 of `t`. Another speaker might use 25, 45, and 50 frames. Both share the exact same transcript `cat`, yet their frame-by-frame labels disagree on 45 of the 120 frames. An alignment-free loss treats both timings as valid ways to produce `cat`.

:::check A dataset gives you 10,000 audio clips and their transcripts, with no timestamps. Why does standard frame-by-frame cross-entropy fail to train directly?
Frame-by-frame cross-entropy needs one known target label $y_t$ at every frame $t = 1, \dots, T$. Because $T \gg U$ and no timestamps tell you which frame belongs to which character, there is no ground-truth label for each frame.
:::

{{pyq:J23_14}}

## CTC: the blank token and the collapse rule

**The problem.** Suppose you try to assign one letter to every frame and then merge repeated neighbouring letters: `cccaaaatt` becomes `cat`. That handles stretched sounds, right? Almost. What happens when a word contains a **double letter**, like `book` or `speech`? A frame path `bbboooookk` merges all five `o`s into one `o`, returning `bok`. You lose the difference between a long single `o` and two `o`s in a row.

**The idea.** Add one silent pause symbol called the **blank** token, written `_` (and also written $\epsilon$ or `-` in textbooks and exam papers). Blank means "emit no label on this frame". It plays two jobs at once: it absorbs silence or uncertain transition frames, and it sits between identical letters so they do not merge into one.

**The mechanism.** Let the target vocabulary be $V$ (for example, English letters plus space). **CTC** extends the output set to $V' = V \cup \{\_\}$. At each frame $t = 1, \dots, T$, the encoder produces a vector $h_t$, a linear layer projects it to $|V'|$ logits, and a softmax returns per-frame probabilities $p_t(k)$ for every $k \in V'$.

A frame-level alignment path is a string $\pi = (\pi_1, \dots, \pi_T)$ of length $T$. The **collapse function** $\mathcal{B}(\pi)$ maps $\pi$ to a label sequence in two strict steps, **in this exact order**:

1. **Merge** consecutive identical symbols (including consecutive blanks) into a single copy.
2. **Remove** all blank symbols `_`.

Notice why the order matters. If you removed blanks first, `b_o_o_k` would become `book`, and then merging repeats would wrongly turn it into `bok`. Merging first turns `b_o_o_k` into `b_o_o_k`, and only then does removing blanks give `book`. Also note that consecutive blanks such as `__` or `___` merge into a single `_`; extra blanks never add extra separation.

**Worked example.** Apply $\mathcal{B}$ to five frame paths step by step:

| Raw path $\pi$ | Step 1: merge consecutive repeats | Step 2: remove `_` |
| :--- | :--- | :--- |
| `__cc_aa__t` | `_c_a_t` | `cat` |
| `b_oo_k` | `b_o_k` | `bok` |
| `b_o_o_k` | `b_o_o_k` | `book` |
| `t__o_o` | `t_o_o` | `too` |
| `p_ee_p` | `p_e_p` | `pep` |

A tiny Python function makes the two-step rule impossible to misread:

```python
def ctc_collapse(path):
    out = []
    for ch in path:
        if not out or out[-1] != ch:
            out.append(ch)
    return ''.join(ch for ch in out if ch != '_')

for s in ['c_aa__t', 'hh_e_ll_l_oo', 'helloo']:
    print(s, '->', ctc_collapse(s))
```

Running this prints:

```text
c_aa__t -> cat
hh_e_ll_l_oo -> hello
helloo -> helo
```

:::trap Blank placement for double letters
Two identical adjacent letters in the target **must** have at least one blank between them in every valid CTC path. Without a blank, `hh_e_ll_l_oo` would collapse to `helo` instead of `hello`. Two blanks in a row (`__`) behave identically to one blank (`_`).
:::

:::check Which of these paths collapse to `peep`: (a) `pp_ee_pp`, (b) `p_e_e_p`, (c) `p__ee__p`?
Only (b) `p_e_e_p` collapses to `peep`. Both (a) and (c) merge the touching `ee` into a single `e`, giving `pep`.
:::

## CTC probability, loss, and the forward table

**The problem.** Many different paths $\pi$ collapse to the same transcript $Y$. To train the network with gradient descent, you need one number: the probability $P(Y \mid X)$ that the network assigns to the true transcript, regardless of which valid alignment it chose. Listing all $|V'|^T$ paths works for $T = 3$, where $3^3 = 27$. For a 3-second clip with $T = 300$ and 29 symbols, $29^{300}$ is larger than the number of atoms in the universe.

**The idea.** Add the probabilities of every valid path $\pi$ that collapses to $Y$. To avoid enumerating an astronomical number of paths, borrow the **forward algorithm** from [Hidden Markov models](learn-hmm.html) to reuse partial sums.

**The mechanism.** CTC makes a strong simplifying assumption called **conditional independence**: given the input audio $X$, the symbol predicted at frame $t$ does not depend on which symbols were predicted at earlier frames. The probability of one specific path $\pi$ is therefore the plain product of its per-frame probabilities:

$$P(\pi \mid X) = \prod_{t=1}^{T} p_t(\pi_t).$$

The probability of the target sequence $Y$ is the **marginal sum** over every path $\pi$ in the inverse image $\mathcal{B}^{-1}(Y)$ (the set of all length-$T$ paths collapsing to $Y$):

$$P(Y \mid X) = \sum_{\pi \in \mathcal{B}^{-1}(Y)} P(\pi \mid X) = \sum_{\pi \in \mathcal{B}^{-1}(Y)} \prod_{t=1}^{T} p_t(\pi_t).$$

During training, CTC minimises the negative natural log of that total probability:

$$\mathcal{L}_{\text{CTC}} = -\ln P(Y \mid X).$$

Remember this key fact: **CTC does not explicitly learn or supervise one single alignment during training.** It sums over every valid alignment, even though a trained CTC network often ends up producing spiky, peaky probabilities at roughly the right frames.

**The forward table.** Write an augmented target $Y'$ of length $S = 2U + 1$ by placing a blank before, between, and after every target symbol:

$$Y' = (\_, y_1, \_, y_2, \_, \dots, y_U, \_).$$

Index positions in $Y'$ by $s = 0, 1, \dots, 2U$. Define $\alpha(t, s)$ as the sum of probabilities of all valid length-$t$ prefixes that land on position $s$ of $Y'$.

- **Start ($t = 1$):** a path must begin on either the opening blank or the first target symbol:
  $$\alpha(1, 0) = p_1(\_), \qquad \alpha(1, 1) = p_1(y_1), \qquad \alpha(1, s) = 0 \text{ for } s \ge 2.$$
- **Recurrence ($t = 2, \dots, T$):** to arrive at state $s$, you could stay at $s$, step from $s - 1$, or **skip a blank** from $s - 2$ when the current symbol is not a blank and differs from the symbol two steps back ($Y'_s \neq \_$ and $Y'_s \neq Y'_{s-2}$):
  $$\alpha(t, s) = p_t(Y'_s) \cdot \begin{cases} \alpha(t-1, s) + \alpha(t-1, s-1) & \text{if } Y'_s = \_ \text{ or } Y'_s = Y'_{s-2}, \\ \alpha(t-1, s) + \alpha(t-1, s-1) + \alpha(t-1, s-2) & \text{otherwise.} \end{cases}$$
  (Any term with negative index $s - 1 < 0$ or $s - 2 < 0$ is $0$.)
- **End ($t = T$):** a valid full path must finish on either the last target symbol or the trailing blank:
  $$P(Y \mid X) = \alpha(T, 2U - 1) + \alpha(T, 2U).$$

This reduces the work from exponential $|V'|^T$ paths down to $O(T \cdot U)$ multiplications and additions. (In real training code, every step is computed in log space using log-sum-exp so long products never underflow to zero.)

**Worked example (by listing paths).** Let $T = 3$, alphabet $\{C, A, \_\}$, and target $Y = \text{CA}$. Suppose a network outputs:

| Frame | $p_t(\text{C})$ | $p_t(\text{A})$ | $p_t(\_)$ |
| :---: | :---: | :---: | :---: |
| $t = 1$ | $0.5$ | $0.2$ | $0.3$ |
| $t = 2$ | $0.2$ | $0.6$ | $0.2$ |
| $t = 3$ | $0.1$ | $0.5$ | $0.4$ |

Each row sums to $1.0$. To get a length-3 path collapsing to `CA`, we need `C` before `A` plus one extra slot (a repeated `C`, a repeated `A`, or a blank in any of the 3 positions). That gives **5 valid paths** out of $3^3 = 27$:

| Path $\pi$ | Why it collapses to `CA` | Product $p_1(\pi_1) p_2(\pi_2) p_3(\pi_3)$ | Probability |
| :---: | :--- | :--- | :---: |
| `CCA` | merge `CC` | $0.5 \times 0.2 \times 0.5$ | $0.050$ |
| `CAA` | merge `AA` | $0.5 \times 0.6 \times 0.5$ | $0.150$ |
| `CA_` | drop trailing `_` | $0.5 \times 0.6 \times 0.4$ | $0.120$ |
| `C_A` | drop middle `_` | $0.5 \times 0.2 \times 0.5$ | $0.050$ |
| `_CA` | drop leading `_` | $0.3 \times 0.2 \times 0.5$ | $0.030$ |

Sum all five probabilities:

$$P(\text{CA} \mid X) = 0.050 + 0.150 + 0.120 + 0.050 + 0.030 = 0.400.$$

The CTC loss is the negative natural log:

$$\mathcal{L}_{\text{CTC}} = -\ln(0.400) \approx 0.9163.$$

**Same example with the forward table.** Here $Y' = (\_, \text{C}, \_, \text{A}, \_)$ ($s = 0, 1, 2, 3, 4$).

- **$t = 1$:** $\alpha(1, 0) = p_1(\_) = 0.300$, $\alpha(1, 1) = p_1(\text{C}) = 0.500$, all others $0$.
- **$t = 2$:**
  - $s = 0$ (`_`): $0.300 \times 0.2 = 0.060$.
  - $s = 1$ (`C`): $(0.500 + 0.300) \times 0.2 = 0.160$.
  - $s = 2$ (`_`): $(0 + 0.500) \times 0.2 = 0.100$.
  - $s = 3$ (`A`): $(0 + 0 + 0.500) \times 0.6 = 0.300$ (skips blank at $s = 2$ because `A` $\neq$ `C`).
  - $s = 4$ (`_`): $0$.
- **$t = 3$:**
  - $s = 0$ (`_`): $0.060 \times 0.4 = 0.024$.
  - $s = 1$ (`C`): $(0.160 + 0.060) \times 0.1 = 0.022$.
  - $s = 2$ (`_`): $(0.100 + 0.160) \times 0.4 = 0.104$.
  - $s = 3$ (`A`): $(0.300 + 0.100 + 0.160) \times 0.5 = 0.560 \times 0.5 = 0.280$.
  - $s = 4$ (`_`): $(0 + 0.300) \times 0.4 = 0.120$.

Adding the final two states gives $\alpha(3, 3) + \alpha(3, 4) = 0.280 + 0.120 = 0.400$, matching the path sum exactly.

<figure><svg viewBox="0 0 700 314" role="img" aria-label="CTC forward trellis for target CA across three frames"><defs><marker id="e2e-arr-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#c4b2ff"/></marker><marker id="e2e-arr-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#7fd6e0"/></marker><marker id="e2e-arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#9691a5"/></marker></defs><text x="180" y="26" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">t = 1</text><text x="350" y="26" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">t = 2</text><text x="520" y="26" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">t = 3</text><text x="48" y="68" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">s=0  _</text><text x="48" y="120" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">s=1  C</text><text x="48" y="172" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">s=2  _</text><text x="48" y="224" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">s=3  A</text><text x="48" y="276" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">s=4  _</text><line x1="216" y1="62" x2="310" y2="62" stroke="#9691a5" stroke-width="1.6" marker-end="url(#e2e-arr-g)"/><line x1="216" y1="70" x2="310" y2="108" stroke="#9691a5" stroke-width="1.6" marker-end="url(#e2e-arr-g)"/><line x1="216" y1="114" x2="310" y2="114" stroke="#9691a5" stroke-width="1.6" marker-end="url(#e2e-arr-g)"/><line x1="216" y1="122" x2="310" y2="160" stroke="#9691a5" stroke-width="1.6" marker-end="url(#e2e-arr-g)"/><path d="M210 132 Q238 190 310 214" fill="none" stroke="#7fd6e0" stroke-width="2" stroke-dasharray="6,4" marker-end="url(#e2e-arr-c)"/><line x1="386" y1="62" x2="480" y2="62" stroke="#9691a5" stroke-width="1.6" marker-end="url(#e2e-arr-g)"/><line x1="386" y1="70" x2="480" y2="108" stroke="#9691a5" stroke-width="1.6" marker-end="url(#e2e-arr-g)"/><line x1="386" y1="114" x2="480" y2="114" stroke="#9691a5" stroke-width="1.6" marker-end="url(#e2e-arr-g)"/><line x1="386" y1="122" x2="480" y2="160" stroke="#9691a5" stroke-width="1.6" marker-end="url(#e2e-arr-g)"/><path d="M380 132 Q408 190 480 214" fill="none" stroke="#7fd6e0" stroke-width="2" stroke-dasharray="6,4" marker-end="url(#e2e-arr-c)"/><line x1="386" y1="166" x2="480" y2="166" stroke="#9691a5" stroke-width="1.6" marker-end="url(#e2e-arr-g)"/><line x1="386" y1="174" x2="480" y2="210" stroke="#9691a5" stroke-width="1.6" marker-end="url(#e2e-arr-g)"/><line x1="386" y1="220" x2="480" y2="220" stroke="#c4b2ff" stroke-width="2" marker-end="url(#e2e-arr-p)"/><line x1="386" y1="228" x2="480" y2="266" stroke="#c4b2ff" stroke-width="2" marker-end="url(#e2e-arr-p)"/><rect x="144" y="45" width="72" height="34" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="180" y="67" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.300</text><rect x="144" y="97" width="72" height="34" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/><text x="180" y="119" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.500</text><rect x="314" y="45" width="72" height="34" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="350" y="67" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.060</text><rect x="314" y="97" width="72" height="34" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="350" y="119" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.160</text><rect x="314" y="149" width="72" height="34" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="350" y="171" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.100</text><rect x="314" y="201" width="72" height="34" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/><text x="350" y="223" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.300</text><rect x="484" y="45" width="72" height="34" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="520" y="67" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.024</text><rect x="484" y="97" width="72" height="34" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="520" y="119" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.022</text><rect x="484" y="149" width="72" height="34" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="520" y="171" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.104</text><rect x="484" y="201" width="72" height="34" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2.2"/><text x="520" y="223" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.280</text><rect x="484" y="253" width="72" height="34" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2.2"/><text x="520" y="275" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.120</text><path d="M562 218 H576 V270 H562" fill="none" stroke="#c4b2ff" stroke-width="1.8"/><line x1="576" y1="244" x2="590" y2="244" stroke="#c4b2ff" stroke-width="1.8"/><text x="598" y="240" fill="#c4b2ff" font-family="inherit" font-size="15">sum =</text><text x="598" y="260" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">0.400</text><line x1="144" y1="299" x2="190" y2="299" stroke="#7fd6e0" stroke-width="2" stroke-dasharray="6,4"/><text x="198" y="304" fill="#7fd6e0" font-family="inherit" font-size="15">skip blank (C → A)</text></svg><figcaption>Forward table for target CA across three frames. Solid arrows stay or step down one row; curved dashed cyan arrows skip the middle blank because C and A differ. Adding the two valid final rows gives $P(\text{CA}) = 0.280 + 0.120 = 0.400$.</figcaption></figure>

**Decoding: greedy versus beam search.** At test time you do not know $Y$. **Greedy CTC decoding** picks the single highest-probability symbol at every frame, then collapses. It is fast, yet it can pick the wrong transcript because it ignores how probability mass splits across multiple alignments.

Take $T = 2$ frames with $p_1(\_) = 0.6, p_1(\text{A}) = 0.4$ and $p_2(\_) = 0.6, p_2(\text{A}) = 0.4$. Greedy picks `__` (probability $0.6 \times 0.6 = 0.36$), returning the **empty string**. Yet three paths collapse to `A`:

- `AA`: $0.4 \times 0.4 = 0.16$
- `A_`: $0.4 \times 0.6 = 0.24$
- `_A`: $0.6 \times 0.4 = 0.24$

Their total is $P(\text{A}) = 0.64$, nearly twice as likely as empty string ($0.36$). **Prefix beam search** fixes this by keeping the top $B$ collapsed prefixes at each frame and summing probabilities of paths that merge onto the same prefix.

Try collapsing a word with a double letter like `HHE_LL_LO`, then change the target to a repeated letter like `AA` with the same three frames to see how many paths disappear when a blank is forced between identical symbols.

{{widget:ctc}}

:::check With $T = 4$ frames and alphabet $\{B, \_\}$, list all valid CTC paths that collapse to `BB`.
Because both symbols are `B`, at least one blank must separate them. That leaves 5 valid paths: `BB_B`, `B_BB`, `B_B_`, `B__B`, and `_B_B`. Notice that `BBB_` and `BBBB` are invalid because they collapse to a single `B`.
:::

{{pyq:J26Q2_14}}

{{pyq:J26Q2_6}}

## RNN-T: adding an internal language model

**The problem.** CTC makes two painful compromises. First, its conditional independence assumption means the frame predictor never sees which words it has already emitted. If the audio for "recognize speech" is slightly slurred, CTC cannot lean on text history to tell "recognize speech" from "wreck a nice beach" without bolting on an external language model during decoding. Second, because CTC consumes one frame per step and cannot emit two symbols on one frame, the output can never be longer than the input ($U \le T$).

**The idea.** Split the work between two networks: one listens to the audio, and the other reads the text already produced, acting as an internal language model. A small third network blends their vectors to decide whether to emit the next token or stay quiet and move to the next frame. That architecture is the **RNN-Transducer (RNN-T)**, introduced by Alex Graves (2012).

**The mechanism.** An RNN-T has three components:

1. **Encoder (transcription network):** scans the acoustic frames $x_1, \dots, x_T$ and produces acoustic vectors $h_1^{\text{enc}}, \dots, h_T^{\text{enc}}$.
2. **Predictor (prediction network):** takes only the **previously emitted non-blank tokens** $(y_1, \dots, y_u)$ (with a start blank fed in at $u = 0$) and produces a label-history vector $h_u^{\text{pred}}$. It never sees the audio frames, and blank tokens are never fed back into it. Because it predicts what tends to follow the text so far, it acts like an internal autoregressive language model.
3. **Joiner (joint network):** combines the current encoder vector $h_t^{\text{enc}}$ and predictor vector $h_u^{\text{pred}}$ to score every vocabulary token plus the blank symbol `_`.

The classic additive joiner computes:

$$z_{t,u} = \phi\bigl(h_t^{\text{enc}} + h_u^{\text{pred}}\bigr),$$

where $\phi$ is a nonlinearity such as $\tanh$ or ReLU (in practice often followed by a linear output layer and softmax over $V \cup \{\_\}$). Note the version difference: in Graves's original 2012 paper, the transcription and prediction networks directly output vectors of size $|V| + 1$ that were summed linearly and passed to a softmax, with no hidden $\tanh$ layer in between; later RNN-T models add the nonlinearity and projection layer shown above.

Testing the two extremes makes each component's role crystal clear:

- **If $h_t^{\text{enc}} = \mathbf{0}$ (encoder is silent):** $z_{t,u} = \phi(\mathbf{0} + h_u^{\text{pred}}) = \phi(h_u^{\text{pred}})$. No acoustic information reaches the output. The model predicts the next token from past text alone, behaving like a **pure unconditional language model**.
- **If $h_u^{\text{pred}} = \mathbf{0}$ (predictor is silent):** $z_{t,u} = \phi(h_t^{\text{enc}} + \mathbf{0}) = \phi(h_t^{\text{enc}})$. No text history reaches the output. Each frame depends only on the encoder, behaving like a **pure CTC-like acoustic model**.

<figure><svg viewBox="0 0 700 250" role="img" aria-label="RNN-T architecture with encoder, predictor, and joiner"><defs><marker id="e2e-arch-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#c4b2ff"/></marker><marker id="e2e-arch-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#7fd6e0"/></marker><marker id="e2e-arch-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#9691a5"/></marker></defs><rect x="16" y="36" width="128" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="80" y="61" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Audio frames</text><text x="80" y="81" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">x(1) ... x(T)</text><line x1="144" y1="65" x2="174" y2="65" stroke="#c4b2ff" stroke-width="2" marker-end="url(#e2e-arch-p)"/><rect x="178" y="36" width="136" height="58" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/><text x="246" y="61" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Encoder</text><text x="246" y="81" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">acoustic net</text><rect x="16" y="152" width="128" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="80" y="177" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Past labels</text><text x="80" y="197" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">y(1) ... y(u)</text><text x="80" y="232" fill="#9691a5" font-family="inherit" font-size="15" text-anchor="middle">no blanks fed back</text><line x1="144" y1="181" x2="174" y2="181" stroke="#7fd6e0" stroke-width="2" marker-end="url(#e2e-arch-c)"/><rect x="178" y="152" width="136" height="58" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/><text x="246" y="177" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Predictor</text><text x="246" y="197" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">internal LM</text><path d="M314 65 H364 V108 H392" fill="none" stroke="#c4b2ff" stroke-width="2" marker-end="url(#e2e-arch-p)"/><text x="348" y="52" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">enc(t)</text><path d="M314 181 H364 V138 H392" fill="none" stroke="#7fd6e0" stroke-width="2" marker-end="url(#e2e-arch-c)"/><text x="348" y="204" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">pred(u)</text><rect x="396" y="86" width="150" height="74" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/><text x="471" y="114" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Joiner</text><text x="471" y="138" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">φ(enc(t) + pred(u))</text><line x1="546" y1="123" x2="574" y2="123" stroke="#9691a5" stroke-width="2" marker-end="url(#e2e-arch-g)"/><rect x="578" y="86" width="108" height="74" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="632" y="114" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Softmax</text><text x="632" y="138" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">V ∪ { _ }</text><text x="632" y="184" fill="#9691a5" font-family="inherit" font-size="15" text-anchor="middle">_ → t+1, u</text><text x="632" y="206" fill="#9691a5" font-family="inherit" font-size="15" text-anchor="middle">y → t, u+1</text></svg><figcaption>RNN-T separates audio encoding from label history. Zeroing $\text{enc}(t)$ leaves only the predictor (an unconditional language model); zeroing $\text{pred}(u)$ leaves only the encoder (a CTC-like acoustic model).</figcaption></figure>

:::check An RNN-T emits the sequence `c`, `_`, `_`, `a`, `_`, `t`. Which symbols are actually fed into the predictor network?
Only the non-blank tokens `c`, `a`, and `t` (after the initial start blank). Blank symbols advance the audio frame counter $t$ and never update the predictor state.
:::

{{pyq:J26_13}}

## Walking the RNN-T grid and streaming

**The problem.** Because an RNN-T can emit multiple tokens on one frame *and* skip frames with blanks, you need a clean picture of every possible alignment between $T$ audio frames and $U$ target tokens.

**The idea.** Draw a 2D city map (**lattice**) where walking **east** listens to the next audio frame, and walking **north** writes down the next text token. Every route from the bottom-left corner to the top-right corner is one valid alignment.

**The mechanism.** Every grid node $(t, u)$ means "we have consumed $t$ acoustic frames and emitted $u$ target tokens so far". At node $(t, u)$, the Joiner takes $h_t^{\text{enc}}$ and $h_u^{\text{pred}}$ and gives a probability distribution over $V \cup \{\_\}$. Only two moves leave $(t, u)$:

- **Blank (`_`):** move **right** to $(t + 1, u)$. No text token is emitted, and the decoder advances to the next frame.
- **Non-blank token ($y_{u+1}$):** move **up** to $(t, u + 1)$. One text token is emitted, the predictor updates with $y_{u+1}$, and the decoder stays on frame $t$.

Because a vertical move does not advance $t$, the model can emit two or more tokens on a single frame. That lifts CTC's length limit $U \le T$.

**Counting paths (watch the end rule).** To walk from $(0, 0)$ to $(T, U)$, every path takes exactly $T$ horizontal blank steps and $U$ vertical symbol steps, emitting $y_1, \dots, y_U$ in strict order. The number of corner-to-corner paths is the number of ways to pick which $U$ of the $T + U$ steps move up:

$$\text{Corner-to-corner paths} = \binom{T + U}{U} = \frac{(T + U)!}{T!\,U!}.$$

:::note Two termination conventions in textbooks and exams
In the corner-to-corner grid starting at $(0, 0)$ and ending at $(T, U)$, all $\binom{T + U}{U}$ paths count. In Graves's original 2012 paper (which indexes frames $t = 1, \dots, T$ and finishes with probability $\alpha(T, U)\,\emptyset(T, U)$), the **last move must be a blank** closing the final frame $T$. Fixing the last step as a blank leaves $T - 1$ blanks and $U$ symbols to order earlier, giving $\binom{T + U - 1}{U}$ paths. Always state which convention you use on an exam.
:::

**Why RNN-T streams naturally.** When the encoder is causal (such as a unidirectional LSTM or a chunked Transformer), $h_t^{\text{enc}}$ depends only on frames up to $t$. As soon as frame $t$ arrives, the Joiner can emit zero, one, or several tokens, then emit a blank to wait for frame $t + 1$. You get live captions word by word without waiting for the speaker to finish the sentence. That is why RNN-T is widely used for on-device voice assistants and live captioning.

**Worked example.** Consider $T = 2$ frames and target $Y = (H)$ ($U = 1$). Every corner-to-corner path takes $2$ blanks and $1$ symbol $H$:

$$\binom{2 + 1}{1} = \binom{3}{1} = 3 \text{ paths.}$$

1. `(_, _, H)`: $(0,0) \to (1,0) \to (2,0) \to (2,1)$.
2. `(_, H, _)`: $(0,0) \to (1,0) \to (1,1) \to (2,1)$.
3. `(H, _, _)`: $(0,0) \to (0,1) \to (1,1) \to (2,1)$.

Under the blank-closing rule, only paths 2 and 3 end with `_`, giving $\binom{2 + 1 - 1}{1} = \binom{2}{1} = 2$ paths. For a larger grid like $T = 3, U = 2$, there are $\binom{5}{2} = 10$ corner-to-corner paths, and $\binom{4}{2} = 6$ ending in a blank.

<figure><svg viewBox="0 0 700 282" role="img" aria-label="RNN-T lattice grid for three frames and two output tokens H and I"><text x="72" y="176" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">H ↑</text><text x="72" y="96" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">I ↑</text><text x="150" y="256" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">t=0</text><text x="270" y="256" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">t=1</text><text x="390" y="256" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">t=2</text><text x="510" y="256" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">t=3</text><line x1="150" y1="210" x2="510" y2="210" stroke="#4b475c" stroke-width="2"/><line x1="150" y1="130" x2="510" y2="130" stroke="#4b475c" stroke-width="2"/><line x1="150" y1="50" x2="510" y2="50" stroke="#4b475c" stroke-width="2"/><line x1="150" y1="210" x2="150" y2="50" stroke="#4b475c" stroke-width="2"/><line x1="270" y1="210" x2="270" y2="50" stroke="#4b475c" stroke-width="2"/><line x1="390" y1="210" x2="390" y2="50" stroke="#4b475c" stroke-width="2"/><line x1="510" y1="210" x2="510" y2="50" stroke="#4b475c" stroke-width="2"/><polyline points="150,210 270,210 270,130 390,130 390,50 510,50" fill="none" stroke="#c4b2ff" stroke-width="4" stroke-linejoin="round"/><circle cx="150" cy="210" r="6" fill="#c4b2ff"/><circle cx="270" cy="210" r="5" fill="#c4b2ff"/><circle cx="390" cy="210" r="4" fill="#9691a5"/><circle cx="510" cy="210" r="4" fill="#9691a5"/><circle cx="150" cy="130" r="4" fill="#9691a5"/><circle cx="270" cy="130" r="5" fill="#c4b2ff"/><circle cx="390" cy="130" r="5" fill="#c4b2ff"/><circle cx="510" cy="130" r="4" fill="#9691a5"/><circle cx="150" cy="50" r="4" fill="#9691a5"/><circle cx="270" cy="50" r="4" fill="#9691a5"/><circle cx="390" cy="50" r="5" fill="#c4b2ff"/><circle cx="510" cy="50" r="7" fill="#7fd6e0"/><text x="210" y="200" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">_</text><text x="255" y="173" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="end">H</text><text x="330" y="120" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">_</text><text x="375" y="93" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="end">I</text><text x="450" y="40" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">_</text><text x="150" y="233" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">(0,0)</text><text x="546" y="55" fill="#7fd6e0" font-family="inherit" font-size="15">(3,2)</text><text x="556" y="102" fill="#bebaca" font-family="inherit" font-size="15">Path shown:</text><text x="556" y="124" fill="#eeedf3" font-family="inherit" font-size="15">(_, H, _, I, _)</text><text x="556" y="160" fill="#9691a5" font-family="inherit" font-size="15">→ blank (t+1, u)</text><text x="556" y="182" fill="#9691a5" font-family="inherit" font-size="15">↑ symbol (t, u+1)</text></svg><figcaption>RNN-T lattice for $T = 3$ frames and output $Y = (\text{H}, \text{I})$. Every corner-to-corner path takes 3 blank steps right and 2 symbol steps up, giving $\binom{5}{2} = 10$ paths; $\binom{4}{2} = 6$ of them end with a blank closing the final frame.</figcaption></figure>

Walk from $(0, 0)$ to $(3, 3)$ by clicking the blank and symbol buttons; watch how emitting two symbols before clicking blank stacks them vertically on the same audio frame, and compare the total path count with the blank-ending count at the bottom.

{{widget:rnnt}}

:::check An RNN-T runs on $T = 4$ frames with target length $U = 2$. How many corner-to-corner paths exist, and how many end with a blank?
Corner-to-corner: $\binom{4 + 2}{2} = \binom{6}{2} = 15$ paths. Ending with a blank: $\binom{4 + 2 - 1}{2} = \binom{5}{2} = 10$ paths.
:::

{{pyq:J26Q2_8}}

{{pyq:J26Q2_13}}

## Attention encoder-decoder models and soft alignment

**The problem.** Both CTC and RNN-T force alignment to march forward frame by frame, and RNN-T's Joiner only sees one frame $h_t^{\text{enc}}$ at a time. When you have the whole recording available offline (as in transcribing a podcast or voice note), the decoder can do better by looking across the entire utterance at every step.

**The idea.** Use the same **attention-based encoder-decoder (AED)** architecture from [recurrent networks](learn-rnn.html) and [Transformers](learn-transformers.html), popularised for speech by **Listen, Attend and Spell (LAS)** (Chan et al., 2015). The encoder compresses the audio into vectors $h_1, \dots, h_T$. At each output step $i$, the decoder computes a **soft alignment** over all $T$ encoder frames, blends them into a context vector, and predicts the next token conditioned on all earlier tokens $y_{<i}$.

**The mechanism.** At decoding step $i$, attention produces weights $\alpha_{i,t} \ge 0$ that sum to $1$ across frames $t = 1, \dots, T$:

$$\sum_{t=1}^{T} \alpha_{i,t} = 1, \qquad c_i = \sum_{t=1}^{T} \alpha_{i,t}\,h_t.$$

The decoder predicts $P(y_i \mid y_{<i}, c_i)$ and trains with standard autoregressive cross-entropy (teacher forcing):

$$\mathcal{L}_{\text{att}} = -\sum_{i=1}^{U} \ln P(y_i \mid y_{<i}, X).$$

In machine translation, words often reorder across languages, so attention weights jump back and forth. Speech is different: spoken sounds occur in strict left-to-right order matching the audio timeline. Ideal speech attention therefore peaks along a **rising diagonal** from $(t = 1, i = 1)$ to $(t = T, i = U)$.

Two failure modes show up frequently on exams:

1. **Backward attention shift:** because standard content-based attention is not forced to move forward, weights can jump back to earlier frames. That violates **monotonic alignment** and causes the decoder to loop and repeat phrases.
2. **Uniform attention:** if $\alpha_{i,t} = 1/T$ for every frame $t$, then every decoding step sees the exact same context vector $c_i = \frac{1}{T}\sum_{t=1}^T h_t$, a flat average of the whole recording. The model still runs mechanically and emits tokens, yet it has lost all sense of *when* each sound happened, producing **poor alignment** (deletions, repetitions, or hallucinations).

**Worked example.** Suppose an encoder outputs 4 tiny vectors:
$h_1 = [1, 0]$, $h_2 = [0, 2]$, $h_3 = [2, 0]$, $h_4 = [0, 1]$.

- **Monotonic peaked attention:**
  - At step 1, weights $[0.7, 0.2, 0.1, 0.0]$ focus on the start:
    $c_1 = 0.7[1,0] + 0.2[0,2] + 0.1[2,0] + 0.0[0,1] = [0.9, 0.4]$.
  - At step 2, weights $[0.1, 0.1, 0.7, 0.1]$ move forward to frame 3:
    $c_2 = 0.1[1,0] + 0.1[0,2] + 0.7[2,0] + 0.1[0,1] = [1.5, 0.3]$.
  The two steps receive distinct, time-localised summaries.
- **Uniform attention:**
  - Weights $[0.25, 0.25, 0.25, 0.25]$ give:
    $c_1 = c_2 = 0.25([1,0] + [0,2] + [2,0] + [0,1]) = [0.75, 0.75]$.
  Step 1 and step 2 read the exact same smeared average.

:::check In an attention ASR decoder, weights for step 5 peak at frame $t = 90$, and weights for step 6 peak at frame $t = 40$. Does this stop decoding, or what rule does it violate?
Decoding keeps running, yet jumping from frame 90 back to frame 40 violates **monotonic alignment**. The decoder is likely to repeat earlier words or lose track of its place in the recording.
:::

{{pyq:J26Q2_3}}

## Comparing CTC, RNN-T, and attention models

**The problem.** Now you have three end-to-end recipes. Which one is most accurate, which one streams live, and what happens if you combine two of them?

**The idea.** Compare them by how much context each one uses and how tightly it constrains alignment. Adding context usually lowers error rate in offline benchmarks; tightening alignment usually makes training faster and streaming easier.

| Property | CTC | RNN-T | Attention (AED) |
| :--- | :--- | :--- | :--- |
| **Alignment** | Hard monotonic (marginalised over paths) | Hard monotonic lattice (marginalised over paths) | Soft global attention (not forced monotonic) |
| **Conditional independence** | Yes (frames independent given encoder) | No (conditions on past non-blank tokens) | No (full autoregressive history) |
| **Internal LM** | None | Yes (Predictor network) | Yes (Decoder network) |
| **Output length** | Must satisfy $U \le T$ | Unbounded ($U$ can exceed $T$) | Unbounded (stops at `<eos>`) |
| **Streaming** | Easy (with causal encoder) | Natural (designed for streaming) | Hard (needs full utterance or chunking) |
| **Typical offline WER** | Highest | Middle | Lowest |

In **offline recognition with matched training data and model capacity**, the typical ordering of Word Error Rate (where **lower is better**) is:

$$\text{WER}(\text{AED}) < \text{WER}(\text{RNN-T}) < \text{WER}(\text{CTC}).$$

Why? CTC predicts every frame independently, so it cannot learn text structure directly. RNN-T removes that independence assumption with its predictor network while keeping monotonic frame-by-frame alignment. AED removes strict monotonic alignment too and attends over the entire audio sequence at every step, giving the richest acoustic and linguistic context. Treat this as a **tendency, not a law**: on streaming tasks, very long recordings, or noisy utterances where soft attention drifts, RNN-T or hybrid models often match or beat pure AED.

**Hybrid CTC-attention.** Kim, Hori, and Watanabe (2016/2017) noticed that CTC and attention fix each other's weaknesses. CTC enforces left-to-right monotonic alignment so training converges quickly even on long or noisy clips, while the attention decoder drops conditional independence. Put both heads on top of **one shared encoder** and train with a weighted sum of their losses:

$$\mathcal{L} = \lambda\,\mathcal{L}_{\text{CTC}} + (1 - \lambda)\,\mathcal{L}_{\text{att}}.$$

A common choice for the trade-off weight is $\lambda \approx 0.3$ (for example, $0.3$ on CTC and $0.7$ on attention). At test time, **joint CTC-attention beam search** scores each candidate prefix using both branches so attention cannot loop backward or stop too early.

<figure><svg viewBox="0 0 700 264" role="img" aria-label="Hybrid CTC and attention encoder-decoder architecture"><defs><marker id="e2e-hyb-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#c4b2ff"/></marker><marker id="e2e-hyb-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#7fd6e0"/></marker><marker id="e2e-hyb-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#9691a5"/></marker></defs><rect x="16" y="98" width="110" height="68" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="71" y="128" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Log-Mel</text><text x="71" y="149" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">10 ms hop</text><line x1="126" y1="132" x2="152" y2="132" stroke="#9691a5" stroke-width="2" marker-end="url(#e2e-hyb-g)"/><rect x="156" y="98" width="104" height="68" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="208" y="128" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Conv 4×</text><text x="208" y="149" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">subsample</text><line x1="260" y1="132" x2="286" y2="132" stroke="#9691a5" stroke-width="2" marker-end="url(#e2e-hyb-g)"/><rect x="290" y="92" width="126" height="80" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/><text x="353" y="124" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Shared</text><text x="353" y="145" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Encoder</text><text x="353" y="164" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">H</text><path d="M416 112 H446 V58 H468" fill="none" stroke="#c4b2ff" stroke-width="2" marker-end="url(#e2e-hyb-p)"/><path d="M416 152 H446 V192 H468" fill="none" stroke="#7fd6e0" stroke-width="2" marker-end="url(#e2e-hyb-c)"/><rect x="472" y="24" width="120" height="68" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/><text x="532" y="54" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">CTC head</text><text x="532" y="75" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">L_CTC (λ)</text><rect x="472" y="158" width="120" height="68" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/><text x="532" y="188" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Decoder</text><text x="532" y="209" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">L_att (1−λ)</text><path d="M592 58 H616 V116 H623" fill="none" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#e2e-hyb-p)"/><path d="M592 192 H616 V148 H623" fill="none" stroke="#7fd6e0" stroke-width="1.8" marker-end="url(#e2e-hyb-c)"/><rect x="626" y="102" width="60" height="60" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><text x="656" y="128" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Sum</text><text x="656" y="149" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">Loss</text><text x="532" y="126" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">monotonic</text><text x="532" y="145" fill="#9691a5" font-family="inherit" font-size="15" text-anchor="middle">guide</text><text x="536" y="248" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">context over past tokens</text></svg><figcaption>Hybrid CTC-attention shares one encoder. During training, CTC enforces left-to-right monotonic alignment while the attention decoder models full output context.</figcaption></figure>

:::extra Conformer encoders
Pure Transformers excel at global content interactions across a sentence, while CNNs excel at local acoustic patterns such as transitions inside a consonant. The **Conformer** (Gulati et al., 2020) puts convolution modules inside each Transformer encoder block alongside multi-head self-attention and feed-forward layers. Many modern CTC, RNN-T, and hybrid ASR systems use a Conformer encoder.
:::

:::check You are building a live voice-typing keyboard on a phone with low latency, and separately an offline subtitle tool for recorded lectures. Which E2E family best fits each?
Live low-latency voice typing favours **RNN-T** (with a causal encoder), because it streams word by word while keeping an internal language model. Offline lecture subtitling favours **AED** or **hybrid CTC-attention**, which can attend globally over the full recording for lower WER.
:::

{{pyq:J26Q2_11}}

## The full WAV-to-text pipeline

**The problem.** Putting all the earlier lessons together on a 10-mark exam question means walking cleanly from a raw `.wav` file on disk to a printed transcript and an error score, without skipping a stage.

**The idea.** Follow the data forward one transformation at a time: raw audio numbers become frame features, features shrink in time and pass through a Transformer encoder, a hybrid CTC/attention head trains the network, decoding picks the text, and edit distance measures the errors.

**The mechanism.** Nine ordered stages take raw WAV files and transcripts to a trained Transformer-based ASR system:

1. **Data preparation and tokenisation.** Resample every WAV file to one sample rate (commonly 16 kHz mono), normalise amplitude, and remove corrupted or overly long clips. Clean transcripts (consistent case and punctuation) and tokenise into characters or subwords (BPE / SentencePiece). Add special tokens: `<blank>` (for CTC), `<sos>`, `<eos>`, and `<unk>`.
2. **Pre-emphasis, framing, and windowing.** Optionally apply pre-emphasis ($x'[n] = x[n] - 0.97\,x[n-1]$) to boost high frequencies. Slice the waveform into overlapping frames (typically 25 ms window, 10 ms hop) where speech is roughly stationary, and multiply each frame by a Hann or Hamming window to cut edge discontinuities (spectral leakage).
3. **STFT, log-Mel features, and SpecAugment.** Run an FFT-based Short-Time Fourier Transform on each frame to get complex values $S(t, f)$. Compute power $|S(t, f)|^2$, pass it through a Mel filterbank (commonly 80 triangular filters), and take the logarithm to get log-Mel filterbank features. Apply mean-variance normalisation (CMVN). During training only, apply **SpecAugment** (Park et al., 2019): time warping, frequency masking (zeroing random bands of frequency bins), and time masking (zeroing random blocks of frames) so the model does not overfit.
4. **Convolutional subsampling and positional encoding.** At a 10 ms hop, a 10-second clip has $T = 1000$ frames, and self-attention costs $O(T^2)$. Two stride-2 2D convolution layers cut length by $4\times$ (to 40 ms per step, $T' = 250$), shrinking $T^2$ by $16\times$ while learning local time-frequency patterns. Project the features to width $d_{\text{model}}$ and add sinusoidal or relative positional encodings so the Transformer knows frame order.
5. **Transformer encoder.** Stack $N$ layers of multi-head self-attention (MHSA), position-wise feed-forward network (FFN), residual skip connections, and layer normalisation. Output contextual acoustic vectors $H = (h_1, \dots, h_{T'})$.
6. **Transformer decoder.** Stack $M$ autoregressive layers with **masked MHSA** (causal mask hiding future target tokens), **cross-attention** (queries from decoder, keys and values from $H$), and an FFN, followed by a linear layer and softmax predicting $P(y_u \mid y_{<u}, H)$.
7. **Hybrid loss and training.** Attach a CTC linear head to $H$ for $\mathcal{L}_{\text{CTC}}$ and compute teacher-forced cross-entropy $\mathcal{L}_{\text{att}}$ on the decoder (often with label smoothing). Minimise $\mathcal{L} = \lambda \mathcal{L}_{\text{CTC}} + (1 - \lambda)\mathcal{L}_{\text{att}}$ using Adam or AdamW, learning-rate warmup (Noam schedule), and gradient clipping.
8. **Decoding.** Run greedy CTC decoding (merge repeats, then drop `<blank>`) or **joint CTC-attention beam search**, optionally adding an external language model score (**shallow fusion**).
9. **Evaluation.** Compute Word Error Rate $\mathrm{WER} = (S + D + I)/N$ (substitutions, deletions, and insertions divided by reference word count) and Character Error Rate (CER) on held-out test clips.

**Worked example (why subsampling matters).** Consider a 4-second audio clip at a 10 ms hop: $T = 400$ frames. Without subsampling, an encoder self-attention matrix has $T^2 = 400^2 = 160{,}000$ attention scores per head per layer. After two stride-2 convolution layers ($4\times$ subsampling), $T' = 400 / 4 = 100$ frames. The attention matrix drops to $100^2 = 10{,}000$ scores, a $16\times$ reduction in memory and attention work.

:::check A 10-second utterance uses a 10 ms frame hop, followed by two stride-2 convolutional subsampling layers. How many frames enter the Transformer encoder, and by what factor does $T^2$ shrink?
At 10 ms per frame, 10 seconds gives $T = 1000$ frames. Two stride-2 layers divide length by $2 \times 2 = 4$, leaving $T' = 250$ frames. Because $250^2 = 62{,}500$ versus $1000^2 = 1{,}000{,}000$, $T^2$ shrinks by a factor of $16\times$.
:::

{{pyq:D23F_8}}

## What gets asked

This table covers six end terms and seven quizzes. That is a small sample, so treat mark totals as a guide to what appears rather than a prediction of the next exam.

| Plain-English question pattern | Where it appeared | Marks |
| :--- | :--- | :---: |
| Full Transformer ASR pipeline from WAV to text | September 2023 end term (morning) | 10 |
| CTC path listing, probabilities, and loss by hand | January 2026 Quiz 2; May 2025 Quiz 2 | 5 each |
| RNN-T lattice paths for a tiny grid | January 2026 Quiz 2 | 5 |
| Why alignment matters and how CTC solves it | January 2023 end term (afternoon); September 2023 Quiz 2 | 3; 2 |
| Typical WER ordering of CTC, RNN-T, and AED | January 2026 Quiz 2 | 2 |
| RNN-T joiner with zeroed encoder output | January 2026 end term | 1 |
| Monotonic and uniform attention failure modes | January 2026 Quiz 2 (twice) | 1 each |
| What the RNN-T predictor conditions on | January 2026 Quiz 2 | 1 |
| True/false facts about CTC training | January 2026 Quiz 2 | 1 |
| What a blank move does on the RNN-T grid | January 2026 Quiz 2 | 1 |
| Collapsing a CTC string with a double letter | September 2022 Quiz 2 | 1 |
| Applications where CTC is used | September 2022 Quiz 2 | 1 |

## How to write the answer

**Skeleton A: CTC probability and loss by hand (5 marks).**

1. State the two-step collapse rule: merge consecutive identical symbols first, then remove all blanks.
2. List **every** length-$T$ path collapsing to the target: leading blank, middle blank, trailing blank, and each repeated target letter. (If the target has a double letter, require a blank between the copies.)
3. Write the multiplication for each path using the table entries at $t = 1, 2, \dots, T$.
4. Add all path probabilities to report $P(Y \mid X)$.
5. If asked for the loss, compute $\mathcal{L}_{\text{CTC}} = -\ln P(Y \mid X)$ (natural log).

**Skeleton B: Full Transformer ASR pipeline (10 marks).**

1. Input prep and tokenisation: 16 kHz mono WAV, normalised text, characters/BPE, plus `<blank>`, `<sos>`, `<eos>`, `<unk>`.
2. Signal to features: pre-emphasis, 25 ms frames / 10 ms hop, Hann window, STFT, power, Mel filterbank (e.g. 80 bins), log, CMVN, SpecAugment (during training).
3. Subsampling and position: two stride-2 convolutions ($4\times$ shorter sequence to cut $O(T^2)$ cost), linear projection, positional encodings.
4. Encoder and decoder: stacked Transformer encoder (MHSA + FFN + residual + LayerNorm); autoregressive decoder (masked MHSA + cross-attention + FFN + softmax).
5. Loss and training: hybrid $\lambda \mathcal{L}_{\text{CTC}} + (1 - \lambda)\mathcal{L}_{\text{att}}$ with Adam/AdamW, warmup, gradient clipping.
6. Decoding and evaluation: greedy CTC or joint CTC-attention beam search (plus optional LM shallow fusion); evaluate with $\mathrm{WER} = (S + D + I)/N$ and CER.

## Do not lose marks here

- **Wrong:** Remove blanks first, then merge repeated letters. **Right:** Merge consecutive identical symbols **first**, then remove blanks, so `l_l` stays `ll`.
- **Wrong:** Skip repeat paths (like `AAB` or `ABB`) when listing CTC alignments for `AB`. **Right:** For `AB` with $T = 3$, there are **5** valid paths (`AAB`, `ABB`, `AB_`, `A_B`, `_AB`), not 3.
- **Wrong:** Say CTC explicitly supervises or labels a single hard alignment during training. **Right:** CTC **marginalises (sums)** over every valid alignment collapsing to $Y$.
- **Wrong:** Write that the RNN-T predictor reads audio frames or previous blanks. **Right:** It reads only previously emitted **non-blank** tokens $y_1, \dots, y_u$.
- **Wrong:** Write that an RNN-T blank moves to $(t, u+1)$. **Right:** Blank moves **right** in time to $(t+1, u)$; a real token moves **up** to $(t, u+1)$.
- **Wrong:** Forget to state the end rule when counting RNN-T paths. **Right:** Corner-to-corner $(0,0) \to (T,U)$ gives $\binom{T+U}{U}$ paths; requiring a final blank to close frame $T$ leaves $\binom{T+U-1}{U}$.
- **Wrong:** Say zeroing $h_t^{\text{enc}}$ turns RNN-T into pure CTC. **Right:** Zeroing $h_t^{\text{enc}}$ leaves an **unconditional language model**; zeroing $h_u^{\text{pred}}$ leaves a CTC-like acoustic model.
- **Wrong:** Read $<$ in $\text{WER}(\text{AED}) < \text{WER}(\text{RNN-T}) < \text{WER}(\text{CTC})$ as "worse". **Right:** WER is an error rate, so **smaller is better** (typical for matched-capacity offline recognition).
- **Wrong:** Say uniform attention stops decoding mechanically. **Right:** Decoding still runs, but every step receives the same average vector, giving **poor alignment**.

## Quick recap

- End-to-end ASR maps unaligned `(audio, transcript)` pairs straight to text without hand-stamped frame labels or separate lexicons.
- CTC adds a blank token (`_`), collapses by merging adjacent repeats **then** removing blanks, and assumes conditional independence across frames.
- CTC training sums probabilities over every valid path via the forward table ($\alpha$) and minimises $-\ln P(Y \mid X)$.
- Greedy CTC decoding picks one symbol per frame and can miss the most probable transcript; prefix beam search sums paths sharing the same prefix.
- RNN-T adds a **predictor** (internal LM over past non-blank tokens) and a **joiner** combining encoder and predictor vectors on a $(t, u)$ lattice.
- On the RNN-T lattice, blank moves right $(t+1, u)$ and a non-blank token moves up $(t, u+1)$, enabling natural streaming and $U > T$.
- Attention encoder-decoders attend globally over the entire audio sequence; backward jumps break monotonic alignment and uniform weights collapse every context vector to the same average.
- Matched-capacity offline WER typically ranks $\text{AED} < \text{RNN-T} < \text{CTC}$, though streaming and noisy long-form audio can flip the order.
- Hybrid CTC-attention shares one encoder under $\lambda \mathcal{L}_{\text{CTC}} + (1 - \lambda)\mathcal{L}_{\text{att}}$ to gain both monotonic alignment and output-history context.

## Where this comes from

- Alex Graves, Santiago Fernández, Faustino Gomez, and Jürgen Schmidhuber, *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks*, ICML 2006. [PDF](https://www.cs.toronto.edu/~graves/icml_2006.pdf)
- Alex Graves, *Sequence Transduction with Recurrent Neural Networks*, 2012. [arXiv:1211.3711](https://arxiv.org/abs/1211.3711)
- William Chan, Navdeep Jaitly, Quoc V. Le, and Oriol Vinyals, *Listen, Attend and Spell*, 2015 (ICASSP 2016). [arXiv:1508.01211](https://arxiv.org/abs/1508.01211)
- Suyoun Kim, Takaaki Hori, and Shinji Watanabe, *Joint CTC-Attention based End-to-End Speech Recognition using Multi-task Learning*, 2016 (ICASSP 2017). [arXiv:1609.06773](https://arxiv.org/abs/1609.06773)
- Daniel S. Park, William Chan, Yu Zhang, Chung-Cheng Chiu, Barret Zoph, Ekin D. Cubuk, and Quoc V. Le, *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition*, 2019 (Interspeech 2019). [arXiv:1904.08779](https://arxiv.org/abs/1904.08779)
- Anmol Gulati, James Qin, Chung-Cheng Chiu, Niki Parmar, Yu Zhang, Jiahui Yu, Wei Han, Shibo Wang, Zhengdong Zhang, Yonghui Wu, and Ruoming Pang, *Conformer: Convolution-augmented Transformer for Speech Recognition*, 2020. [arXiv:2005.08100](https://arxiv.org/abs/2005.08100)
- Rohit Prabhavalkar, Takaaki Hori, Tara N. Sainath, Ralf Schlüter, and Shinji Watanabe, *End-to-End Speech Recognition: A Survey*, 2023. [arXiv:2303.03329](https://arxiv.org/abs/2303.03329)

## Key terms

- **End-to-end (E2E) ASR**: A single neural system trained directly from unaligned audio-transcript pairs without separate lexicon or alignment stages.
- **Alignment**: The mapping that links a long sequence of audio frames to a shorter sequence of text tokens.
- **CTC (Connectionist Temporal Classification)**: A training loss and decoding framework that uses a blank token and sums over all valid monotonic frame alignments.
- **Blank token**: A special "emit nothing" symbol in CTC and RNN-T that absorbs silence and separates repeated adjacent letters.
- **Collapse function**: The two-step CTC rule that merges consecutive identical symbols first and removes all blanks second.
- **Conditional independence**: The CTC assumption that each frame's output symbol does not depend on previously emitted symbols given the encoder input.
- **Forward variable**: The dynamic-programming sum of probabilities for all valid alignment prefixes reaching a given state and frame.
- **Prefix beam search**: A decoding search that keeps top collapsed prefixes and sums probabilities of paths yielding the same prefix.
- **RNN-T (RNN-Transducer)**: An end-to-end model combining an encoder, a predictor over past non-blank tokens, and a joiner on a 2D alignment lattice.
- **Predictor network**: The RNN-T branch acting as an internal language model conditioned only on previously emitted non-blank tokens.
- **Joiner network**: The RNN-T module that merges encoder and predictor vectors to score the vocabulary plus blank at node $(t, u)$.
- **RNN-T lattice**: The $(t, u)$ grid where blank moves right to $(t+1, u)$ and emitting a token moves up to $(t, u+1)$.
- **Attention-based encoder-decoder (AED)**: An architecture where an autoregressive decoder uses soft cross-attention over all encoder frames to emit tokens.
- **Monotonic alignment**: Left-to-right alignment where attention peaks move forward in audio time without jumping back.
- **Hybrid CTC-attention**: A shared-encoder model trained with a weighted sum of CTC loss and attention decoder cross-entropy loss.
- **SpecAugment**: Training-time augmentation that applies time warping, frequency masking, and time masking directly to log-Mel spectrograms.
- **Convolutional subsampling**: Early strided convolution layers that shorten the frame sequence before self-attention to reduce quadratic cost.
- **Shallow fusion**: Combining an end-to-end ASR model with an external language model by adding weighted log-probabilities during beam search.

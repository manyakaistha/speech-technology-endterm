After the last lesson on self-supervised speech encoders, you can turn raw audio into continuous vectors every 20 ms using little labelled data. Two problems stay open: continuous vectors take too many bits to transmit or store, and text language models read and write discrete symbols rather than floats. Here you learn how classic codecs, neural audio codecs, and discrete speech tokens compress sound into integers, and how those tokens or continuous vectors connect speech to large language models.

:::pre Before you start
- Bits per second, sampling rate, and digital samples from [Sound as numbers](learn-signal.html).
- Source, filter, pitch, and vocal tract formants from [How people make and hear speech](learn-speech.html).
- k-means clustering, centroids, and Euclidean distance from [K-means, Gaussians and GMMs](learn-gmm.html).
- Self-supervised encoders such as HuBERT that produce one vector per 20 ms frame from [Learning from unlabelled audio](learn-ssl.html).
- Logarithms base 2 as a count of bits, and vector norms, from [Maths you need first](learn-foundations.html).
:::

## Why raw audio is too heavy, and why text is too thin

Record one second of mono speech at 16,000 samples per second with 16-bit samples. That raw waveform costs $16{,}000 \times 16 = 256{,}000$ bps (256 kbps). At 24,000 Hz, raw 16-bit audio costs $24{,}000 \times 16 = 384$ kbps. A ten-second clip is already 480 KB with no structure exposed.

Transcribing speech to plain text shrinks ten seconds of audio to roughly 100 bytes. The problem is that plain text keeps only **linguistic content**: literal words, grammar, and language. It drops **paralinguistic and acoustic information**:

- **Speaker identity**: timbre, age, and vocal traits.
- **Emotion and attitude**: angry, happy, nervous, or sarcastic tone.
- **Prosody**: pitch contour, stress, rhythm, rate, and pauses.
- **Acoustic scene**: background noise, echo, or non-speech sounds.

Cascaded pipelines (ASR into a text LLM into TTS) hit this wall. Punctuation cannot tell a model that someone whispered or used sarcasm. A **speech codec** sits in between: it compresses audio into few discrete symbols while keeping enough acoustic detail to rebuild speech.

| Representation | Typical rate | Words? | Speaker & emotion? |
| --- | --- | --- | --- |
| Raw 16 kHz, 16-bit PCM | 256 kbps | Yes | Yes |
| Neural codec (EnCodec) | 1.5 to 12 kbps | Yes | Yes |
| Classic codec (CELP family) | ~4.8 kbps | Yes | Partial |
| Semantic tokens (50 Hz, $K=1024$) | 0.5 kbps | Yes | Mostly lost |
| Plain text (rough speech rate) | ~0.1 kbps | Yes | No |

:::check A system runs ASR, feeds the transcript to a text LLM, and reads the reply with TTS. Why can the LLM not react to sarcasm?
ASR drops paralinguistic cues such as pitch contour, stress, timing, and voice quality. Only literal words and grammar survive, leaving no signal that marks sarcasm.
:::

{{pyq:J26_14}}

## Classic speech coding with source, filter, and CELP

Before neural networks existed, engineers already compressed phone calls down to a few kilobits per second. They used the **source-filter model** from [How people make and hear speech](learn-speech.html): human speech behaves like a raw sound source (vocal fold buzz for voiced sounds, air hiss for unvoiced sounds) shaped by a resonant filter (the throat, mouth, and nose).

Sending the raw samples wastes bits because neighbouring speech samples are tightly correlated. **Linear Predictive Coding (LPC)** exploits that smoothness. It predicts the current sample $x[n]$ as a weighted sum of the $p$ previous samples:

$$\hat{x}[n] = \sum_{i=1}^{p} a_i x[n-i]$$

Here $x[n]$ is sample $n$, $\hat{x}[n]$ is its prediction, and $a_1, \dots, a_p$ are **LPC filter coefficients** capturing the vocal tract shape (formants) for that short frame. The leftover difference is the **residual** (excitation):

$$r[n] = x[n] - \hat{x}[n]$$

At the receiver, $x[n] = \hat{x}[n] + r[n]$ rebuilds the frame. Try a 2-tap example with $x = [1.0, 2.0, 1.5, 0.8, 0.3, 0.0]$ and weights $a_1 = 0.8$, $a_2 = -0.2$:
- $n=2$: $\hat{x}[2] = 0.8(2.0) - 0.2(1.0) = 1.40$, so $r[2] = 1.5 - 1.40 = +0.10$.
- $n=3$: $\hat{x}[3] = 0.8(1.5) - 0.2(2.0) = 0.80$, so $r[3] = 0.8 - 0.80 = 0.00$.
- $n=4$: $\hat{x}[4] = 0.8(0.8) - 0.2(1.5) = 0.34$, so $r[4] = 0.3 - 0.34 = -0.04$.
- $n=5$: $\hat{x}[5] = 0.8(0.3) - 0.2(0.8) = 0.08$, so $r[5] = 0.0 - 0.08 = -0.08$.

The residual is small because the smooth vocal tract envelope is factored out. Still, sending every residual sample costs too many bits. **CELP (Code-Excited Linear Prediction)** avoids that. First, a **pitch predictor** (adaptive codebook) removes repeating pitch cycles in voiced speech. For the noisy leftover excitation, both sides share a fixed **excitation codebook** of pre-defined waveforms. For each subframe, the encoder searches candidate waveforms:

1. Scale the candidate by a **gain** $g$.
2. Run it through the pitch and LPC synthesis filters.
3. Subtract that output from the original speech frame and apply **perceptual weighting** so errors masked by loud formants count less.
4. Keep the candidate with the smallest weighted error.

Running the decoder's filter inside the encoder loop is called **analysis-by-synthesis**. CELP sends only four items: LPC coefficients (vocal tract shape), pitch parameters, gain $g$, and the **codebook index** of the winning excitation waveform.

<figure><svg viewBox="0 0 700 250" role="img" aria-label="CELP analysis-by-synthesis encoder choosing an excitation codebook index">
  <defs>
    <marker id="codecs-arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/>
    </marker>
    <marker id="codecs-arr1-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/>
    </marker>
  </defs>
  <rect x="20" y="34" width="142" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="91" y="59" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Fixed excitation</text>
  <text x="91" y="79" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">codebook</text>
  <rect x="200" y="34" width="84" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="242" y="68" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Gain g</text>
  <rect x="322" y="34" width="154" height="58" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5"/>
  <text x="399" y="59" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Pitch + LPC</text>
  <text x="399" y="79" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">synthesis filter</text>
  <circle cx="526" cy="63" r="18" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="526" y="69" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="18">-</text>
  <text x="498" y="47" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="16">-</text>
  <text x="556" y="47" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="16">+</text>
  <text x="634" y="60" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Original</text>
  <text x="634" y="80" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">speech frame</text>
  <line x1="162" y1="63" x2="196" y2="63" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr1)"/>
  <line x1="284" y1="63" x2="318" y2="63" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr1)"/>
  <line x1="476" y1="63" x2="504" y2="63" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr1)"/>
  <line x1="590" y1="63" x2="548" y2="63" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr1)"/>
  <rect x="436" y="130" width="180" height="54" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="526" y="153" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Perceptual weighting</text>
  <text x="526" y="173" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">&amp; error size</text>
  <line x1="526" y1="81" x2="526" y2="126" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr1)"/>
  <rect x="190" y="130" width="194" height="54" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5"/>
  <text x="287" y="153" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">Pick smallest error</text>
  <text x="287" y="173" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">index, g, pitch, LPC</text>
  <line x1="436" y1="157" x2="388" y2="157" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr1)"/>
  <path d="M 190 157 L 91 157 L 91 96" fill="none" stroke="#c4b2ff" stroke-width="1.8" stroke-dasharray="5 4" marker-end="url(#codecs-arr1-hi)"/>
  <text x="136" y="148" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">try next</text>
  <line x1="287" y1="184" x2="287" y2="218" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#codecs-arr1-hi)"/>
  <text x="287" y="238" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Send compressed packet (not raw residual)</text>
</svg><figcaption>CELP tests each fixed excitation waveform through the synthesis filter, weights the error to match human hearing, and transmits only the winning index alongside the gain, pitch, and LPC filter coefficients.</figcaption></figure>

:::check In CELP, why does the encoder pass each candidate excitation through the synthesis filter instead of picking the waveform closest to the raw residual?
Human hearing masks errors differently across frequencies. Comparing the synthesized output against the target speech lets the perceptual weighting filter hide error under loud formant peaks, producing better perceived sound quality than minimizing raw residual error alone.
:::

{{pyq:J26_9}}

## Vector quantisation: replacing a vector with a table entry

CELP sends one integer index to stand for a whole excitation waveform. That idea, replacing a continuous vector with the closest entry from a stored list, is **vector quantisation (VQ)**, which you first met as codebooks in [K-means, Gaussians and GMMs](learn-gmm.html). Modern neural codecs apply VQ to continuous feature vectors produced by a neural encoder.

Suppose you have a continuous latent vector $z \in \mathbb{R}^D$ and a **codebook** (lookup table) containing $K$ representative vectors, called **codewords** or centroids: $C = \{c_1, c_2, \dots, c_K\}$, where every $c_k \in \mathbb{R}^D$.

To quantise $z$, find the index $k^*$ whose codeword is closest in **Euclidean distance**:

$$k^* = \arg\min_{k \in \{1,\dots,K\}} \|z - c_k\|_2 = \arg\min_{k \in \{1,\dots,K\}} \sum_{d=1}^{D} (z_d - c_{k,d})^2$$

Notice why you can drop the square root during the comparison. Because all distances are non-negative, the smallest squared distance always belongs to the same codeword as the smallest Euclidean distance, saving arithmetic on paper.

Once you pick $k^*$:
- The **token** you transmit or store is the integer index $k^*$, which takes $\log_2 K$ bits.
- The **quantised output** (what the decoder gets back when it looks up $k^*$) is the winning codeword itself: $z_q = c_{k^*}$.
- The leftover difference is the **quantisation residual** (error vector): $r = z - z_q$.

Work a 2-D example with $z = [2.4, 1.1]$ and codebook $c_1 = [0.0, 0.0]$, $c_2 = [2.0, 1.0]$, $c_3 = [3.0, 2.0]$:

- To $c_1$: $(2.4 - 0.0)^2 + (1.1 - 0.0)^2 = 5.76 + 1.21 = 6.97$ (norm $\approx 2.6401$).
- To $c_2$: $(2.4 - 2.0)^2 + (1.1 - 1.0)^2 = 0.16 + 0.01 = 0.17$ (norm $\approx 0.4123$).
- To $c_3$: $(2.4 - 3.0)^2 + (1.1 - 2.0)^2 = 0.36 + 0.81 = 1.17$ (norm $\approx 1.0817$).

The closest codeword is $c_2 = [2.0, 1.0]$ ($k^* = 2$). The quantised output is $z_q = [2.0, 1.0]$, and the residual error is $r = [2.4, 1.1] - [2.0, 1.0] = [0.4, 0.1]$.

Here is the same calculation in Python:

```python
z = [2.4, 1.1]
codebook = [[0.0, 0.0], [2.0, 1.0], [3.0, 2.0]]
sq = [sum((a - b) ** 2 for a, b in zip(z, c)) for c in codebook]
best = sq.index(min(sq))
print("sq dists:", [round(d, 2) for d in sq])
print("best index (1-based):", best + 1, "quantized:", codebook[best])
print("residual:", [round(a - b, 2) for a, b in zip(z, codebook[best])])
```

Running it prints:

```text
sq dists: [6.97, 0.17, 1.17]
best index (1-based): 2 quantized: [2.0, 1.0]
residual: [0.4, 0.1]
```

:::extra Codebook collapse
During neural training, some codebook entries can fall far from all encoder outputs and never get selected, leaving parts of the table unused (**codebook collapse**). Real codecs such as EnCodec prevent this by updating active codewords with an exponential moving average (decay 0.99) and replacing dead entries with vectors sampled from the current batch.
:::

:::check A student finds the winning codeword is $c_2 = [2.0, 1.0]$ for $z = [2.4, 1.1]$, and writes the quantised output as $[0.4, 0.1]$. What mistake did they make?
They wrote the residual error $z - z_q = [0.4, 0.1]$ instead of the quantised output. The quantised output is always the winning codebook vector itself, $z_q = c_2 = [2.0, 1.0]$.
:::

{{pyq:J26_18}}

## Residual vector quantisation: stacking small tables

A single flat codebook works for tiny toy vectors, yet it fails badly on rich audio. Suppose one frame of 24 kHz speech at 75 frames per second is given an 80-bit budget (that is $75 \times 80 = 6{,}000$ bps, or 6 kbps). A single flat VQ codebook holding 80 bits per frame would need:

$$2^{80} \approx 1.21 \times 10^{24} \text{ codewords}$$

You could not store that table on every hard drive on Earth, let alone search it every 13 milliseconds.

**Residual Vector Quantisation (RVQ)** solves this table explosion by splitting one impossible quantiser into $N$ small sequential stages (layers), each with its own codebook of size $K$. Stage 1 makes a coarse guess for $z$ and computes the leftover error (residual). Stage 2 quantises that residual to patch the biggest remaining mistake. Each later stage quantises whatever error the previous stage left behind.

Step by step, starting with $r_0 = z$:
1. For stage $n = 1, 2, \dots, N$, pick the closest codeword in codebook $n$ to the current residual:
   $$i_n = \arg\min_{k \in \{1,\dots,K\}} \|r_{n-1} - c^{(n)}_k\|_2^2$$
2. Subtract that codeword to form the next residual:
   $$r_n = r_{n-1} - c^{(n)}_{i_n}$$
3. Transmit the $N$ integer indices $(i_1, i_2, \dots, i_N)$. Every input vector therefore produces **$N$ codewords**, one from each RVQ layer.
4. At the decoder, add the $N$ chosen codewords back together to rebuild the vector:
   $$\hat{z} = \sum_{n=1}^{N} c^{(n)}_{i_n}$$

Now compare the size. With $N$ stages of $K$ codewords each:
- The encoder stores and searches only **$K \times N$** codewords in total.
- Because any of the $K$ choices in stage 1 can combine with any of the $K$ choices in stage 2 and so on, the sums can represent **$K^N$** distinct combinations (carrying $N \log_2 K$ bits per frame).

For the 6 kbps example above, set $N = 8$ and $K = 1024$:
- RVQ stores only $1024 \times 8 = 8{,}192$ vectors and searches 1024 entries eight times.
- Each frame carries $8 \times \log_2(1024) = 8 \times 10 = 80$ bits, matching $K^N = 1024^8 = 2^{80}$ combinations.

:::note A subtle accuracy point
Do not mistake equal combination count for equal distortion. An unconstrained flat codebook with $K^N$ freely placed vectors is always at least as accurate as greedy $N$-stage RVQ with $K \times N$ vectors, because RVQ restricts its reconstructed points to sums of stage codewords picked one stage at a time. RVQ wins on exponential savings in memory and search cost.
:::

Work a 2-stage RVQ example. Take $z = [2.2, 1.6]$ and two codebooks of size $K = 3$:
- Stage 1: $c^{(1)}_1 = [0.0, 0.0]$, $c^{(1)}_2 = [2.0, 2.0]$, $c^{(1)}_3 = [4.0, 0.0]$.
- Stage 2: $c^{(2)}_1 = [0.4, -0.4]$, $c^{(2)}_2 = [-0.4, 0.4]$, $c^{(2)}_3 = [0.0, 0.0]$.

**Stage 1** ($r_0 = [2.2, 1.6]$): squared distances are $7.40$ to $c^{(1)}_1$, $0.20$ to $c^{(1)}_2$, and $5.80$ to $c^{(1)}_3$. Winner: $c^{(1)}_2 = [2.0, 2.0]$ ($i_1 = 2$). Residual: $r_1 = [2.2, 1.6] - [2.0, 2.0] = [0.2, -0.4]$.

**Stage 2** ($r_1 = [0.2, -0.4]$): squared distances are $(-0.2)^2 + 0^2 = 0.04$ to $c^{(2)}_1$, $(0.6)^2 + (-0.8)^2 = 1.00$ to $c^{(2)}_2$, and $0.20$ to $c^{(2)}_3$. Winner: $c^{(2)}_1 = [0.4, -0.4]$ ($i_2 = 1$). Residual: $r_2 = [-0.2, 0.0]$.

Squared error drops from $0.20$ to $0.04$ (80% lower). The decoder receives $(2, 1)$ and sums $\hat{z} = [2.0, 2.0] + [0.4, -0.4] = [2.4, 1.6]$. Only $3 \times 2 = 6$ stored rows represent $3^2 = 9$ outputs.

<figure><svg viewBox="0 0 700 250" role="img" aria-label="Two-stage Residual Vector Quantisation subtracting residuals and summing chosen codewords">
  <defs>
    <marker id="codecs-arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/>
    </marker>
    <marker id="codecs-arr2-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/>
    </marker>
    <marker id="codecs-arr2-cy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7fd6e0"/>
    </marker>
  </defs>
  <text x="36" y="69" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16">z</text>
  <line x1="50" y1="64" x2="96" y2="64" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr2)"/>
  <rect x="100" y="34" width="128" height="60" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5"/>
  <text x="164" y="59" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">Stage 1 VQ</text>
  <text x="164" y="80" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">K codes</text>
  <circle cx="290" cy="64" r="18" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="290" y="70" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="18">-</text>
  <path d="M 74 64 L 74 16 L 290 16 L 290 42" fill="none" stroke="#9691a5" stroke-width="1.6" marker-end="url(#codecs-arr2)"/>
  <line x1="228" y1="64" x2="268" y2="64" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr2)"/>
  <text x="248" y="53" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">c1</text>
  <line x1="308" y1="64" x2="394" y2="64" stroke="#7fd6e0" stroke-width="1.8" marker-end="url(#codecs-arr2-cy)"/>
  <text x="351" y="88" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">r1 = z - c1</text>
  <rect x="398" y="34" width="128" height="60" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5"/>
  <text x="462" y="59" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">Stage 2 VQ</text>
  <text x="462" y="80" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">K codes</text>
  <circle cx="588" cy="64" r="18" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="588" y="70" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="18">-</text>
  <path d="M 358 64 L 358 16 L 588 16 L 588 42" fill="none" stroke="#7fd6e0" stroke-width="1.6" marker-end="url(#codecs-arr2-cy)"/>
  <line x1="526" y1="64" x2="566" y2="64" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr2)"/>
  <text x="546" y="53" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">c2</text>
  <line x1="606" y1="64" x2="648" y2="64" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr2)"/>
  <text x="670" y="69" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">r2</text>
  <line x1="164" y1="94" x2="164" y2="162" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#codecs-arr2-hi)"/>
  <text x="180" y="132" fill="#c4b2ff" font-family="inherit" font-size="15">id 1</text>
  <line x1="462" y1="94" x2="462" y2="162" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#codecs-arr2-hi)"/>
  <text x="478" y="132" fill="#c4b2ff" font-family="inherit" font-size="15">id 2</text>
  <rect x="120" y="166" width="388" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="314" y="191" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Reconstruct on decoder: sum chosen vectors</text>
  <text x="314" y="213" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">z&#x0302; = c1 + c2  (2 tokens sent, K&#x00B2; combos from 2K rows)</text>
</svg><figcaption>Two-stage RVQ passes only the leftover residual into the next codebook. The decoder adds the selected codewords together to rebuild an approximation of z.</figcaption></figure>

Try the pre-loaded three-stage vector `[2.6, 1.3]` below (note that the widget numbers codes starting at 0 rather than 1), and watch the squared error shrink after each stage as the residual shrinks toward zero. Then change the vector to `[2.2, 1.6]` with codebooks `0, 0; 2, 2; 4, 0 / 0.4, -0.4; -0.4, 0.4; 0, 0` to verify our paper calculation.

{{widget:rvq}}

:::check An RVQ module has $N = 6$ layers, and each layer holds a codebook of $K = 256$ vectors. How many codewords are emitted per input vector, how many vectors are stored in total, and how many combinations can they represent?
It emits $6$ codewords per input vector (one per layer). It stores $6 \times 256 = 1{,}536$ vectors in total, and their sums can represent $256^6$ combinations (carrying $6 \times \log_2 256 = 48$ bits per vector).
:::

{{pyq:J26_6}}

{{pyq:J26_10}}

## Neural audio codecs: SoundStream and EnCodec

Traditional codecs like CELP rely on hand-crafted assumptions about speech: one vocal tract filter, one pitch predictor, one noise codebook. That works well for human voices, but struggles on music, room echo, or overlapping sounds. **Neural audio codecs** replace those hand-built modules with three learned parts trained end to end:

1. **Encoder**: a stack of strided 1-D convolutions (from [CNNs for speech](learn-cnn.html)) that downsamples a raw waveform into a sequence of continuous latent vectors at a much lower frame rate.
2. **RVQ bottleneck**: turns each latent vector into $N_q$ discrete integer tokens. Because picking the nearest codeword (`argmin`) has zero gradient almost everywhere, training uses the **straight-through estimator**: during backpropagation, gradients skip past the discrete lookup and copy straight into the encoder.
3. **Decoder**: a mirror-image stack of transposed convolutions that turns the summed codewords back into a waveform.

Two landmark systems define this blueprint:

- **SoundStream** (Zeghidour et al., 2021): built for 24 kHz mono audio using strided convolutions with strides $(2, 4, 5, 8)$. Their product is $2 \times 4 \times 5 \times 8 = 320$, so the encoder outputs $24{,}000 / 320 = 75$ latent frames per second. Training uses **structured quantiser dropout** (randomly stopping at a different number of RVQ layers for each batch) so a single model operates cleanly from 3 to 18 kbps. At 6 kbps, each frame gets $6000 / 75 = 80$ bits; with $N_q = 8$ quantisers, each codebook has $K = 2^{80/8} = 1024$ entries.
- **EnCodec** (Défossez et al., 2022): also uses a $320\times$ strided streaming autoencoder producing 75 frames per second on 24 kHz mono audio (and 150 frames per second on 48 kHz stereo audio). Codebooks hold $K = 1024$ entries (10 bits each), with up to 32 codebooks at 24 kHz (supporting 1.5, 3, 6, 12, and 24 kbps) and up to 16 codebooks at 48 kHz (6, 12, and 24 kbps). It simplifies adversarial training with a single multi-scale spectrogram discriminator and stabilises multi-loss gradients with a gradient loss balancer.

| Feature | SoundStream (2021) | EnCodec (2022) |
| --- | --- | --- |
| Sample rate (mono) | 24 kHz | 24 kHz (also 48 kHz stereo) |
| Frame rate (24 kHz) | 75 Hz (stride 320) | 75 Hz (stride 320) |
| Quantiser | RVQ with layer dropout | RVQ with EMA (0.99) + dead-code reset |
| Codebook size ($K$) | 1024 (at 6 kbps, $N_q=8$) | 1024 (10 bits per token) |
| Target bitrates (24 kHz) | 3 to 18 kbps | 1.5, 3, 6, 12, 24 kbps |

Notice what makes RVQ so useful for streaming and variable bitrates: early layers carry coarse acoustic structure (rough pitch, vowels, energy), while later layers fill in fine texture. Dropping the last few layers gracefully lowers the bitrate without breaking the decoder.

## Counting tokens, bits, and decoding schedules

A neural audio codec turns a clip of duration $D$ seconds into a **2-D grid of discrete tokens**: $T$ time frames along one axis and $N_q$ RVQ codebook layers along the other. Every exam question about token counts or bitrates comes from four short formulas:

- Number of time frames: $T = f_r \times D$, where $f_r$ is the frame rate in frames per second (Hz).
- Flattened token count (all layers placed in one 1-D sequence): $L = T \times N_q$.
- Bits per token (fixed-length code): $b = \log_2 K$, where $K$ is the codebook size of each layer.
- Bitrate in bits per second: $R = f_r \times N_q \times \log_2 K$.

Compute all four for a 4-second clip at 75 Hz with $N_q = 8$ RVQ codebooks of size $K = 1024$:
- Frames: $T = 75 \times 4 = 300$.
- Flattened length: $L = 300 \times 8 = 2{,}400$ tokens.
- Bits per token: $b = \log_2 1024 = 10$ bits.
- Bitrate: $R = 75 \times 8 \times 10 = 6{,}000$ bps (6 kbps).

To **generate** that grid autoregressively, models use three schedules (compared in MusicGen, Copet et al., 2023):

1. **Flattened**: predict every layer of frame 1, then frame 2, and so on. Each layer sees all earlier layers of its frame, at a cost of **$T \times N_q$** steps.
2. **Parallel**: emit all $N_q$ layers for frame $t$ together in **$T$** steps. Fast, but layer 2 cannot see layer 1 of the same frame.
3. **Delayed interleaving**: shift layer $n$ by $n - 1$ steps relative to layer 1. Total steps are only **$T + N_q - 1$**, and layer 2 at frame $t$ sees layer 1 at frame $t$.

For $T = 300$, $N_q = 8$: flattened takes 2,400 steps, parallel takes 300, and delayed takes $300 + 8 - 1 = 307$.

<figure><svg viewBox="0 0 700 265" role="img" aria-label="Flattened, parallel, and delayed token schedules for 4 frames and 3 codebooks">
  <text x="20" y="28" fill="#eeedf3" font-family="inherit" font-size="15">Flattened (12 steps: T &#x00D7; N)</text>
  <g transform="translate(20,40)">
    <rect x="0" y="0" width="52" height="32" rx="4" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/>
    <text x="26" y="21" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">t1,1</text>
    <rect x="55" y="0" width="52" height="32" rx="4" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/>
    <text x="81" y="21" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">t1,2</text>
    <rect x="110" y="0" width="52" height="32" rx="4" fill="#24222e" stroke="#9691a5" stroke-width="1.4"/>
    <text x="136" y="21" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">t1,3</text>
    <rect x="165" y="0" width="52" height="32" rx="4" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/>
    <text x="191" y="21" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">t2,1</text>
    <rect x="220" y="0" width="52" height="32" rx="4" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/>
    <text x="246" y="21" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">t2,2</text>
    <rect x="275" y="0" width="52" height="32" rx="4" fill="#24222e" stroke="#9691a5" stroke-width="1.4"/>
    <text x="301" y="21" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">t2,3</text>
    <rect x="330" y="0" width="52" height="32" rx="4" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/>
    <text x="356" y="21" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">t3,1</text>
    <rect x="385" y="0" width="52" height="32" rx="4" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/>
    <text x="411" y="21" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">t3,2</text>
    <rect x="440" y="0" width="52" height="32" rx="4" fill="#24222e" stroke="#9691a5" stroke-width="1.4"/>
    <text x="466" y="21" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">t3,3</text>
    <rect x="495" y="0" width="52" height="32" rx="4" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/>
    <text x="521" y="21" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">t4,1</text>
    <rect x="550" y="0" width="52" height="32" rx="4" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/>
    <text x="576" y="21" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">t4,2</text>
    <rect x="605" y="0" width="52" height="32" rx="4" fill="#24222e" stroke="#9691a5" stroke-width="1.4"/>
    <text x="631" y="21" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">t4,3</text>
  </g>
  <text x="20" y="106" fill="#eeedf3" font-family="inherit" font-size="15">Parallel (4 steps: T)</text>
  <g transform="translate(20,118)">
    <text x="0" y="22" fill="#bebaca" font-family="inherit" font-size="15">L1</text>
    <text x="0" y="56" fill="#bebaca" font-family="inherit" font-size="15">L2</text>
    <text x="0" y="90" fill="#bebaca" font-family="inherit" font-size="15">L3</text>
    <rect x="30" y="2" width="50" height="28" rx="4" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/><text x="55" y="22" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">t1</text>
    <rect x="86" y="2" width="50" height="28" rx="4" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/><text x="111" y="22" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">t2</text>
    <rect x="142" y="2" width="50" height="28" rx="4" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/><text x="167" y="22" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">t3</text>
    <rect x="198" y="2" width="50" height="28" rx="4" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/><text x="223" y="22" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">t4</text>
    <rect x="30" y="36" width="50" height="28" rx="4" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/><text x="55" y="56" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">t1</text>
    <rect x="86" y="36" width="50" height="28" rx="4" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/><text x="111" y="56" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">t2</text>
    <rect x="142" y="36" width="50" height="28" rx="4" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/><text x="167" y="56" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">t3</text>
    <rect x="198" y="36" width="50" height="28" rx="4" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/><text x="223" y="56" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">t4</text>
    <rect x="30" y="70" width="50" height="28" rx="4" fill="#24222e" stroke="#9691a5" stroke-width="1.4"/><text x="55" y="90" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">t1</text>
    <rect x="86" y="70" width="50" height="28" rx="4" fill="#24222e" stroke="#9691a5" stroke-width="1.4"/><text x="111" y="90" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">t2</text>
    <rect x="142" y="70" width="50" height="28" rx="4" fill="#24222e" stroke="#9691a5" stroke-width="1.4"/><text x="167" y="90" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">t3</text>
    <rect x="198" y="70" width="50" height="28" rx="4" fill="#24222e" stroke="#9691a5" stroke-width="1.4"/><text x="223" y="90" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">t4</text>
    <text x="139" y="122" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">steps 1 to 4</text>
  </g>
  <text x="320" y="106" fill="#eeedf3" font-family="inherit" font-size="15">Delayed (6 steps: T + N - 1)</text>
  <g transform="translate(320,118)">
    <rect x="0" y="2" width="50" height="28" rx="4" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/><text x="25" y="22" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">t1</text>
    <rect x="56" y="2" width="50" height="28" rx="4" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/><text x="81" y="22" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">t2</text>
    <rect x="112" y="2" width="50" height="28" rx="4" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/><text x="137" y="22" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">t3</text>
    <rect x="168" y="2" width="50" height="28" rx="4" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/><text x="193" y="22" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">t4</text>
    <rect x="56" y="36" width="50" height="28" rx="4" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/><text x="81" y="56" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">t1</text>
    <rect x="112" y="36" width="50" height="28" rx="4" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/><text x="137" y="56" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">t2</text>
    <rect x="168" y="36" width="50" height="28" rx="4" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/><text x="193" y="56" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">t3</text>
    <rect x="224" y="36" width="50" height="28" rx="4" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/><text x="249" y="56" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">t4</text>
    <rect x="112" y="70" width="50" height="28" rx="4" fill="#24222e" stroke="#9691a5" stroke-width="1.4"/><text x="137" y="90" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">t1</text>
    <rect x="168" y="70" width="50" height="28" rx="4" fill="#24222e" stroke="#9691a5" stroke-width="1.4"/><text x="193" y="90" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">t2</text>
    <rect x="224" y="70" width="50" height="28" rx="4" fill="#24222e" stroke="#9691a5" stroke-width="1.4"/><text x="249" y="90" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">t3</text>
    <rect x="280" y="70" width="50" height="28" rx="4" fill="#24222e" stroke="#9691a5" stroke-width="1.4"/><text x="305" y="90" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">t4</text>
    <text x="165" y="122" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">steps 1 to 6 (L2 sees L1 at same t)</text>
  </g>
</svg><figcaption>For 4 frames and 3 RVQ layers (L1, L2, L3), flattening creates 12 steps while delaying each layer by one step needs only 6 steps and still conditions finer layers on coarser ones from the same frame.</figcaption></figure>

Adjust clip length, frame rate, codebook count, and codebook size below. Double codebook size from 1024 to 2048: the flattened token count stays unchanged, while each token costs 1 extra bit (raising the bitrate by 400 bps at 50 Hz and 8 codebooks).

{{widget:tokens}}

:::check A 3-second clip is encoded at 50 Hz with 8 RVQ codebooks of size $K = 512$. What is the flattened token count, the bitrate in kbps, and the number of steps under delayed interleaving?
Frames: $T = 50 \times 3 = 150$. Flattened tokens: $L = 150 \times 8 = 1{,}200$. Bits per token: $\log_2 512 = 9$ bits. Bitrate: $50 \times 8 \times 9 = 3{,}600$ bps $= 3.6$ kbps. Delayed steps: $150 + 8 - 1 = 157$.
:::

{{pyq:J26_7}}

## Semantic tokens: k-means over SSL features

Neural codec tokens are **acoustic tokens**: they are trained to rebuild the exact waveform, so they keep speaker timbre, pitch, and background noise. That is great for audio generation, yet messy when you only want to model what words were spoken.

**Semantic tokens** (also called phonetic units) take a different path. Start with a pre-trained self-supervised encoder such as HuBERT (Hsu et al., 2021), which downsamples 16 kHz audio by $320\times$ to emit one vector every 20 ms (50 Hz). Run **k-means clustering** (from [K-means, Gaussians and GMMs](learn-gmm.html)) offline over those intermediate layer vectors, using $K$ clusters. Each frame is replaced by its nearest cluster ID in $\{1, \dots, K\}$.

Two design choices dominate semantic tokenisation:

### Choosing the vocabulary size $K$

Setting $K$ trades phonetic detail against compactness and modelling ease:
- **Very small $K$** (for example, $K = 32$): rough quantisation merges distinct phonemes, accents, or short consonant transitions into the same cluster. Acoustic reconstruction gets blurry, yet sequences are easy for a language model to learn with a small softmax output layer.
- **Very large $K$** (for example, $K = 2000$): fine-grained clusters separate subtle phonetic variants and allophones. Past a point, extra clusters start capturing non-phonetic factors such as speaker identity, pitch, or channel noise, and many cluster IDs appear rarely.

Watch how the **bitrate** changes with $K$ at a fixed 50 Hz frame rate (before removing repeats):
- At $K = 32$: $\log_2 32 = 5.000$ bits per token $\implies 50 \times 5 = 250$ bps.
- At $K = 1024$: $\log_2 1024 = 10.000$ bits per token $\implies 50 \times 10 = 500$ bps.

Multiplying the vocabulary size by **32** only **doubles** the bitrate, because bit count grows **logarithmically** as $\log_2 K$, not linearly with $K$.

### Deduplicating repeated frames

Spoken sounds last far longer than a single 20 ms snapshot. A typical vowel lasts 70 to 100 ms (or even longer), spanning 4 to 5 consecutive frames that often land in the exact same k-means cluster. **Deduplication** (run-length collapsing) replaces adjacent identical token IDs with a single copy.

For example, take this 12-frame sequence (240 ms of speech):

```text
raw (12 tokens):   [8, 8, 8, 8, 21, 21, 3, 3, 3, 3, 3, 14]
dedup (4 tokens):  [8, 21, 3, 14]
```

Deduplication shrinks the sequence from 12 tokens down to 4, saving context length in the language model and making tokens behave more like phonetic segments. Small $K$ produces more adjacent ties, so deduplication shrinks sequences more aggressively for small $K$ than for large $K$.

There is a catch: deduplication **throws away raw duration**. In the collapsed stream `[8, 21, 3, 14]`, you can no longer tell that cluster `3` lasted 100 ms while cluster `21` lasted 40 ms. Any system that synthesises speech back from deduplicated units needs a separate duration predictor or unit-to-speech vocoder to restore timing.

:::check Doubling $K$ from 100 to 200 adds how many extra bits per frame? Does the bitrate double?
No, it does not double. It adds exactly $\log_2(200) - \log_2(100) = \log_2(2) = 1$ extra bit per frame (at 50 Hz, only +50 bps). Bitrate grows logarithmically with $K$.
:::

{{pyq:J26_17}}

{{pyq:J26_5}}

## Connecting speech to language models: SpeechGPT and SLAM-ASR

A pre-trained text LLM only understands vectors that sit inside its own text embedding table. **Modality alignment** is the process of bridging speech into that space so the LLM can listen, reason, and respond. Two influential designs show the two main strategies: *discrete units inside a shared vocabulary* versus *continuous features through a small projector*.

### SpeechGPT: discrete tokens and a shared vocabulary

**SpeechGPT** (Zhang et al., 2023) turns speech into text-like symbols so one Transformer handles both speech and text intrinsically, with no separate ASR or TTS front end needed for reasoning:

1. **Discretisation**: a frozen **mHuBERT** encoder (`mhubert_base_vp_en_es_fr_it3.pt`) converts speech into discrete units via k-means clustering, then removes adjacent duplicates (deduplication).
2. **Vocabulary expansion**: the $K$ new speech unit tokens are added directly to the vocabulary of the backbone LLM (**LLaMA-13B**), giving a unified vocabulary $V'' = V \cup V'$ and a randomly initialised expanded embedding matrix.
3. **Three-stage alignment training**:
   - *Stage 1 (Modality-adaptation pre-training)*: next-token prediction on unlabelled discrete speech units so the LLM learns the syntax and patterns of speech units.
   - *Stage 2 (Cross-modal instruction fine-tuning)*: supervised training on paired speech-text tasks (mixed with text instruction data) to link speech tokens with text tokens.
   - *Stage 3 (Chain-of-Modality instruction fine-tuning)*: LoRA fine-tuning on multi-step dialogues where the model takes speech in, generates a text thought and text answer, and then emits discrete speech tokens out.
4. **Speech output**: a multi-speaker unit **HiFi-GAN vocoder** converts the LLM's output speech units back into an audio waveform.

### SLAM-ASR: continuous features and a trainable projector

**SLAM-ASR** (Ma et al., 2024) takes the opposite route when the goal is speech-to-text transcription (ASR) rather than speech output:

1. **Frozen speech encoder**: an off-the-shelf encoder emits continuous 50 Hz frame vectors (in the paper's best LibriSpeech setup, **HuBERT X-Large** fine-tuned on LibriSpeech 960h, 964.32M parameters, hidden size 1280). No k-means clustering runs.
2. **Frame stacking (downsampling)**: every $k = 5$ consecutive frames are concatenated along the feature axis, shrinking 50 Hz down to **10 Hz** (so 10 seconds becomes 100 vectors of dimension $5 \times 1280 = 6400$).
3. **Trainable projector**: a compact adapter maps those stacked speech vectors into the LLM's input embedding dimension (4096 for Vicuna-7B-v1.5). Note one detail from the paper: the abstract calls it a "linear projector", while the method section specifies two linear layers with one ReLU hidden layer of size 2048 (`Linear(ReLU(Linear(Z_S)))`, totaling 21.50M trainable parameters).
4. **Frozen LLM fusion**: the projected speech embeddings are concatenated with embedded text prompt tokens (such as "Transcribe speech to text.") and passed into a **frozen Vicuna-7B-v1.5** (6.74B parameters), trained with standard cross-entropy loss on transcripts.

On LibriSpeech, that minimal setup (only the projector trained) reached 1.94% WER on test-clean and 3.81% WER on test-other.

| Property | SpeechGPT (2023) | SLAM-ASR (2024) |
| --- | --- | --- |
| Speech representation | Discrete, deduplicated mHuBERT units | Continuous SSL frames (concat $k=5$, 10 Hz) |
| Speech encoder | Frozen mHuBERT | Frozen HuBERT X-Large (best config) |
| LLM backbone | LLaMA-13B (trained in 3 stages; LoRA in stage 3) | Vicuna-7B-v1.5 (frozen) |
| Alignment mechanism | Vocabulary expansion + 3-stage training | Trainable projector (21.50M params) |
| Output modality | Text and speech (via unit HiFi-GAN) | Text only (ASR) |

<figure><svg viewBox="0 0 700 324" role="img" aria-label="Comparison of SpeechGPT discrete-unit alignment and SLAM-ASR continuous-projector alignment">
  <defs>
    <marker id="codecs-arr3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/>
    </marker>
    <marker id="codecs-arr3-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/>
    </marker>
    <marker id="codecs-arr3-cy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7fd6e0"/>
    </marker>
  </defs>
  <text x="14" y="28" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">(a) SpeechGPT: discrete units + expanded vocabulary</text>
  <rect x="14" y="44" width="76" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="52" y="69" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Speech</text>
  <text x="52" y="89" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">audio</text>
  <line x1="90" y1="73" x2="112" y2="73" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr3)"/>
  <rect x="116" y="44" width="166" height="58" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5"/>
  <text x="199" y="69" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">mHuBERT (frozen)</text>
  <text x="199" y="89" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">k-means + dedup</text>
  <line x1="282" y1="73" x2="306" y2="73" stroke="#7fd6e0" stroke-width="1.8" marker-end="url(#codecs-arr3-cy)"/>
  <rect x="310" y="40" width="176" height="66" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
  <text x="398" y="66" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">LLaMA-13B (trained)</text>
  <text x="398" y="87" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">3 stages, new vocab</text>
  <line x1="486" y1="73" x2="508" y2="73" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#codecs-arr3-hi)"/>
  <rect x="512" y="44" width="102" height="58" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5"/>
  <text x="563" y="69" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">HiFi-GAN</text>
  <text x="563" y="89" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">vocoder</text>
  <line x1="614" y1="73" x2="634" y2="73" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr3)"/>
  <text x="664" y="69" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Speech</text>
  <text x="664" y="89" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">/ text</text>
  <line x1="14" y1="138" x2="686" y2="138" stroke="#4b475c" stroke-width="1" stroke-dasharray="4 4"/>
  <text x="14" y="172" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">(b) SLAM-ASR: continuous features + trainable projector</text>
  <rect x="14" y="190" width="76" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="52" y="215" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Speech</text>
  <text x="52" y="235" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">audio</text>
  <line x1="90" y1="219" x2="112" y2="219" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr3)"/>
  <rect x="116" y="190" width="166" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="199" y="215" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">SSL encoder (frozen)</text>
  <text x="199" y="235" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">concat k=5 frames</text>
  <line x1="282" y1="219" x2="306" y2="219" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#codecs-arr3-hi)"/>
  <rect x="310" y="190" width="128" height="58" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
  <text x="374" y="215" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">Projector</text>
  <text x="374" y="235" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">(trainable)</text>
  <line x1="438" y1="219" x2="462" y2="219" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#codecs-arr3-hi)"/>
  <rect x="466" y="190" width="148" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="540" y="215" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Vicuna-7B</text>
  <text x="540" y="235" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">(frozen LLM)</text>
  <line x1="614" y1="219" x2="634" y2="219" stroke="#9691a5" stroke-width="1.8" marker-end="url(#codecs-arr3)"/>
  <text x="664" y="224" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Text</text>
  <line x1="540" y1="280" x2="540" y2="252" stroke="#9691a5" stroke-width="1.6" marker-end="url(#codecs-arr3)"/>
  <text x="540" y="302" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">+ text prompt embeddings</text>
  <rect x="14" y="284" width="16" height="16" rx="3" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
  <text x="38" y="298" fill="#bebaca" font-family="inherit" font-size="15">trainable</text>
  <rect x="122" y="284" width="16" height="16" rx="3" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="146" y="298" fill="#bebaca" font-family="inherit" font-size="15">frozen</text>
  <rect x="210" y="284" width="16" height="16" rx="3" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5"/>
  <text x="234" y="298" fill="#bebaca" font-family="inherit" font-size="15">discrete unit I/O</text>
</svg><figcaption>Two ways to align speech with an LLM: SpeechGPT expands the vocabulary with discrete units and trains the LLM to read and speak; SLAM-ASR freezes both backbones and trains only a small projector for speech-to-text transcription.</figcaption></figure>

:::check Which modules stay frozen during SLAM-ASR training, and why can SLAM-ASR not speak audio back out?
Both the SSL speech encoder and the text LLM (Vicuna-7B-v1.5) stay frozen; only the lightweight projector is trained. Because the LLM's output vocabulary contains only text tokens and there is no unit vocoder or speech token head, SLAM-ASR can output only text.
:::

{{pyq:J26_19}}

## What gets asked

This table covers six end terms and seven quizzes. All 13 marks appeared in the January 2026 end term (13 of 50 marks across the two recent end terms, 0 of 160 in the four older end terms from 2022 and 2023, and 0 in the seven quizzes). That is a small sample, so treat the newer syllabus emphasis carefully without predicting exact future questions.

| Question pattern | Where it appeared | Marks |
| --- | --- | --- |
| Modality alignment in SpeechGPT and SLAM-ASR | January 2026 end term | 3 |
| k-means vocabulary size trade-offs | January 2026 end term | 2 |
| Vector quantisation by hand | January 2026 end term | 2 |
| Deduplication of phonetic tokens | January 2026 end term | 1 |
| Number of codewords per vector in RVQ | January 2026 end term | 1 |
| Flattened autoregressive token sequence length | January 2026 end term | 1 |
| Meaning of codebook index in CELP | January 2026 end term | 1 |
| RVQ versus flat VQ table size | January 2026 end term | 1 |
| Information lost in speech-to-text conversion | January 2026 end term | 1 |

## How to write the answer

### Modality alignment: SpeechGPT versus SLAM-ASR (3 marks)

1. State the core problem in one line: a text LLM reads only its text-token embedding space, so speech must be converted into compatible tokens or vectors.
2. Explain SpeechGPT: frozen mHuBERT + k-means + deduplication gives discrete speech units; expand the LLM's vocabulary with those units; run three training stages (modality-adaptation pre-training, cross-modal instruction fine-tuning, Chain-of-Modality fine-tuning with LoRA); decode speech units to audio with a unit HiFi-GAN vocoder.
3. Explain SLAM-ASR: frozen continuous SSL encoder (no k-means); stack every $k = 5$ frames to downsample; train only the compact projector (`Linear-ReLU-Linear`, mapping into the LLM embedding size); concatenate projected speech embeddings with the text prompt and feed into the frozen LLM trained with cross-entropy on transcripts.
4. Draw a labelled block diagram of both pipelines, clearly marking frozen versus trainable modules.
5. Close with a one-sentence contrast: SpeechGPT modifies the LLM vocabulary and weights for speech in and out; SLAM-ASR keeps both backbones frozen and trains only the projector for speech-to-text.

### k-means vocabulary size trade-off (2 marks)

1. Define what $K$ means: the number of cluster IDs replacing continuous SSL frame vectors.
2. Compare small $K$ versus large $K$ on **phonetic discriminability**: small $K$ merges distinct phonemes and blurs speech; large $K$ separates fine phonetic variants but starts encoding speaker identity, pitch, or noise and creates rare clusters.
3. Compute the **bitrate** explicitly with $R = f_r \log_2 K$ (assuming 50 Hz if not given) for both values of $K$ asked, and note that bitrate grows **logarithmically** with $K$, not linearly.
4. Mention **sequence length and LLM cost**: small $K$ causes more repeated consecutive IDs (stronger deduplication, smaller softmax layer); large $K$ causes fewer collapses and sparser statistics.

## Do not lose marks here

- **Wrong**: Doubling $K$ doubles the bitrate. **Right**: Bitrate is $f_r \log_2 K$, so doubling $K$ adds only 1 bit per frame.
- **Wrong**: Quantised output in VQ is the original vector $z$ or the residual $z - c_k$. **Right**: Quantised output is the winning codebook vector $c_{k^*}$ itself.
- **Wrong**: RVQ emits $K$ codewords per vector. **Right**: RVQ emits $N$ codewords per vector (number of layers), each chosen from a table of size $K$.
- **Wrong**: Flattened autoregressive decoding takes $T$ steps. **Right**: Flattened takes $T \times N_q$ steps; parallel takes $T$; delayed takes $T + N_q - 1$.
- **Wrong**: In CELP, the codebook index describes the vocal tract shape. **Right**: Vocal tract shape is in the LPC filter coefficients; the codebook index picks a pre-defined excitation waveform approximating the residual.
- **Wrong**: Deduplication preserves the original speech cleanly for synthesis. **Right**: Deduplication removes raw frame duration, which a decoder or duration predictor must restore.
- **Wrong**: RVQ with $K \times N$ stored entries always gives lower error than a flat codebook of size $K^N$. **Right**: The flat codebook of size $K^N$ is at least as accurate; RVQ wins on exponential memory and search savings.
- **Wrong**: SLAM-ASR uses k-means tokens and fine-tunes the LLM. **Right**: SLAM-ASR uses continuous frozen encoder features and a frozen LLM; only the projector is trained.

## Quick recap

- Raw 16 kHz 16-bit audio costs 256 kbps (24 kHz costs 384 kbps); plain text shrinks that drastically but discards speaker identity, emotion, prosody, and background sound.
- LPC predicts each sample from past samples to model the vocal tract envelope; CELP sends LPC coefficients, pitch parameters, gain, and the codebook index of the best excitation waveform found by analysis-by-synthesis.
- Vector quantisation replaces $z$ with its nearest codeword $c_{k^*}$ using squared Euclidean distance; the residual is $z - c_{k^*}$.
- Residual VQ stacks $N$ codebooks of size $K$: each stage quantises the previous leftover residual, emits $N$ indices per frame, rebuilds $\hat{z} = \sum c^{(n)}_{i_n}$, and stores $K \times N$ rows to represent $K^N$ combinations.
- Neural audio codecs (SoundStream, EnCodec) pair strided convolutional encoders, RVQ bottlenecks (trained with straight-through gradients), and transposed-convolution decoders, typically running at 75 Hz for 24 kHz audio.
- For clip duration $D$, frame rate $f_r$, $N_q$ codebooks, and size $K$: frames $T = f_r D$, flattened length $T N_q$, delayed length $T + N_q - 1$, and bitrate $f_r N_q \log_2 K$.
- Semantic tokens apply k-means to SSL encoder layers (often 50 Hz): small $K$ blurs phonemes, large $K$ leaks non-phonetic detail, and deduplication drops consecutive repeats at the cost of duration.
- SpeechGPT expands the LLM vocabulary with deduplicated mHuBERT units and trains in three stages for speech in and out; SLAM-ASR freezes both encoder and LLM and trains only a small projector over continuous stacked frames for ASR.

## Where this comes from

- Neil Zeghidour, Alejandro Luebs, Ahmed Omran, Jan Skoglund, Marco Tagliasacchi, *SoundStream: An End-to-End Neural Audio Codec* (2021), [arXiv:2107.03312](https://arxiv.org/abs/2107.03312).
- Alexandre Défossez, Jade Copet, Gabriel Synnaeve, Yossi Adi, *High Fidelity Neural Audio Compression* (2022), [arXiv:2210.13438](https://arxiv.org/abs/2210.13438).
- Wei-Ning Hsu, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan Salakhutdinov, Abdelrahman Mohamed, *HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units* (2021), [arXiv:2106.07447](https://arxiv.org/abs/2106.07447).
- Jade Copet, Felix Kreuk, Itai Gat, Tal Remez, David Kant, Gabriel Synnaeve, Yossi Adi, Alexandre Défossez, *Simple and Controllable Music Generation* (2023, revised 2024), [arXiv:2306.05284](https://arxiv.org/abs/2306.05284).
- Dong Zhang, Shimin Li, Xin Zhang, Jun Zhan, Pengyu Wang, Yaqian Zhou, Xipeng Qiu, *SpeechGPT: Empowering Large Language Models with Intrinsic Cross-Modal Conversational Abilities* (2023), [arXiv:2305.11000](https://arxiv.org/abs/2305.11000).
- Ziyang Ma, Guanrou Yang, Yifan Yang, Zhifu Gao, Jiaming Wang, Zhihao Du, Fan Yu, Qian Chen, Siqi Zheng, Shiliang Zhang, Xie Chen, *An Embarrassingly Simple Approach for LLM with Strong ASR Capacity* (2024), [arXiv:2402.08846](https://arxiv.org/abs/2402.08846).

## Key terms

- **Paralinguistic information**: Non-verbal cues (speaker identity, emotion, prosody, noise) lost in plain text.
- **Linear Predictive Coding (LPC)**: Predicting each sample from past samples so filter coefficients capture vocal tract shape.
- **Residual**: Difference between a target signal or vector and its prediction or quantised output.
- **CELP**: Classic codec picking a pre-defined excitation waveform index by minimising weighted error after synthesis filtering.
- **Analysis-by-synthesis**: Testing candidate codes through the synthesis filter against the original speech during encoding.
- **Vector quantisation (VQ)**: Replacing a continuous vector with its nearest codebook entry and sending the index.
- **Codebook**: Fixed or learned lookup table of representative vectors indexed by integer tokens.
- **Codebook collapse**: Training failure where unused codebook entries stop updating.
- **Residual Vector Quantisation (RVQ)**: Stacked quantisers where each stage codes the previous residual and the decoder sums chosen vectors.
- **Straight-through estimator**: Copying gradients straight across a non-differentiable nearest-codebook lookup.
- **Flattened decoding**: Unrolling a 2-D token grid into one sequence of length $T \times N_q$.
- **Delayed interleaving**: Staggering RVQ streams by one step per layer for $T + N_q - 1$ steps.
- **Acoustic tokens**: Codec tokens trained to rebuild the full waveform.
- **Semantic tokens**: k-means cluster IDs over SSL features, emphasising phonetic content.
- **Deduplication**: Collapsing adjacent identical tokens, saving length while dropping duration.
- **Modality alignment**: Bridging speech representations into an LLM's embedding space.

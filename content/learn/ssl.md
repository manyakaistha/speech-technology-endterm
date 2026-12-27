After the last lesson on end-to-end recognition, you can feed raw audio frames into a neural network and train it with CTC or RNN-T without a hand-built lexicon or forced alignments. One big problem stays open: those systems still need hundreds or thousands of hours of human-transcribed speech to learn well, and transcriptions are expensive to make. Meanwhile, unlabelled audio is everywhere in podcasts, phone calls, broadcasts, and public audiobooks. Here you learn how **self-supervised learning (SSL)** turns raw unlabelled audio into strong speech representations first, how wav2vec 1.0, wav2vec 2.0, and HuBERT build those representations, how a small linear head adapts them to speech recognition with CTC, and how the SUPERB benchmark tests whether one frozen model serves many speech tasks.

:::pre Before you start
- Dot product, cosine similarity, logarithms, softmax, and cross-entropy from [Maths you need first](learn-foundations.html) and [Neural network basics](learn-nets.html).
- Sampling rate, samples per second, and frame step size from [Sound as numbers](learn-signal.html).
- How physical speech organs (tongue, lips, jaw, vocal folds) move and cause coarticulation from [How people make and hear speech](learn-speech.html).
- MFCC features and their first and second derivatives (deltas) from [Spectrograms and MFCCs](learn-features.html).
- k-means clustering and Euclidean distance from [K-means, Gaussians and GMMs](learn-gmm.html).
- Convolution strides, output lengths, and receptive fields (including the 7-layer waveform encoder) from [CNNs for speech](learn-cnn.html).
- Bidirectional self-attention and Transformer blocks from [Transformers](learn-transformers.html), plus BERT-style masking from [Word vectors: Word2Vec to BERT](learn-embeddings.html).
- CTC blank tokens, collapsing, and alignment-free loss from [End-to-end recognition: CTC and RNN-T](learn-e2e.html).
:::

## Why unlabelled audio changes the game

Suppose you need to build a speech recogniser for a regional language or a noisy hospital clinic. You can easily record 1,000 hours of raw speech, because you only need a microphone. Hiring people to transcribe every sentence accurately takes far longer, so you only have 100 hours with text labels. If you train a standard supervised model on just those 100 hours, you throw away 90% of the voices, accents, microphones, and speaking speeds you already collected. Worse, a big Transformer trained from scratch on 100 hours overfits to those few speakers and struggles on new recordings.

In **self-supervised learning (SSL)**, the model creates its own practice targets directly from the unlabelled input, with no human transcripts. You saw the text version of this idea with BERT in [Word vectors: Word2Vec to BERT](learn-embeddings.html): hide a word in a sentence and ask the network to predict it from the surrounding words. For speech, the model learns in two stages:

1. **Pre-training (unlabelled audio):** train a large encoder on the 1,000 unlabelled hours using an artificial prediction task (**pretext task**), such as guessing hidden parts of the audio. The encoder has to discover structure in sound: vowels versus consonants, steady tones versus noise, pitch, speaker timbre, and rough word patterns.
2. **Fine-tuning (labelled audio):** keep that trained encoder, attach a small task-specific output layer on top, and update the weights on the 100 labelled hours using true transcriptions.

Because the encoder already learned to separate speech sounds across all 1,000 unlabelled hours, the 100 labelled hours only have to map those well-organised representations to letters or words. In the wav2vec 2.0 paper (Baevski et al., 2020), pre-training on 960 hours of unlabelled LibriSpeech audio (or 60,000 hours of LibriVox) and fine-tuning on just 10 minutes of labelled speech reached word error rates of 4.8% on LibriSpeech `test-clean` and 8.2% on `test-other` (with the Large model pre-trained on 60,000 hours and a Transformer language model). Fine-tuning the Base model on 100 labelled hours with a Transformer language model reached 2.6% on `test-clean` and 6.3% on `test-other` (2.2% and 6.3% on `dev-clean` and `dev-other`).

A common trap is thinking you can run k-means clustering on the 1,000 unlabelled hours and treat the cluster IDs as your speech labels. Cluster IDs are arbitrary numbers like `17` and `42`. They have no mapping to letters, phonemes, or words, so you cannot read out a sentence from them alone. You still need supervised fine-tuning on labelled audio to connect internal representations to real text.

:::check A company has 500 hours of unlabelled customer calls and 20 hours of transcribed calls. Why is training a classifier solely on k-means cluster IDs from the 500 hours not enough to build an ASR system?
k-means cluster IDs are arbitrary integers grouped by acoustic similarity with no connection to actual letters or words. You can use them as intermediate pre-training targets (as HuBERT does), but you must still fine-tune on the 20 labelled hours to map the learned representations to text.
:::

{{pyq:M25_1}}

## Why predicting the next 10 ms is too easy

Once you decide to invent a pretext task for unlabelled audio, the first instinct is straightforward: look at the speech up to frame $t$, and predict the very next frame at $t + 1$. That works well for text, because the next word after "the cat sat on the" is genuinely uncertain and forces the model to understand grammar and meaning. For speech frames spaced 10 ms apart, it fails badly.

Think about what happens inside your mouth while you say a vowel like "aaaah". A single vowel often lasts 100 ms to 200 ms. Your tongue, lips, jaw, and vocal folds are physical objects with mass; they cannot teleport from one shape to another in 10 ms. So the spectrum of frame $x_{t+1}$ looks almost identical to the spectrum of frame $x_t$.

If you ask a neural network to predict frame $x_{t+1}$ from $x_t$, it discovers a lazy shortcut: copy the current frame (or take a smooth average of the last two frames) and collect a tiny prediction error. It never needs to figure out which phoneme is being spoken, where a word ends, or who is talking.

### Checking correlation on paper

To see how strong that shortcut is, picture three tiny 3-number spectral energy summaries (think low, mid, and high frequency energy) taken from a recording:

- Frame $f_t = [4.0,\, 2.0,\, 1.0]$ (middle of a vowel).
- Frame $f_{t+1} = [3.9,\, 2.1,\, 1.0]$ (10 ms later, same vowel).
- Frame $f_{t+20} = [0.5,\, 1.0,\, 4.0]$ (200 ms later, shifted into an "s" fricative).

Recall **cosine similarity** from [Maths you need first](learn-foundations.html):

$$\mathrm{sim}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^{\top}\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}$$

A value of $1.0$ means the two vectors point in the exact same direction; $0$ means unrelated. Compute the norms first:

- $\|f_t\| = \sqrt{4.0^2 + 2.0^2 + 1.0^2} = \sqrt{16 + 4 + 1} = \sqrt{21} \approx 4.5826$
- $\|f_{t+1}\| = \sqrt{3.9^2 + 2.1^2 + 1.0^2} = \sqrt{15.21 + 4.41 + 1.0} = \sqrt{20.62} \approx 4.5409$
- $\|f_{t+20}\| = \sqrt{0.5^2 + 1.0^2 + 4.0^2} = \sqrt{0.25 + 1.0 + 16.0} = \sqrt{17.25} \approx 4.1533$

Now compare the lazy shortcut "predict the target by copying $f_t$":

- **10 ms ahead** ($t + 1$): dot product is $4.0(3.9) + 2.0(2.1) + 1.0(1.0) = 15.6 + 4.2 + 1.0 = 20.8$. Cosine similarity is $20.8 / (4.5826 \times 4.5409) \approx 0.9996$. Mean squared error is $((0.1)^2 + (-0.1)^2 + 0^2)/3 = 0.0067$.
- **200 ms ahead** ($t + 20$): dot product is $4.0(0.5) + 2.0(1.0) + 1.0(4.0) = 2.0 + 2.0 + 4.0 = 8.0$. Cosine similarity drops to $8.0 / (4.5826 \times 4.1533) \approx 0.4203$. Mean squared error jumps to $((3.5)^2 + (1.0)^2 + (-3.0)^2)/3 = 22.25/3 \approx 7.4167$.

Copying the current frame scores near perfection at 10 ms and fails completely at 200 ms. That is the exact opposite of what you want for representation learning: high local correlation is wonderful for **compression** (saving bits, as you see in the next lesson on codecs), because redundancy is easy to strip out, but it is a trap for SSL because it makes short-horizon prediction trivial.

Modern speech SSL models fix this in two ways:
1. **Predict further into the future:** **Contrastive Predictive Coding (CPC)** (van den Oord et al., 2018) and **wav2vec 1.0** (Schneider et al., 2019) predict up to $K = 12$ latent steps ahead (120 ms for wav2vec 1.0; up to 200 ms in CPC's audio experiments), skipping past trivial local smoothness.
2. **Mask long contiguous spans:** **wav2vec 2.0** and **HuBERT** hide whole chunks of frames at once (mean span length around 14.7 frames, or about 299 ms, in wav2vec 2.0) so the model cannot copy a neighbour 20 ms away. It must infer the missing sound from wider phonetic and word-level context.

:::check Suppose you double the masked gap from 1 frame (20 ms) to 15 contiguous frames (300 ms). Why does that force the encoder to learn better phonetic features?
A 20 ms gap sits inside a single steady sound, so averaging the two neighbouring frames reconstructs it accurately without linguistic knowledge. A 300 ms gap covers an entire phoneme or syllable, so local copying fails and the network must use broader word-level and coarticulation cues from both sides.
:::

{{pyq:J26_12}}

## Contrastive learning with small numbers

Even when you predict 120 ms ahead or across a 300 ms gap, predicting exact raw waveform samples or exact continuous spectrogram numbers is still hard for the wrong reason. Two recordings of the same word "hello" can differ in background hum, room echo, or tiny pitch wobble, none of which change the word. If the loss punishes every pixel-level difference, the model wastes capacity modelling noise.

**Contrastive learning** turns regression into a multiple-choice quiz in vector space. Instead of asking "draw the exact hidden vector", it asks: "given your context vector $\mathbf{c}_t$ at position $t$, which candidate vector is the **true target** (the **positive**) rather than a handful of wrong frames from elsewhere in the same clip (the **distractors** or **negatives**)?"

In **wav2vec 2.0**, for a masked time step $t$:
- $\mathbf{c}_t$ is the Transformer's output vector at that masked position.
- $\mathbf{q}_t$ is the true quantized target vector for frame $t$ (the next section explains the quantizer).
- $\mathbf{Q}_t$ is the candidate set containing $\mathbf{q}_t$ plus $K$ distractors sampled uniformly from other masked time steps in the same utterance ($K = 100$ in the paper).
- $\mathrm{sim}(\mathbf{a}, \mathbf{b}) = \mathbf{a}^{\top}\mathbf{b} / (\|\mathbf{a}\|\,\|\mathbf{b}\|)$ is cosine similarity.
- $\kappa$ is the **temperature** scaling factor ($\kappa = 0.1$ in wav2vec 2.0). Dividing by a small $\kappa$ sharpens the softmax so small gaps in cosine similarity become big probability differences.

The **contrastive loss** at step $t$ is the negative log-probability of picking the true target:

$$\mathcal{L}_m = -\log \frac{\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t) / \kappa\right)}{\sum_{\tilde{\mathbf{q}} \in \mathbf{Q}_t} \exp\!\left(\mathrm{sim}(\mathbf{c}_t, \tilde{\mathbf{q}}) / \kappa\right)}$$

Read that formula piece by piece. The numerator scores the true pair $(\mathbf{c}_t, \mathbf{q}_t)$. The denominator sums scores across all $K + 1$ candidates (the true target plus all distractors). The fraction is therefore a softmax probability $p(\mathbf{q}_t \mid \mathbf{c}_t)$. Taking $-\log$ (natural log) makes the loss $0$ when the model assigns probability $1$ to the right target, and large when it assigns low probability. In the wav2vec 1.0 and CPC papers, the same intuition appears (wav2vec 1.0 uses a binary sigmoid contrastive loss comparing each future frame against 10 negatives; CPC introduced the multi-class softmax form called **InfoNCE**).

### Worked example: 1 positive and 3 distractors

Suppose a tiny model produces cosine similarities between $\mathbf{c}_t$ and 4 candidates ($K = 3$ distractors, so $K + 1 = 4$ choices):
- True target $\mathbf{q}_t$: $0.8$
- Distractor 1: $0.2$
- Distractor 2: $0.0$
- Distractor 3: $-0.4$

**Case A:** temperature $\kappa = 1.0$ (no sharpening).
The scaled logits are just $[0.8,\, 0.2,\, 0.0,\, -0.4]$.
- $e^{0.8} \approx 2.2255$
- $e^{0.2} \approx 1.2214$
- $e^{0.0} = 1.0000$
- $e^{-0.4} \approx 0.6703$
- Sum (denominator): $2.2255 + 1.2214 + 1.0000 + 0.6703 = 5.1173$ (unrounded)
- Probability on the true target: $2.2255 / 5.1173 \approx 0.4349$
- Loss: $-\ln(0.4349) \approx 0.8326$

**Case B:** temperature $\kappa = 0.1$ (wav2vec 2.0 default).
Dividing every similarity by $0.1$ multiplies them by $10$, giving logits $[8.0,\, 2.0,\, 0.0,\, -4.0]$.
- $e^{8.0} \approx 2980.9580$
- $e^{2.0} \approx 7.3891$
- $e^{0.0} = 1.0000$
- $e^{-4.0} \approx 0.0183$
- Sum: $2989.3654$
- Probability on the true target: $2980.9580 / 2989.3654 \approx 0.9972$
- Loss: $-\ln(0.9972) \approx 0.0028$

Now see what happens when the model is **wrong** at $\kappa = 0.1$. If cosine similarities were $[0.2,\, 0.6,\, 0.1,\, -0.2]$ (distractor 1 beats the true target), the true target probability collapses to $0.0179$ and the loss jumps to $-\ln(0.0179) \approx 4.0251$. By comparison, pure random guessing among 4 candidates gives loss $\ln(4) \approx 1.3863$ (and with wav2vec 2.0's $K = 100$ distractors, random guessing gives $\ln(101) \approx 4.6151$). Notice also why distractors are drawn from the **same utterance**: distractors from a different speaker or noisy room would be trivial to reject using speaker voice or microphone hiss alone, letting the model ignore phonetic content.

Here is the exact calculation in Python:

```python
import math

def contrastive_loss(sims, kappa=0.1):
    logits = [s / kappa for s in sims]
    m = max(logits)  # shift for numerical stability
    exps = [math.exp(x - m) for x in logits]
    p_pos = exps[0] / sum(exps)
    return p_pos, -math.log(p_pos)

for kappa in [1.0, 0.1]:
    p, loss = contrastive_loss([0.8, 0.2, 0.0, -0.4], kappa)
    print(f"kappa={kappa}: p_pos={p:.4f}, loss={loss:.4f}")
```

Output:
```text
kappa=1.0: p_pos=0.4349, loss=0.8326
kappa=0.1: p_pos=0.9972, loss=0.0028
```

:::check In contrastive loss, why are negative distractors sampled from other time steps of the same utterance instead of from different speakers' recordings?
If negatives came from other speakers or rooms, the model could tell the true frame apart just by matching speaker voice or background noise. Sampling distractors from the same utterance forces the model to rely on what actually changes within one clip: the phonetic and linguistic content.
:::

## From wav2vec 1.0 to wav2vec 2.0

Now put the pieces into real architectures. Both **wav2vec 1.0** (Schneider et al., 2019) and **wav2vec 2.0** (Baevski et al., 2020) take raw 16 kHz waveforms directly, skipping hand-crafted MFCCs or mel spectrograms, and both train with a contrastive loss. Their big shift is moving from a **past-only causal CNN** to a **bidirectional masked Transformer** with online discrete targets.

### The waveform front end (recap from CNNs)

Before any context network runs, a stack of 1-D convolutions turns raw audio samples into frame-level latent vectors $\mathbf{z}_t$. Using the stride and receptive field rules from [CNNs for speech](learn-cnn.html):

- **wav2vec 1.0** uses a 5-layer encoder with kernels $(10, 8, 4, 4, 4)$ and strides $(5, 4, 2, 2, 2)$. The total stride is $5 \times 4 \times 2 \times 2 \times 2 = 160$ samples, which equals $160 / 16{,}000 = 10\text{ ms}$ per latent frame. Its receptive field is $465$ samples (about $29.1\text{ ms}$).
- **wav2vec 2.0** uses a 7-layer encoder with 512 channels, kernels $(10, 3, 3, 3, 3, 2, 2)$, and strides $(5, 2, 2, 2, 2, 2, 2)$. The total stride is $5 \times 2^6 = 320$ samples, which equals $320 / 16{,}000 = 20\text{ ms}$ per frame (about 50 frames per second, or 49 Hz in the paper due to edge effects with no padding). Its receptive field is $400$ samples ($25\text{ ms}$).

For 1 second (16,000 samples) with zero padding, applying $\lfloor (L - k)/s \rfloor + 1$ across the 7 wav2vec 2.0 layers gives exactly 49 frames; 5 seconds (80,000 samples) gives 249 frames.

### wav2vec 1.0: causal future prediction

wav2vec 1.0 stacks a 9-layer **causal convolutional context network** (kernel size 3, stride 1, 512 channels) on top of the encoder. "Causal" means frame $\mathbf{c}_t$ sees only current and **past** latents $\mathbf{z}_t, \mathbf{z}_{t-1}, \dots, \mathbf{z}_{t-v}$. With 9 layers of kernel 3 and stride 1, the context network covers 19 latent frames, or roughly 210 ms of past audio ($465 + 18 \times 160 = 3345$ samples $\approx 209\text{ ms}$).

For each step $k = 1, \dots, 12$ ahead, a separate linear transform $h_k(\mathbf{c}_t)$ scores the true future latent $\mathbf{z}_{t+k}$ against 10 uniformly sampled distractors from the same clip using a binary sigmoid contrastive loss:

$$\mathcal{L}_k = -\sum_{t=1}^{T-k} \left( \log \sigma\!\left(\mathbf{z}_{t+k}^{\top} h_k(\mathbf{c}_t)\right) + \lambda \,\mathbb{E}_{\tilde{\mathbf{z}} \sim p_n}\!\left[\log \sigma\!\left(-\tilde{\mathbf{z}}^{\top} h_k(\mathbf{c}_t)\right)\right] \right)$$

After pre-training, the context vectors $\mathbf{c}_t$ are fed into a separate acoustic model in place of log-mel features.

:::note One nuance on the word "autoregressive"
The January 2026 end term describes wav2vec 1.0 as "strictly autoregressive". Strictly speaking, wav2vec 1.0 does not generate one output token at a time conditioned on its own previous outputs. It runs a **causal CNN** over past audio to distinguish future latent frames from distractors. In an exam answer, use the exact contrast "past-only causal CNN" versus "bidirectional masked Transformer", and add one brief line noting that wav2vec 1.0 is causal rather than strictly token-by-token autoregressive.
:::

### wav2vec 2.0: masking, Transformer, and online quantization

wav2vec 2.0 keeps a CNN feature encoder and replaces the causal CNN context network with a **bidirectional Transformer** (12 layers, dimension 768, 8 heads for Base at 95M parameters; 24 layers, dimension 1024, 16 heads for Large at 317M parameters). It adds three key ideas:

1. **Contiguous span masking:** Before the Transformer sees the latent sequence $\mathbf{z}_1, \dots, \mathbf{z}_T$, each frame is picked as a mask start with probability $p = 0.065$, and the next $M = 10$ frames are replaced by a single learned mask vector. Because spans can overlap, the probability a frame gets masked is roughly $1 - (1 - 0.065)^{10} \approx 48.9\%$, with a mean span length of $14.7$ frames ($\approx 299\text{ ms}$).
2. **Product quantization with Gumbel-Softmax (online targets):** Rather than comparing $\mathbf{c}_t$ directly against noisy continuous $\mathbf{z}_t$, wav2vec 2.0 passes unmasked $\mathbf{z}_t$ through a learned **quantization module** trained jointly (online) with the encoder. It splits the lookup into $G = 2$ separate codebooks of $V = 320$ entries each. Picking one entry per codebook and concatenating them gives up to $V^G = 320^2 = 102{,}400$ possible combined target vectors $\mathbf{q}_t$ while storing only $G \times V = 640$ small sub-vectors. **Gumbel-Softmax** makes the discrete argmax choice differentiable during backpropagation (temperature $\tau$ annealed down from $2.0$).
3. **Diversity loss:** Without a guardrail, the quantizer could cheat by putting every frame into the same 1 or 2 codewords (**codebook collapse**). A **diversity loss** $\mathcal{L}_d$ pushes the average usage across all $V$ entries in each codebook toward uniform (maximising entropy):

$$\mathcal{L} = \mathcal{L}_m + \alpha\,\mathcal{L}_d$$

with $\alpha = 0.1$ in the paper.

<figure><svg viewBox="0 0 700 375" role="img" aria-label="Comparison of wav2vec 1.0 causal future prediction and wav2vec 2.0 bidirectional masked contrastive learning">
  <defs>
    <marker id="ssl-a1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/>
    </marker>
    <marker id="ssl-a1-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/>
    </marker>
    <marker id="ssl-a1-cy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7fd6e0"/>
    </marker>
  </defs>
  <text x="16" y="28" fill="#7fd6e0" font-family="inherit" font-size="16" font-weight="600">wav2vec 1.0 (2019): past-only causal CNN</text>
  <rect x="16" y="48" width="96" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="64" y="73" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Raw audio</text>
  <text x="64" y="93" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">16 kHz</text>
  <line x1="112" y1="77" x2="138" y2="77" stroke="#9691a5" stroke-width="1.6" marker-end="url(#ssl-a1)"/>
  <rect x="142" y="48" width="128" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="206" y="73" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">5-layer CNN</text>
  <text x="206" y="93" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">z every 10 ms</text>
  <line x1="270" y1="77" x2="296" y2="77" stroke="#9691a5" stroke-width="1.6" marker-end="url(#ssl-a1)"/>
  <rect x="300" y="48" width="170" height="58" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5"/>
  <text x="385" y="73" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">9-layer causal CNN</text>
  <text x="385" y="93" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">past frames only</text>
  <line x1="470" y1="77" x2="496" y2="77" stroke="#7fd6e0" stroke-width="1.6" marker-end="url(#ssl-a1-cy)"/>
  <rect x="500" y="48" width="184" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="592" y="73" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Contrastive loss</text>
  <text x="592" y="93" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">c_t predicts z_(t+k)</text>
  <path d="M 206 106 L 206 138 L 592 138 L 592 111" fill="none" stroke="#9691a5" stroke-width="1.4" stroke-dasharray="5,4" marker-end="url(#ssl-a1)"/>
  <text x="399" y="158" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">true future z_(t+k) + 10 distractors</text>
  <line x1="16" y1="176" x2="684" y2="176" stroke="#4b475c" stroke-width="1" stroke-dasharray="3,4"/>
  <text x="16" y="204" fill="#c4b2ff" font-family="inherit" font-size="16" font-weight="600">wav2vec 2.0 (2020): bidirectional masked Transformer</text>
  <rect x="16" y="224" width="96" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="64" y="249" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Raw audio</text>
  <text x="64" y="269" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">16 kHz</text>
  <line x1="112" y1="253" x2="138" y2="253" stroke="#9691a5" stroke-width="1.6" marker-end="url(#ssl-a1)"/>
  <rect x="142" y="224" width="128" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="206" y="249" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">7-layer CNN</text>
  <text x="206" y="269" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">z every 20 ms</text>
  <line x1="270" y1="253" x2="296" y2="253" stroke="#9691a5" stroke-width="1.6" marker-end="url(#ssl-a1)"/>
  <rect x="300" y="224" width="170" height="58" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5"/>
  <text x="385" y="249" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Mask + Transformer</text>
  <text x="385" y="269" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">past &amp; future</text>
  <line x1="470" y1="253" x2="496" y2="253" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#ssl-a1-hi)"/>
  <rect x="500" y="224" width="184" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="592" y="249" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Contrastive loss</text>
  <text x="592" y="269" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">c_t matches q_t</text>
  <path d="M 206 282 L 206 328 L 294 328" fill="none" stroke="#9691a5" stroke-width="1.4" marker-end="url(#ssl-a1)"/>
  <rect x="298" y="302" width="204" height="52" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5" stroke-dasharray="5,3"/>
  <text x="400" y="324" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Product quantizer</text>
  <text x="400" y="343" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Gumbel-Softmax (online)</text>
  <path d="M 502 328 L 592 328 L 592 287" fill="none" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#ssl-a1-hi)"/>
  <text x="602" y="323" fill="#bebaca" font-family="inherit" font-size="15">q_t + 100</text>
  <text x="602" y="342" fill="#bebaca" font-family="inherit" font-size="15">distractors</text>
</svg><figcaption>wav2vec 1.0 uses past-only causal convolutions to pick out future continuous latent frames. wav2vec 2.0 masks contiguous spans, attends to both sides with a Transformer, and picks out online quantized vectors at masked positions.</figcaption></figure>

### How the shift changes the representations

Moving from wav2vec 1.0 to wav2vec 2.0 changes three concrete things:

1. **Richer two-sided context:** Every frame in wav2vec 2.0 attends globally across both past and future frames. That lets it read coarticulation from the sound *after* a consonant (crucial for stops like /p/, /t/, /k/) and word-level clues across an entire sentence. A past-only causal CNN is blind to everything on the right.
2. **Stronger phonetic and linguistic features:** Masking 300 ms spans over jointly learned discrete units forces the Transformer to capture whole-phoneme and word structure rather than short-horizon acoustics, yielding dramatically lower WER when only minutes or hours of labels exist.
3. **Streaming trade-off:** Bidirectional attention needs future audio frames before producing a representation for time $t$. That makes standard wav2vec 2.0 non-causal and harder to run in low-latency streaming than a causal encoder.

:::check Why does wav2vec 2.0 include a diversity loss alongside its contrastive loss during pre-training?
Without a diversity loss, the online Gumbel-Softmax product quantizer could collapse and assign almost every frame to one or two codewords. That makes the contrastive task degenerate; the diversity loss encourages uniform use across all $V$ entries in each codebook.
:::

{{pyq:J26_16}}

## HuBERT: learning from offline k-means targets

wav2vec 2.0 works remarkably well, yet its online quantization module adds complexity: it needs Gumbel-Softmax temperature annealing, a diversity loss to avoid codebook collapse, and it only quantizes the shallow CNN encoder outputs (which have limited linguistic context).

In **HuBERT** (*Hidden-Unit BERT*, Hsu et al., 2021), the authors highlight three challenges unique to speech compared to text:
1. Each utterance contains **multiple sound units**.
2. There is **no lexicon** of discrete sound units during pre-training.
3. Sound units have **variable lengths** with no explicit boundaries.

HuBERT solves this by completely separating target discovery from representation learning. Instead of learning quantized targets *online* with gradients, HuBERT runs **offline k-means clustering** *before* each training round:

- **Round 1:** Compute 39-dimensional MFCCs (13 coefficients + first and second deltas) on the unlabelled audio, run k-means with $K = 100$ clusters, and assign every frame a fixed integer cluster ID (for example, `12, 12, 47, 8, ...`).
- **Train HuBERT Base (Round 1):** Feed raw audio into the same 7-layer CNN (20 ms frames) and 12-layer Transformer as wav2vec 2.0 Base. Mask contiguous spans ($p = 0.08$, span length $l = 10$). At masked frames, predict the fixed cluster ID using **cross-entropy loss**.
- **Round 2:** Pass the unlabelled audio through the *trained Round 1* model (not fine-tuned), extract the 768-D outputs of its **6th Transformer layer**, and run k-means again with $K = 500$ clusters (fitted on a 10% random sample because 768-D vectors across 960 hours are huge). Those intermediate Transformer vectors carry far richer phonetic structure than raw MFCCs, so the new cluster IDs are much cleaner. Train a new model from scratch on these refined targets.
- **Round 3 (Large and X-Large):** Extract features from the **9th Transformer layer** of HuBERT Base Round 2, cluster them with $K = 500$, and train the 317M-parameter Large (24 layers) and 964M-parameter X-Large (48 layers) models on 60,000 hours of Libri-light.

Crucially, these cluster IDs are **never** human-labelled phonemes. They are discovered purely by grouping acoustically similar frames; they only loosely correlate with real phonetic units.

<figure><svg viewBox="0 0 700 302" role="img" aria-label="HuBERT iterative offline k-means clustering and masked prediction training loop">
  <defs>
    <marker id="ssl-a2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/>
    </marker>
    <marker id="ssl-a2-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/>
    </marker>
    <marker id="ssl-a2-cy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7fd6e0"/>
    </marker>
  </defs>
  <text x="16" y="28" fill="#7fd6e0" font-family="inherit" font-size="16" font-weight="600">Round 1: targets from 39-D MFCCs</text>
  <rect x="16" y="44" width="142" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="87" y="69" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">39-D MFCCs</text>
  <text x="87" y="89" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">unlabelled audio</text>
  <line x1="158" y1="73" x2="188" y2="73" stroke="#9691a5" stroke-width="1.6" marker-end="url(#ssl-a2)"/>
  <rect x="192" y="44" width="150" height="58" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5" stroke-dasharray="5,3"/>
  <text x="267" y="69" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Offline k-means</text>
  <text x="267" y="89" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">K = 100 clusters</text>
  <line x1="342" y1="73" x2="374" y2="73" stroke="#7fd6e0" stroke-width="1.6" marker-end="url(#ssl-a2-cy)"/>
  <rect x="378" y="44" width="142" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="449" y="69" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Fixed IDs</text>
  <text x="449" y="89" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">12, 12, 47, 8...</text>
  <line x1="520" y1="73" x2="548" y2="73" stroke="#9691a5" stroke-width="1.6" marker-end="url(#ssl-a2)"/>
  <rect x="552" y="44" width="132" height="58" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5"/>
  <text x="618" y="69" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">HuBERT Base</text>
  <text x="618" y="89" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">Round 1 (CE)</text>
  <path d="M 618 102 L 618 136 L 87 136 L 87 190" fill="none" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#ssl-a2-hi)"/>
  <text x="352" y="128" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">extract Layer 6 Transformer features</text>
  <text x="108" y="182" fill="#c4b2ff" font-family="inherit" font-size="16" font-weight="600">Round 2: targets from learned hidden states</text>
  <rect x="16" y="196" width="142" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="87" y="221" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Layer 6 vectors</text>
  <text x="87" y="241" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">768-D frames</text>
  <line x1="158" y1="225" x2="188" y2="225" stroke="#9691a5" stroke-width="1.6" marker-end="url(#ssl-a2)"/>
  <rect x="192" y="196" width="150" height="58" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5" stroke-dasharray="5,3"/>
  <text x="267" y="221" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Offline k-means</text>
  <text x="267" y="241" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">K = 500 clusters</text>
  <line x1="342" y1="225" x2="374" y2="225" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#ssl-a2-hi)"/>
  <rect x="378" y="196" width="142" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="449" y="221" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Refined IDs</text>
  <text x="449" y="241" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">fixed for round</text>
  <line x1="520" y1="225" x2="548" y2="225" stroke="#9691a5" stroke-width="1.6" marker-end="url(#ssl-a2)"/>
  <rect x="552" y="196" width="132" height="58" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5"/>
  <text x="618" y="221" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">HuBERT Base</text>
  <text x="618" y="241" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">Round 2 (CE)</text>
  <text x="350" y="284" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Round 3 (Large &amp; X-Large): cluster Layer 9 of Base Round 2 (K = 500)</text>
</svg><figcaption>HuBERT separates target discovery from representation learning. Dashed boxes run offline with k-means before training begins; gradients never flow through k-means.</figcaption></figure>

### HuBERT's prediction loss with numbers

HuBERT computes a distribution over all $C$ cluster codewords at time $t$ using a projection matrix $A$, codeword embeddings $\mathbf{e}_c$, cosine similarity, and temperature $\tau = 0.1$:

$$p_f(c \mid \tilde{X}, t) = \frac{\exp\!\left(\mathrm{sim}(A\mathbf{o}_t, \mathbf{e}_c) / \tau\right)}{\sum_{c'=1}^{C} \exp\!\left(\mathrm{sim}(A\mathbf{o}_t, \mathbf{e}_{c'}) / \tau\right)}$$

It defines a masked cross-entropy loss $L_m$ over masked frames and an unmasked loss $L_u$ over unmasked frames, combined as:

$$L = \alpha L_m + (1 - \alpha) L_u$$

Notice why setting $\alpha = 1$ (computing loss **only on masked frames**) matters so much. With $\alpha = 0$, the network can see the input frame and just learn to copy the k-means rule. With $\alpha = 1$, it must predict hidden acoustic units from surrounding context, combining acoustic modelling and language modelling over speech.

For a tiny worked step with $C = 4$ clusters where the true cluster ID at a masked frame is cluster 2, suppose cosine similarities between $A\mathbf{o}_t$ and the 4 cluster embeddings are $[0.3,\, 0.8,\, 0.2,\, 0.1]$. With $\tau = 0.1$, the logits are $[3.0,\, 8.0,\, 2.0,\, 1.0]$:

- $e^3 \approx 20.086$, $e^8 \approx 2980.958$, $e^2 \approx 7.389$, $e^1 \approx 2.718$.
- Sum: $20.086 + 2980.958 + 7.389 + 2.718 = 3011.151$.
- Probability on cluster 2: $2980.958 / 3011.151 \approx 0.9900$.
- Cross-entropy loss $L_m = -\ln(0.9900) \approx 0.0101$.

Notice the contrast with wav2vec 2.0: HuBERT evaluates against **all** $C$ **cluster IDs** (classification with cross-entropy), not a sampled set of 100 distractors from the same clip.

### Side-by-side comparison

| Feature | wav2vec 1.0 (2019) | wav2vec 2.0 (2020) | HuBERT (2021) |
| --- | --- | --- | --- |
| Encoder frame step | 10 ms (5-layer CNN) | 20 ms (7-layer CNN) | 20 ms (7-layer CNN) |
| Context network | 9-layer causal CNN | Bidirectional Transformer | Bidirectional Transformer |
| Context visible | Past only (~210 ms) | Past and future (full clip) | Past and future (full clip) |
| Pre-training masking | None (predicts future) | Contiguous spans ($p=0.065, M=10$) | Contiguous spans ($p=0.08, l=10$) |
| Target generation | Continuous future $\mathbf{z}_{t+k}$ | Online Gumbel-Softmax product quantizer | Offline k-means clustering (MFCC, then hidden layer) |
| Pre-training loss | Binary contrastive vs 10 distractors | Contrastive ($\kappa=0.1$) vs 100 distractors + diversity loss | Cross-entropy over cluster IDs (masked frames) |
| Standard ASR fine-tuning | Feeds $\mathbf{c}_t$ to separate acoustic model | Linear head + CTC loss | Linear head + CTC loss |

:::check In HuBERT Round 2, why are k-means clusters computed on the 6th Transformer layer of Round 1 instead of running k-means on MFCCs again with $K = 500$?
MFCCs capture only local short-window spectrum and ignore context, so clustering them again still splits the same phoneme across speakers or contexts. Layer 6 of the Round 1 Transformer already integrates wider acoustic and phonetic context, giving cleaner, more consistent discrete targets for Round 2.
:::

{{pyq:J26_4}}

## Fine-tuning for ASR with CTC

After pre-training finishes, neither wav2vec 2.0 nor HuBERT can output a single letter yet. You throw away the pre-training head (the quantizer/contrastive scorer in wav2vec 2.0, or the cluster projection layer in HuBERT) and attach a **randomly initialized linear layer** directly on top of the Transformer outputs.

Every 20 ms frame vector $\mathbf{c}_t$ (dimension $d = 768$ for Base, $1024$ for Large) is multiplied by a tiny weight matrix to produce scores over the output characters plus the special CTC **blank** token:

- In HuBERT's English setup, the vocabulary has 29 classes: 26 letters (`a` to `z`), a space/word-boundary token, an apostrophe, and the CTC blank symbol.
- wav2vec 2.0 uses a similarly tiny character vocabulary (29 character and word-boundary tokens in LibriSpeech, plus the CTC blank).

Compute the size of that linear head for HuBERT Base ($d = 768$, 29 output classes):

$$\text{weights} + \text{biases} = 768 \times 29 + 29 = 22{,}272 + 29 = 22{,}301 \text{ parameters}$$

Compare $22{,}301$ parameters to the 95,000,000 parameters of the Base encoder: the linear head is only **0.0235%** of the total model. Almost all the speech knowledge already lives inside the pre-trained Transformer.

The reason this linear head uses **Connectionist Temporal Classification (CTC)** loss is alignment: as you learned in [End-to-end recognition: CTC and RNN-T](learn-e2e.html), real ASR datasets usually give you a clip of audio and a plain sentence transcript, with **no frame-by-frame timestamps**. If a 5-second clip produces 249 frames (at 20 ms step) and the transcript is `"hello"`, you do not know which of those 249 frames hold `h`, `e`, `l`, or `o`. CTC introduces the blank token and sums probabilities over every valid monotonic alignment that collapses to `"hello"`. That removes the need for forced alignments or phoneme-level labels.

During fine-tuning of both wav2vec 2.0 and HuBERT:
- The **convolutional feature encoder stays frozen** (its weights are never updated).
- In wav2vec 2.0, for the first 10k updates only the linear output head trains, and then the Transformer layers unfreeze and update alongside it (with SpecAugment-style masking on feature representations to prevent overfitting).

:::check A student says: "wav2vec 2.0 is trained with contrastive loss, so during ASR fine-tuning it keeps using contrastive loss to pick out letters." What is wrong with that statement?
Contrastive loss is only for unlabelled pre-training, where there are no text transcripts and the model must match masked frames to quantized latent vectors. During ASR fine-tuning, a linear layer replaces that head and is trained with CTC loss to align frame sequences with character transcripts.
:::

{{pyq:J26Q2_5}}

## Evaluating universal representations with SUPERB

Before 2021, researchers mostly judged a pre-trained speech model by one number: its ASR word error rate. That created a blind spot. A model might discard speaker voice, emotion, or prosody to score slightly better on ASR, yet still claim to be a "general" speech representation.

**SUPERB** (*Speech processing Universal PERformance Benchmark*, Yang et al., 2021) borrows the idea of GLUE from NLP to test whether one shared SSL model works across **many speech tasks** at once. Its rules are deliberately strict:

1. **Freeze the upstream SSL model:** Do not fine-tune the Transformer weights for each task. Every task reads from the exact same frozen encoder.
2. **Learn a task-specific weighted sum of hidden layers:** Different layers emphasise different properties (for example, speaker identity often sits in lower layers than words). For task $m$, compute one blended feature vector at each time step:
   $$\mathbf{r}_t = \sum_{\ell=1}^{L} w_\ell \, \mathbf{h}_{t}^{(\ell)}$$
   where the scalar weights $w_\ell$ are learned per task (normalised to sum to 1) and $\mathbf{h}_t^{(\ell)}$ is hidden layer $\ell$'s output at frame $t$.
3. **Attach a small, standardised prediction head** for each task and train only the layer weights plus that head.

The original SUPERB paper defines **10 tasks across 4 categories**:
- **Content (4 tasks):** Phoneme Recognition (PR), Automatic Speech Recognition (ASR), Keyword Spotting (KS), Query by Example Spoken Term Detection (QbE).
- **Speaker (3 tasks):** Speaker Identification (SID), Automatic Speaker Verification (ASV), Speaker Diarization (SD).
- **Semantics (2 tasks):** Intent Classification (IC), Slot Filling (SF).
- **Paralinguistics (1 task):** Emotion Recognition (ER).

<figure><svg viewBox="0 0 700 264" role="img" aria-label="SUPERB evaluation with a frozen SSL encoder, learnable layer weights, and four task categories">
  <defs>
    <marker id="ssl-a3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/>
    </marker>
    <marker id="ssl-a3-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/>
    </marker>
  </defs>
  <rect x="16" y="88" width="102" height="72" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="67" y="119" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Speech</text>
  <text x="67" y="139" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">waveform</text>
  <line x1="118" y1="124" x2="144" y2="124" stroke="#9691a5" stroke-width="1.6" marker-end="url(#ssl-a3)"/>
  <rect x="148" y="32" width="152" height="184" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5"/>
  <text x="224" y="56" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15" font-weight="600">Frozen SSL</text>
  <rect x="164" y="68" width="120" height="30" rx="5" fill="#1b1926" stroke="#4b475c" stroke-width="1"/>
  <text x="224" y="88" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Layer L (top)</text>
  <rect x="164" y="106" width="120" height="30" rx="5" fill="#1b1926" stroke="#4b475c" stroke-width="1"/>
  <text x="224" y="126" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Layer ... (mid)</text>
  <rect x="164" y="144" width="120" height="30" rx="5" fill="#1b1926" stroke="#4b475c" stroke-width="1"/>
  <text x="224" y="164" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Layer 1 (low)</text>
  <text x="224" y="201" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">no weight updates</text>
  <path d="M 300 83 L 344 114" fill="none" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#ssl-a3-hi)"/>
  <path d="M 300 121 L 344 124" fill="none" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#ssl-a3-hi)"/>
  <path d="M 300 159 L 344 134" fill="none" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#ssl-a3-hi)"/>
  <circle cx="370" cy="124" r="24" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5"/>
  <text x="370" y="129" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="16" font-weight="600">sum</text>
  <text x="370" y="168" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">learned</text>
  <text x="370" y="186" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">weights w_l</text>
  <path d="M 394 116 L 444 46" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#ssl-a3)"/>
  <path d="M 394 121 L 444 100" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#ssl-a3)"/>
  <path d="M 394 127 L 444 154" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#ssl-a3)"/>
  <path d="M 394 132 L 444 208" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#ssl-a3)"/>
  <rect x="448" y="22" width="236" height="44" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="566" y="49" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Content: PR, ASR, KS, QbE</text>
  <rect x="448" y="76" width="236" height="44" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="566" y="103" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Speaker: SID, ASV, SD</text>
  <rect x="448" y="130" width="236" height="44" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="566" y="157" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Semantics: IC, SF</text>
  <rect x="448" y="184" width="236" height="44" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="566" y="211" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Paralinguistics: ER</text>
  <text x="566" y="250" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">small head per task (10 tasks)</text>
</svg><figcaption>SUPERB keeps the pre-trained speech encoder frozen across all ten tasks and trains only task-specific layer weights plus a small downstream prediction head.</figcaption></figure>

### Tiny example: weighted-sum layer pooling

Suppose a frozen 3-layer encoder outputs three 2-D vectors for one frame: $\mathbf{h}^{(1)} = [2.0,\, 0.0]$, $\mathbf{h}^{(2)} = [1.0,\, 3.0]$, $\mathbf{h}^{(3)} = [0.0,\, 1.0]$.
- An **ASR head** might learn weights $[0.2,\, 0.5,\, 0.3]$ (leaning on the middle layer):
  $$\mathbf{r}_{\text{ASR}} = 0.2[2,0] + 0.5[1,3] + 0.3[0,1] = [0.4 + 0.5 + 0,\; 0 + 1.5 + 0.3] = [0.9,\, 1.8]$$
- A **speaker head** might learn weights $[0.7,\, 0.2,\, 0.1]$ (leaning on the lower acoustic layer):
  $$\mathbf{r}_{\text{SID}} = 0.7[2,0] + 0.2[1,3] + 0.1[0,1] = [1.4 + 0.2 + 0,\; 0 + 0.6 + 0.1] = [1.6,\, 0.7]$$

One frozen backbone feeds both tasks without copying or fine-tuning millions of weights. Keep one caveat in mind: because the backbone stays frozen, a weak score on a task only proves that the *frozen* representation hid or dropped that cue, not that the architecture could never learn the task if fully fine-tuned.

:::check In SUPERB, why does each task learn a weighted sum across all hidden layers instead of always reading only the final Transformer layer?
Different kinds of speech information peak at different depths (for example, raw acoustic and speaker cues sit earlier than phonetic or word-level cues). A learned weighted sum lets each task pull from the most informative layers without unfreezing the backbone.
:::

{{pyq:J26_15}}

## Layers and low-resource adaptation

The two topics below were not asked directly in the past papers in this bank, so treat them as useful context for understanding how SSL models behave in practice.

:::extra Which layers hold what (Pasad et al., 2021)
Using canonical correlation analysis (CCA) and mutual information (MI), Pasad, Chou, and Livescu probed every layer of pre-trained **wav2vec 2.0**:
- **Shallow CNN and earliest Transformer layers** correlate strongly with filterbank (mel-spectrogram-like) acoustic features (correlation above $0.75$ for layers C4 to T2 in Large models). The CNN learns features remarkably close to hand-built mel filterbanks.
- **Middle layers** peak in phonetic and linguistic information: phonetic cues peak around layers 6 to 7 in the 12-layer Base model (and around layers 11 and 18 to 19 in Large-60k), followed by word identity and some word meaning.
- **Autoencoder-like reversal:** Deeper layers become *more* similar to the input acoustic features again, because the pre-training task predicts quantized representations of the CNN input.
- **Fine-tuning breaks the reversal:** After CTC fine-tuning for ASR, the top layers stop reconstructing input acoustics and sharpen on word identity instead.
- **Peculiar final two layers:** The last two layers often buck the trend of earlier layers because they are specialised tightly to the pre-training objective, which explains why re-initialising them before low-resource fine-tuning can help.
:::

:::extra Adaptation to low-resource and code-switched speech
When labelled data comes from a low-resource language or **code-switched speech** (speakers switching between two languages inside one sentence, such as Hindi and English):
- **Multilingual pre-training** trains a single encoder on unlabelled audio from dozens or hundreds of languages, letting rare languages borrow phonetic representations from related high-resource languages.
- **Continued pre-training (domain adaptation)** runs extra self-supervised steps on unlabelled in-domain audio (like accented calls or code-switched podcasts) before fine-tuning, bridging the acoustic mismatch.
- **Parameter-efficient fine-tuning** (like adapters or updating only top layers while freezing lower ones) reduces overfitting when you only have a few hours of labelled transcripts.
- Because the fine-tuning vocabulary comes from the target scripts (characters or subwords from both languages in code-switching), the small linear CTC head is replaced per task while the backbone stays shared.
:::

## What gets asked

This table covers **six end terms and seven quizzes**. Only **6 of 50 marks** in the two recent end terms (May 2025, January 2026), **0 of 160 marks** in the four older ones (2022 and 2023), and **1 mark** in seven quizzes come from this topic. That is a small sample, so do not over-interpret counts as a guarantee of weighting.

| Pattern | Where it appeared | Marks |
| --- | --- | --- |
| Contrasting wav2vec 1.0 and wav2vec 2.0 | January 2026 end term | 2 |
| How HuBERT builds its prediction targets | January 2026 end term | 1 |
| Why predicting the next 10 ms frame is too easy | January 2026 end term | 1 |
| Purpose of the SUPERB benchmark | January 2026 end term | 1 |
| Using unlabelled plus labelled audio (SSL + fine-tuning) | May 2025 end term | 1 |
| Loss used for linear-head ASR fine-tuning | January 2026 Quiz 2 | 1 |

## How to write the answer

The only multi-mark descriptive question here compares **wav2vec 1.0 and wav2vec 2.0**. Fill in these six numbered lines for a complete 2-mark (or longer) structured answer:

1. **Shared goal:** Both learn speech representations from raw unlabelled waveforms using a contrastive loss (distinguishing the true target representation from distractors).
2. **wav2vec 1.0 architecture:** A 5-layer CNN feature encoder (10 ms stride) feeds a 9-layer **causal** CNN context network that summarises only **past** latent frames ($\mathbf{z}_{\le t}$ into $\mathbf{c}_t$) to predict future continuous latents $\mathbf{z}_{t+k}$ ($k = 1 \dots 12$) against 10 distractors. (Note briefly that it is causal, not strictly token-by-token autoregressive.)
3. **wav2vec 2.0 architecture:** A 7-layer CNN encoder (20 ms stride) feeds a **bidirectional Transformer** with contiguous span masking ($p = 0.065, M = 10$). Targets are discrete vectors learned **online** by a Gumbel-Softmax product quantizer, scored against 100 distractors with a contrastive loss plus a diversity loss.
4. **Effect 1 (context):** Bidirectional attention lets every frame read both past and future context, capturing coarticulation and right-hand phonetic cues that past-only wav2vec 1.0 cannot see.
5. **Effect 2 (representations):** Predicting long masked spans over discrete targets blocks trivial short-horizon copying and produces stronger phonetic and word-level representations for low-resource ASR.
6. **Effect 3 (deployment trade-off):** Because it requires future frames, standard wav2vec 2.0 is non-causal and harder to deploy for low-latency streaming than a causal CNN.

For 1-mark SSL multiple-choice questions, quickly check three labels before answering:
- **Stage:** Check whether the question asks about *pre-training* (contrastive loss for wav2vec 2.0; cross-entropy on masked clusters for HuBERT), *fine-tuning* (CTC loss with a linear head), or *benchmarking* (SUPERB, frozen backbone).
- **Targets:** Online Gumbel-Softmax quantizer (wav2vec 2.0) versus offline k-means clusters (HuBERT) versus true labelled phonemes (neither during pre-training).
- **Horizon:** Why 10 ms prediction fails (high local correlation from slow physical articulators).

## Do not lose marks here

- **Wrong:** HuBERT trains on human-labelled phonemes. **Right:** HuBERT uses *offline k-means cluster IDs* discovered from unlabelled audio (MFCCs in Round 1, intermediate Transformer layer features in later rounds). No phoneme labels are used in pre-training.
- **Wrong:** Pre-training on 1,000 unlabelled hours with k-means gives a finished recogniser without fine-tuning. **Right:** Cluster IDs are arbitrary integers with no link to letters or words; you still must fine-tune on labelled hours (like the 100 transcribed hours) to produce text.
- **Wrong:** wav2vec 2.0 uses CTC loss during pre-training, or contrastive loss during fine-tuning. **Right:** wav2vec 2.0 uses *contrastive loss + diversity loss* during pre-training, and *CTC loss* with a linear head during ASR fine-tuning.
- **Wrong:** Predicting $t + 1$ (10 ms ahead) fails because speech is random or sampled too slowly. **Right:** It fails because adjacent 10 ms frames are *highly correlated* (vocal organs move slowly), so a trivial copy shortcut already gets low error.
- **Wrong:** wav2vec 1.0 and wav2vec 2.0 both use Transformers, or wav2vec 1.0 is bidirectional. **Right:** wav2vec 1.0 uses a *causal (past-only) CNN* context network; wav2vec 2.0 introduces the *bidirectional Transformer* and span masking.
- **Wrong:** SUPERB measures only ASR word error rate, or fine-tunes the whole SSL model per task. **Right:** SUPERB evaluates one *frozen* SSL backbone across *10 tasks in 4 categories* (content, speaker, semantics, paralinguistics) using learned layer weights and small task heads.
- **Wrong:** A low SUPERB score proves an architecture cannot learn that task at all. **Right:** It only shows that the *frozen* representation lost or buried the needed cues; full fine-tuning might still recover them.

## Quick recap

- Self-supervised learning pre-trains on abundant unlabelled audio using a pretext task, then fine-tunes on scarce labelled audio to boost generalisation.
- Predicting the next 10 ms frame is too easy because articulators move slowly, making adjacent frames highly correlated; CPC/wav2vec 1.0 predict further ahead, and wav2vec 2.0/HuBERT mask long contiguous spans (~300 ms).
- Contrastive loss turns representation learning into a multiple-choice quiz: pull $\mathbf{c}_t$ close to the true target $\mathbf{q}_t$ and away from distractors drawn from the *same utterance*, sharpened by temperature $\kappa = 0.1$.
- wav2vec 1.0 (2019) pairs a 5-layer CNN (10 ms stride) with a 9-layer past-only causal CNN context network to distinguish future continuous latents from 10 distractors.
- wav2vec 2.0 (2020) pairs a 7-layer CNN (20 ms stride) with a bidirectional Transformer, span masking, and an **online** Gumbel-Softmax product quantizer ($G=2, V=320$), trained with contrastive loss plus diversity loss.
- Bidirectional context yields richer phonetic representations than past-only context, at the cost of requiring future look-ahead (non-causal).
- HuBERT (2021) replaces online quantization with **offline k-means clustering**: Round 1 clusters 39-D MFCCs ($K=100$), Round 2 clusters Layer 6 Transformer features ($K=500$), and masked frames are trained with cross-entropy.
- Both wav2vec 2.0 and HuBERT fine-tune for ASR by attaching a tiny linear head (~22k parameters for Base, 29 classes) on top of the frozen CNN + trainable Transformer and minimising **CTC loss**.
- SUPERB evaluates a single **frozen** SSL encoder across 10 tasks in 4 categories (content, speaker, semantics, paralinguistics) using a task-specific learned weighted sum across hidden layers.

## Where this comes from

- Aaron van den Oord, Yazhe Li, and Oriol Vinyals, "Representation Learning with Contrastive Predictive Coding" (2018): [arXiv:1807.03748](https://arxiv.org/abs/1807.03748)
- Steffen Schneider, Alexei Baevski, Ronan Collobert, and Michael Auli, "wav2vec: Unsupervised Pre-training for Speech Recognition" (2019): [arXiv:1904.05862](https://arxiv.org/abs/1904.05862)
- Alexei Baevski, Henry Zhou, Abdelrahman Mohamed, and Michael Auli, "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations" (2020): [arXiv:2006.11477](https://arxiv.org/abs/2006.11477)
- Wei-Ning Hsu, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan Salakhutdinov, and Abdelrahman Mohamed, "HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units" (2021): [arXiv:2106.07447](https://arxiv.org/abs/2106.07447)
- Shu-wen Yang et al., "SUPERB: Speech processing Universal PERformance Benchmark" (2021): [arXiv:2105.01051](https://arxiv.org/abs/2105.01051)
- Ankita Pasad, Ju-Chieh Chou, and Karen Livescu, "Layer-Wise Analysis of a Self-Supervised Speech Representation Model" (2021, v3 2022): [arXiv:2107.04734](https://arxiv.org/abs/2107.04734)

## Key terms

- **Self-supervised learning (SSL)**: Training a model on unlabelled data by creating prediction targets from the input itself before fine-tuning on a smaller labelled set.
- **Pretext task**: The artificial objective used during unlabelled pre-training, such as predicting hidden frames or cluster IDs.
- **Contrastive loss**: An objective that trains a context vector to score higher similarity with the true target than with wrong distractor candidates.
- **Distractor (negative)**: A wrong candidate vector sampled from another time step of the same utterance in contrastive learning.
- **Temperature**: A positive scaling divisor in softmax logits that controls how sharply probabilities concentrate on the highest-scoring candidate.
- **InfoNCE**: A multi-class softmax contrastive loss formulated to distinguish one positive future sample from multiple negatives.
- **Causal context network**: A context encoder such as wav2vec 1.0's 9-layer CNN that reads only current and past frames to produce each frame's representation.
- **Span masking**: Hiding contiguous runs of consecutive frames at once so a model cannot fill gaps by copying immediate neighbours.
- **Product quantizer**: A quantization module that concatenates selections from multiple smaller codebooks to represent many combinations with few stored vectors.
- **Gumbel-Softmax**: A differentiable relaxation that lets discrete codebook choices receive gradients during online training.
- **Diversity loss**: A regulariser that encourages a quantizer to use all codebook entries evenly instead of collapsing onto a few codes.
- **HuBERT**: A self-supervised speech model that generates fixed pseudo-targets via offline k-means clustering and predicts them at masked frames with cross-entropy.
- **Offline clustering**: Running k-means across the dataset before each training round so target IDs remain fixed during backpropagation.
- **CTC fine-tuning**: Adapting a pre-trained speech encoder for ASR by adding a linear projection layer and training with alignment-free Connectionist Temporal Classification loss.
- **SUPERB**: A benchmark that evaluates frozen self-supervised speech encoders across ten tasks spanning content, speaker, semantics, and paralinguistics.
- **Weighted-sum layer pooling**: Combining hidden states from every layer of a frozen encoder with learned task-specific weights before feeding a downstream head.

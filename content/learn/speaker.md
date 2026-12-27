After the last lesson on text to speech, you can turn text back into a natural waveform. One question is still open: the same sentence carries more than words, because it also carries the identity of the person speaking. Machines often need to answer who is talking, whether a voice matches a claimed account, or when each speaker takes a turn in a meeting. Here you learn the full stack of speaker tasks, from classical GMM-UBM and i-vectors to x-vectors, verification scoring and error metrics, clustering-based diarization, and end-to-end diarization with permutation invariant training.

:::pre Before you start
- MFCCs, log-mel filterbanks, and cepstral mean and variance normalisation from [Spectrograms and MFCCs](learn-features.html).
- Gaussian mixture models, means, variances, and likelihoods from [K-means, Gaussians and GMMs](learn-gmm.html).
- 1-D dilated convolutions and receptive fields from [CNNs for speech](learn-cnn.html).
- Softmax, cross-entropy, ReLU, and discarding a training head from [Neural network basics](learn-nets.html).
- Dot products, vector norms, natural logarithms, and probability notation from [Maths you need first](learn-foundations.html).
:::

## Three tasks: identification, verification, and diarization

A single recording of a meeting or a phone call can answer three very different questions about the voices inside it. Mixing them up is one of the easiest ways to lose marks.

**Speaker identification** asks *"which known person is speaking?"* You keep voice profiles for a fixed list of enrolled users (say Alice, Bob, and Priya). Given a new clip, the system compares it against every enrolled profile and picks the closest match. That is a 1-to-$N$ search. If you force the system to pick from the list, it is **closed-set**; if it may also answer "none of these", it is **open-set**.

**Speaker verification** asks *"is this the claimed person?"* A user says "I am Alice" and speaks a short phrase. The system compares the test clip only against Alice's enrolled profile and outputs yes (accept) or no (reject). That is a 1-to-1 check. A **genuine** (target) trial pairs two recordings of the same speaker. An **impostor** (non-target) trial pairs two different speakers.

**Speaker diarization** asks *"who spoke when?"* You receive a multi-speaker recording such as a meeting, podcast, or interview, usually with no prior voice profiles. The system splits the timeline into speaker-homogeneous turns and assigns anonymous labels such as Speaker A and Speaker B so that every segment from the same voice shares one label.

| Task | Question | Enrolled profiles? | Output | Typical use |
| --- | --- | --- | --- | --- |
| Identification | Which known speaker? | Yes ($N$ users) | One name (or unknown) | Smart speaker personalisation |
| Verification | Same person as claimed? | Yes (1 claimed user) | Accept or reject | Banking login, phone unlock |
| Diarization | Who spoke when? | Usually no | Timeline with anonymous labels | Meeting minutes, call analytics |

You should also separate speaker tasks by whether the spoken words are fixed. In **text-dependent** verification, the user always repeats a fixed passphrase (such as "My voice is my password"). In **text-independent** verification, the user can say anything, so the model must recognise vocal identity regardless of the words.

### Speaker verification against speech recognition

Automatic speech recognition (ASR) and speaker verification read the same waveform but throw away opposite parts of it. ASR keeps the words and tries to ignore who spoke them. Speaker verification tries to ignore the words and keep fine vocal-tract, pitch, and timbre cues that separate one person from another.

Think about two different people reading the exact same sentence with identical regional accents. The words match. The accent matches. Only individual voice traits remain. ASR wants the exact same transcript for both recordings, so it handles this case happily. Speaker verification has its hardest possible test, because neither vocabulary nor accent helps it reject the impostor. Machine translation (MT) works on text between languages, and text to speech (TTS) turns text into audio, so neither compares two speakers.

:::check A company records a two-person interview and wants labels reading "Speaker 1: 0 to 4 s, Speaker 2: 4 to 9 s" without enrolling either interviewee first. Is this identification, verification, or diarization?
It is speaker diarization. There are no enrolled profiles, the output is a timeline with anonymous labels rather than real names, and the goal is to group segments by voice to answer "who spoke when".
:::

{{pyq:M25_4}}

{{pyq:D23F_4}}

## From GMM-UBM and i-vectors to deep speaker embeddings

Before neural networks dominated speaker recognition, researchers built systems using Gaussian mixtures from [K-means, Gaussians and GMMs](learn-gmm.html). Seeing that history briefly explains why modern neural embeddings look the way they do.

### GMM-UBM and MAP adaptation

Training a large Gaussian mixture model (GMM) from scratch for each user fails when a user only records ten seconds of enrollment speech. The **Universal Background Model (UBM)** solves that shortage. You train one large GMM on hundreds of diverse speakers to represent the general acoustic space of human speech.

When Alice enrolls, you do not start from scratch. You apply **Maximum A Posteriori (MAP) adaptation** to shift the UBM's component means slightly toward Alice's frames, leaving poorly observed components close to the background model. At test time, you score Alice's test frames $X$ with a **log-likelihood ratio**:

$$s(X) = \ln p(X \mid \lambda_{\text{Alice}}) - \ln p(X \mid \lambda_{\text{UBM}})$$

Here $\lambda_{\text{Alice}}$ is Alice's adapted GMM and $\lambda_{\text{UBM}}$ is the background model. Dividing out the UBM cancels acoustic cues shared by all humans (like silence or common vowels) and leaves how much better Alice's voice explains the frames.

### The i-vector idea

GMM-UBM produces huge models when you stack all adapted means into one **GMM supervector** $\mathbf{M}$ (tens of thousands of numbers). Factor analysis introduced a compact summary called the **i-vector** (identity vector). Instead of building separate speaker and channel subspaces up front, an i-vector model assumes a single low-dimensional **total variability space** captures both who is speaking and how it was recorded (microphone, phone line, room echo):

$$\mathbf{M} = \mathbf{m} + \mathbf{T}\mathbf{w}$$

Here $\mathbf{m}$ is the speaker- and channel-independent UBM mean supervector, $\mathbf{T}$ is a learned low-rank rectangular matrix, and $\mathbf{w}$ is the latent **i-vector** (commonly 400 to 600 numbers) assumed to follow a standard normal prior.

Because $\mathbf{w}$ mixes speaker identity with channel effects, you clean it up afterwards. Standard post-processing applies Linear Discriminant Analysis (**LDA**) to emphasise directions that separate speakers while suppressing channel noise, length-normalises the vector, and scores pairs with **Probabilistic Linear Discriminant Analysis (PLDA)**.

### Why deep speaker embeddings took over

An i-vector extractor is trained unsupervised: it tries to explain acoustic variance rather than directly separate speakers. A deep neural network trained with speaker labels learns a **speaker embedding** directly for the task. It maps any variable-length clip into one fixed-length vector where clips from the same voice sit close together and clips from different voices sit far apart.

As datasets grew, deep embeddings scaled much better than i-vectors, especially when paired with **data augmentation** (mixing in noise and room reverberation). Three neural families appear widely in papers and exams:

- **d-vectors**: frame-level or recurrent networks (such as LSTMs) whose hidden states are averaged across an utterance.
- **x-vectors**: Time-Delay Neural Network (TDNN) embeddings with statistics pooling, introduced by Snyder et al. (2018).
- **ECAPA-TDNN** (Desplanques et al., 2020): an upgraded x-vector architecture adding 1-D Res2Net multi-scale blocks, Squeeze-and-Excitation channel attention, multi-layer feature aggregation, and channel-dependent attentive statistics pooling.

Modern embedding networks are often trained with margin-based classification losses such as **AAM-Softmax** (Additive Angular Margin Softmax, also known as ArcFace in face recognition). Standard softmax only pushes classes apart enough to classify correctly. AAM-Softmax adds an angular margin $m$ to the angle $\theta$ between each normalised embedding and its true speaker weight vector ($\cos(\theta + m)$), forcing same-speaker embeddings into tighter clusters on the unit hypersphere.

:::check Why does an i-vector need post-processing such as LDA before comparing two speakers?
The total variability matrix $\mathbf{T}$ captures both speaker identity and recording channel (microphone, noise, reverberation) inside the same vector $\mathbf{w}$. LDA suppresses directions driven by channel variation and emphasises directions that separate different speakers.
:::

## Inside the x-vector network

A complete deep-learning speaker verification pipeline has five stages:

1. **Preprocessing and features:** run voice activity detection (VAD, also called speech activity detection) to drop silence, slice the audio into frames, extract MFCCs or log-mel filterbanks, and apply **CMVN** (cepstral or sliding-window mean normalisation) to reduce microphone mismatch.
2. **Embedding network training:** feed short speech chunks (around 3 seconds on average) with speaker labels into a neural network. Augment training audio with additive noise and reverberation so the network ignores background conditions.
3. **Enrollment:** pass the claimed speaker's clean utterance (or several utterances) through the frozen network. Save the resulting fixed-length embedding, or average multiple enrollment embeddings into one template.
4. **Testing and scoring:** extract an embedding from the test clip and compute a similarity score $s$ against the enrolled template (using cosine similarity or PLDA).
5. **Decision:** accept the claim if $s \ge \tau$, otherwise reject it.

The **x-vector** network of Snyder et al. (2018) is the classic blueprint for step 2. Its job is to take a variable number of acoustic frames $T$ and turn them into one fixed-size 512-number vector.

### Architecture layer by layer

The model has three parts: **frame-level TDNN layers**, a **statistics pooling layer**, and **segment-level fully connected layers**. In Snyder et al. (2018), the input consists of 24-dimensional filterbanks with a 25 ms frame length, mean-normalised over a sliding window of up to 3 seconds.

A Time-Delay Neural Network (TDNN) is a 1-D dilated convolution (see [CNNs for speech](learn-cnn.html)). Lower layers look at a small window around frame $t$; higher layers splice skipped outputs from the layer below so the receptive field grows quickly without exploding the parameter count.

| Layer | Layer context | Total context | Input $\times$ output | Role |
| --- | --- | --- | --- | --- |
| `frame1` | $[t-2, t+2]$ | 5 frames | $120 \times 512$ | Splices 5 input frames ($5 \times 24 = 120$) |
| `frame2` | $\{t-2, t, t+2\}$ | 9 frames | $1536 \times 512$ | Splices 3 frames of `frame1` ($3 \times 512$) |
| `frame3` | $\{t-3, t, t+3\}$ | 15 frames | $1536 \times 512$ | Splices 3 frames of `frame2` ($3 \times 512$) |
| `frame4` | $\{t\}$ | 15 frames | $512 \times 512$ | Point-wise transform at frame $t$ |
| `frame5` | $\{t\}$ | 15 frames | $512 \times 1500$ | Expands features before pooling |
| `stats pooling` | $[0, T)$ | $T$ frames | $1500T \times 3000$ | Mean (1500) concatenated with std dev (1500) |
| `segment6` | $\{0\}$ | $T$ frames | $3000 \times 512$ | Affine output is the **x-vector** |
| `segment7` | $\{0\}$ | $T$ frames | $512 \times 512$ | Extra hidden layer during training |
| `softmax` | $\{0\}$ | $T$ frames | $512 \times N$ | Predicts $N$ training speaker IDs |

All nonlinearities in this network are ReLUs. Excluding `segment7` and the `softmax` head (which are not needed at test time), the entire extractor has about 4.2 million parameters.

Notice how the total context reaches 15 frames at `frame3`. `frame1` looks 2 frames left and 2 right. `frame2` reads `frame1` at $t-2$, $t$, and $t+2$, so its leftmost input reads $t-2-2 = t-4$ and its rightmost reads $t+2+2 = t+4$, giving $4+1+4 = 9$ frames. `frame3` reads `frame2` at $t-3$, $t$, and $t+3$, spanning $t-7$ to $t+7$, which is 15 frames.

<figure><svg viewBox="0 0 700 250" role="img" aria-label="X-vector TDNN architecture with statistics pooling, segment6 embedding extraction, and discarded training head">
  <defs>
    <marker id="speaker-arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/>
    </marker>
    <marker id="speaker-arr1-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/>
    </marker>
  </defs>
  <rect x="14" y="42" width="102" height="72" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="65" y="72" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Filterbanks</text>
  <text x="65" y="94" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">T x 24</text>
  <rect x="136" y="42" width="134" height="72" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="203" y="69" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">frame1 to 5</text>
  <text x="203" y="89" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">TDNN, ctx 15</text>
  <text x="203" y="107" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">T x 1500</text>
  <rect x="290" y="42" width="114" height="72" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5"/>
  <text x="347" y="69" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Stats pooling</text>
  <text x="347" y="89" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">mean + std</text>
  <text x="347" y="107" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">3000</text>
  <rect x="424" y="42" width="112" height="72" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
  <text x="480" y="71" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">segment6</text>
  <text x="480" y="93" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">512 dims</text>
  <rect x="556" y="42" width="128" height="72" rx="8" fill="#24222e" stroke="#9691a5" stroke-width="1.5" stroke-dasharray="5,4"/>
  <text x="620" y="69" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">segment7 +</text>
  <text x="620" y="89" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">softmax (N)</text>
  <line x1="116" y1="78" x2="132" y2="78" stroke="#9691a5" stroke-width="1.8" marker-end="url(#speaker-arr1)"/>
  <line x1="270" y1="78" x2="286" y2="78" stroke="#9691a5" stroke-width="1.8" marker-end="url(#speaker-arr1)"/>
  <line x1="404" y1="78" x2="420" y2="78" stroke="#9691a5" stroke-width="1.8" marker-end="url(#speaker-arr1)"/>
  <line x1="536" y1="78" x2="552" y2="78" stroke="#9691a5" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#speaker-arr1)"/>
  <text x="620" y="138" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Dropped after</text>
  <text x="620" y="158" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">training</text>
  <line x1="480" y1="114" x2="480" y2="176" stroke="#c4b2ff" stroke-width="2" marker-end="url(#speaker-arr1-hi)"/>
  <rect x="365" y="182" width="230" height="48" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5"/>
  <text x="480" y="203" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">x-vector (before ReLU)</text>
  <text x="480" y="222" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">to cosine or PLDA scoring</text>
  <text x="142" y="148" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Frame level (varies with T)</text>
  <line x1="16" y1="128" x2="268" y2="128" stroke="#4b475c" stroke-width="1.2"/>
  <text x="413" y="24" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Segment level (fixed size regardless of T)</text>
</svg><figcaption>The x-vector architecture from Snyder et al. (2018). Frame layers grow context to 15 frames and output 1500 features per frame; statistics pooling collapses time $T$ into a 3000-number vector; segment6 yields the 512-number x-vector before ReLU.</figcaption></figure>

### Statistics pooling by hand

A speaker can speak for 1 second or 10 seconds, so `frame5` outputs a variable number of frames $T$. **Statistics pooling** removes $T$ by computing two summaries across all frames for each feature dimension $d$: the temporal **mean** $\mu_d$ and the temporal **standard deviation** $\sigma_d$.

$$\mu_d = \frac{1}{T}\sum_{t=1}^{T} h_{t,d}, \qquad \sigma_d = \sqrt{\frac{1}{T}\sum_{t=1}^{T} (h_{t,d} - \mu_d)^2}$$

Here $h_{t,d}$ is the output of `frame5` at frame $t$ and dimension $d$. Why keep both mean and standard deviation? The mean tells you the speaker's average voice quality across the utterance, while the standard deviation tells you how much each cue varies over time (for example, pitch and formant spread). Concatenating the two vectors doubles the width from $D$ to $2D$ ($1500 \to 3000$ in the real network).

Try it by hand on $T = 3$ frames of dimension $D = 2$:
- Frame 1: $\mathbf{h}_1 = [1, 2]$
- Frame 2: $\mathbf{h}_2 = [4, 5]$
- Frame 3: $\mathbf{h}_3 = [1, 8]$

Dimension 1 has values $[1, 4, 1]$:
- Mean: $\mu_1 = (1 + 4 + 1) / 3 = 6 / 3 = 2$.
- Squared deviations: $(1 - 2)^2 = 1$, $(4 - 2)^2 = 4$, $(1 - 2)^2 = 1$.
- Variance: $(1 + 4 + 1) / 3 = 2$, so $\sigma_1 = \sqrt{2} \approx 1.414$.

Dimension 2 has values $[2, 5, 8]$:
- Mean: $\mu_2 = (2 + 5 + 8) / 3 = 15 / 3 = 5$.
- Squared deviations: $(2 - 5)^2 = 9$, $(5 - 5)^2 = 0$, $(8 - 5)^2 = 9$.
- Variance: $(9 + 0 + 9) / 3 = 6$, so $\sigma_2 = \sqrt{6} \approx 2.449$.

Concatenating $\boldsymbol{\mu}$ and $\boldsymbol{\sigma}$ gives the single length-$4$ pooled vector $[2,\ 5,\ 1.414,\ 2.449]$. (Some code libraries divide variance by $T - 1$ instead of $T$, which would give $\sqrt{3} \approx 1.732$ and $3$; on real clips with hundreds of frames, the difference is tiny.)

```python
import math
H = [[1.0, 2.0], [4.0, 5.0], [1.0, 8.0]]
T, D = len(H), len(H[0])
mu = [sum(h[d] for h in H) / T for d in range(D)]
sd = [math.sqrt(sum((h[d] - mu[d]) ** 2 for h in H) / T) for d in range(D)]
print([round(x, 3) for x in mu + sd])
```

Output:
```text
[2.0, 5.0, 1.414, 2.449]
```

### Why the classification head is thrown away

At training time, the softmax layer predicts one of the $N$ training speakers. In real deployment, Alice was almost certainly not in those $N$ training speakers. Keeping the softmax head would only let you score voices the network already saw during training.

Instead, you discard `softmax` and `segment7` and extract the **x-vector** from the affine (linear) output of `segment6`, **before** its ReLU nonlinearity. Taking the vector before ReLU keeps negative coordinates alive instead of collapsing half of each dimension to zero, which preserves richer geometry for similarity scoring.

:::check In the x-vector network of Snyder et al. (2018), why does statistics pooling output 3000 numbers when frame5 outputs 1500?
Statistics pooling computes both the mean (1500 numbers) and the standard deviation (1500 numbers) across all $T$ frames, then concatenates them side by side ($1500 + 1500 = 3000$).
:::

## Scoring two embeddings: cosine similarity and PLDA

After enrollment and testing, you hold two fixed-length vectors: an enrolled template $\mathbf{e}$ and a test embedding $\mathbf{t}$ (each length 512 in an x-vector system). You need a single number $s(\mathbf{e}, \mathbf{t})$ that is large when both come from the same speaker and small when they do not.

### Cosine similarity

A raw dot product $\mathbf{e} \cdot \mathbf{t}$ grows if one vector happens to have a larger length (norm). **Cosine similarity** divides out both vector lengths so only the angle between them matters:

$$s(\mathbf{e}, \mathbf{t}) = \frac{\mathbf{e} \cdot \mathbf{t}}{\|\mathbf{e}\| \, \|\mathbf{t}\|}$$

Here $\mathbf{e} \cdot \mathbf{t} = \sum_i e_i t_i$ is the dot product and $\|\mathbf{e}\| = \sqrt{\sum_i e_i^2}$ is the Euclidean length. The score always stays between $-1$ (opposite directions) and $+1$ (identical direction).

Work through a small 3-D example with enrolled vector $\mathbf{e} = [3, 4, 0]$. Its norm is $\|\mathbf{e}\| = \sqrt{3^2 + 4^2 + 0^2} = \sqrt{25} = 5$.

- **Test clip A (same speaker)**, $\mathbf{t}_A = [4, 3, 0]$: norm is $5$, dot product is $3(4) + 4(3) + 0(0) = 24$, so $s = 24 / (5 \times 5) = 0.96$.
- **Test clip B (different speaker)**, $\mathbf{t}_B = [0, 3, 4]$: norm is $5$, dot product is $3(0) + 4(3) + 0(4) = 12$, so $s = 12 / (5 \times 5) = 0.48$.
- **Test clip C (unrelated)**, $\mathbf{t}_C = [4, -3, 0]$: norm is $5$, dot product is $12 - 12 + 0 = 0$, so $s = 0.00$.
- **Test clip D (scaled copy)**, $\mathbf{t}_D = [6, 8, 0]$: norm is $10$, dot product is $18 + 32 = 50$, so $s = 50 / (5 \times 10) = 1.00$. Notice the raw dot product (50) is more than double clip A's (24), but cosine correctly marks the exact same direction as $1.00$.

### PLDA in plain words

Cosine similarity treats every coordinate of the embedding equally. In practice, some directions in an x-vector space vary strongly with background noise or telephone channel rather than speaker identity.

Classic x-vector pipelines therefore use a trained **backend** from Snyder et al. (2018):
1. Subtract the global mean (**centering**).
2. Project down with **LDA** (for example, from 512 to 150 dimensions) to keep speaker-discriminating directions.
3. Scale every vector to unit length (**length normalisation**) so its distribution looks more Gaussian.
4. Score with **PLDA (Probabilistic Linear Discriminant Analysis)**.

PLDA explicitly models each embedding as a sum of a **speaker component** (shared by all recordings of that person) and a **session or channel component** (noise, mic, mood that changes each recording). Given $\mathbf{e}$ and $\mathbf{t}$, PLDA outputs a **log-likelihood ratio**:

$$s_{\text{PLDA}}(\mathbf{e}, \mathbf{t}) = \ln \frac{p(\mathbf{e}, \mathbf{t} \mid \text{same speaker})}{p(\mathbf{e}, \mathbf{t} \mid \text{different speakers})}$$

A positive score means the same-speaker model explains the pair better; a negative score favours two different speakers. Systems often finish with score normalisation (such as adaptive **s-norm**) so that scores stay calibrated across noisy and clean recordings.

:::check Two embeddings are $\mathbf{e} = [3, 4, 0]$ and $\mathbf{t} = [6, 8, 0]$. Why does cosine similarity equal 1.00 even though the numbers are twice as large?
Cosine similarity divides the dot product ($50$) by the product of the norms ($5 \times 10 = 50$). Scaling a vector by a positive constant keeps its direction unchanged, so the cosine score stays $1.00$.
:::

## Thresholds, errors, EER, DET curves, and minDCF

A similarity score such as $0.58$ is not yet a decision. To output accept or reject, you pick a **threshold** $\tau$: accept the claim if $s \ge \tau$, and reject if $s < \tau$.

### Two kinds of mistakes

Every trial lands in one of four boxes:

| Reality | System accepts ($s \ge \tau$) | System rejects ($s < \tau$) |
| --- | --- | --- |
| **Genuine** (same speaker) | True Positive (TP) | False Negative (FN, **miss**) |
| **Impostor** (different speakers) | False Positive (FP, **false alarm**) | True Negative (TN) |

From those counts come the two fundamental error rates:

$$\mathrm{FAR} = P_{\text{fa}} = \frac{\text{FP}}{\text{FP} + \text{TN}}, \qquad \mathrm{FRR} = P_{\text{miss}} = \frac{\text{FN}}{\text{FN} + \text{TP}}$$

- **FAR (False Acceptance Rate)**, also called false alarm rate, is the fraction of impostor trials wrongly let in.
- **FRR (False Rejection Rate)**, also called miss rate, is the fraction of genuine trials wrongly locked out.

Moving $\tau$ creates an unavoidable trade-off. **Lowering** $\tau$ makes the gate easier to pass, so FRR drops but FAR rises. **Raising** $\tau$ makes the gate stricter, so FAR drops but FRR rises.

### Finding EER by hand on ten trials

Suppose a test set has 5 genuine scores and 5 impostor scores:
- Genuine (same speaker): `[0.42, 0.58, 0.65, 0.74, 0.88]`
- Impostor (different speakers): `[0.15, 0.28, 0.36, 0.48, 0.61]`

Try several thresholds $\tau$ (accept if $s \ge \tau$):

| Threshold $\tau$ | TP | FN | FP | TN | FAR (FP / 5) | FRR (FN / 5) |
| --- | --- | --- | --- | --- | --- | --- |
| $0.20$ | 5 | 0 | 4 | 1 | 80% | 0% |
| $0.40$ | 5 | 0 | 2 | 3 | 40% | 0% |
| $0.45$ | 4 | 1 | 2 | 3 | 40% | 20% |
| **0.55** | **4** | **1** | **1** | **4** | **20%** | **20%** |
| $0.60$ | 3 | 2 | 1 | 4 | 20% | 40% |
| $0.70$ | 2 | 3 | 0 | 5 | 0% | 60% |
| $0.80$ | 1 | 4 | 0 | 5 | 0% | 80% |

At $\tau = 0.55$, one impostor ($0.61$) sneaks in and one genuine speaker ($0.42$) is locked out. Both error rates equal 20%. That crossover error is the **Equal Error Rate (EER)**: the error where $\mathrm{FAR}(\tau) = \mathrm{FRR}(\tau)$. Lower EER means a better system.

Why not report raw accuracy? Suppose a bank gets 99 impostors for every 1 genuine user. A broken system that rejects everyone achieves 99% accuracy while locking out 100% of real customers. Reporting FAR, FRR, EER, DET curves, or minDCF avoids that trap.

<figure><svg viewBox="0 0 700 240" role="img" aria-label="Impostor and genuine score distributions with a vertical threshold showing FAR, FRR, and the EER crossover">
  <line x1="50" y1="190" x2="660" y2="190" stroke="#9691a5" stroke-width="1.5"/>
  <g transform="translate(25,0)">
    <path d="M 325.0 190.0 L 325.0 115.6 L 328.8 120.1 L 332.5 124.6 L 336.2 129.0 L 340.0 133.3 L 343.8 137.4 L 347.5 141.4 L 351.2 145.2 L 355.0 148.8 L 358.7 152.3 L 362.5 155.6 L 366.2 158.7 L 370.0 161.6 L 373.8 164.3 L 377.5 166.8 L 381.2 169.2 L 385.0 171.3 L 388.8 173.3 L 392.5 175.1 L 396.2 176.8 L 400.0 178.3 L 403.8 179.7 L 407.5 180.9 L 411.2 182.0 L 415.0 183.0 L 418.8 183.9 L 422.5 184.7 L 426.2 185.4 L 430.0 186.1 L 433.7 186.6 L 437.5 187.1 L 441.2 187.5 L 445.0 187.9 L 448.8 188.2 L 452.5 188.5 L 456.2 188.7 L 460.0 188.9 L 463.8 189.1 L 467.5 189.2 L 471.3 189.4 L 475.0 189.5 L 475.0 190.0 Z" fill="#f39a89" fill-opacity="0.42"/>
    <path d="M 175.0 190.0 L 175.0 189.5 L 178.8 189.4 L 182.5 189.2 L 186.2 189.1 L 190.0 188.9 L 193.8 188.7 L 197.5 188.5 L 201.2 188.2 L 205.0 187.9 L 208.8 187.5 L 212.5 187.1 L 216.2 186.6 L 220.0 186.1 L 223.8 185.4 L 227.5 184.7 L 231.2 183.9 L 235.0 183.0 L 238.8 182.0 L 242.5 180.9 L 246.2 179.7 L 250.0 178.3 L 253.8 176.8 L 257.5 175.1 L 261.2 173.3 L 265.0 171.3 L 268.8 169.2 L 272.5 166.8 L 276.2 164.3 L 280.0 161.6 L 283.8 158.7 L 287.5 155.6 L 291.2 152.3 L 295.0 148.8 L 298.8 145.2 L 302.5 141.4 L 306.2 137.4 L 310.0 133.3 L 313.8 129.0 L 317.5 124.6 L 321.2 120.1 L 325.0 115.6 L 325.0 190.0 Z" fill="#7fd6e0" fill-opacity="0.42"/>
    <path d="M 50.0 188.3 L 57.1 187.7 L 64.2 186.9 L 71.2 185.9 L 78.3 184.6 L 85.4 182.9 L 92.5 180.9 L 99.6 178.5 L 106.7 175.5 L 113.8 172.0 L 120.8 167.9 L 127.9 163.1 L 135.0 157.7 L 142.1 151.6 L 149.2 144.8 L 156.2 137.4 L 163.3 129.5 L 170.4 121.1 L 177.5 112.5 L 184.6 103.7 L 191.7 95.0 L 198.8 86.6 L 205.8 78.6 L 212.9 71.3 L 220.0 65.0 L 227.1 59.7 L 234.2 55.7 L 241.3 53.2 L 248.3 52.0 L 255.4 52.4 L 262.5 54.3 L 269.6 57.7 L 276.7 62.4 L 283.8 68.2 L 290.8 75.1 L 297.9 82.7 L 305.0 91.0 L 312.1 99.6 L 319.2 108.4 L 326.2 117.1 L 333.3 125.6 L 340.4 133.7 L 347.5 141.4 L 354.6 148.4 L 361.7 154.9 L 368.8 160.6 L 375.8 165.7 L 382.9 170.1 L 390.0 173.9 L 397.1 177.2 L 404.2 179.8 L 411.2 182.0 L 418.3 183.8 L 425.4 185.3 L 432.5 186.4 L 439.6 187.3 L 446.7 188.0 L 453.7 188.6 L 460.8 188.9 L 467.9 189.2 L 475.0 189.5" fill="none" stroke="#f39a89" stroke-width="2.5"/>
    <path d="M 175.0 189.5 L 182.5 189.2 L 190.0 188.9 L 197.5 188.5 L 205.0 187.9 L 212.5 187.1 L 220.0 186.1 L 227.5 184.7 L 235.0 183.0 L 242.5 180.9 L 250.0 178.3 L 257.5 175.1 L 265.0 171.3 L 272.5 166.8 L 280.0 161.6 L 287.5 155.6 L 295.0 148.8 L 302.5 141.4 L 310.0 133.3 L 317.5 124.6 L 325.0 115.6 L 332.5 106.3 L 340.0 97.0 L 347.5 88.0 L 355.0 79.5 L 362.5 71.7 L 370.0 65.0 L 377.5 59.5 L 385.0 55.4 L 392.5 52.8 L 400.0 52.0 L 407.5 52.8 L 415.0 55.4 L 422.5 59.5 L 430.0 65.0 L 437.5 71.7 L 445.0 79.5 L 452.5 88.0 L 460.0 97.0 L 467.5 106.3 L 475.0 115.6 L 482.5 124.6 L 490.0 133.3 L 497.5 141.4 L 505.0 148.8 L 512.5 155.6 L 520.0 161.6 L 527.5 166.8 L 535.0 171.3 L 542.5 175.1 L 550.0 178.3 L 557.5 180.9 L 565.0 183.0 L 572.5 184.7 L 580.0 186.1 L 587.5 187.1 L 595.0 187.9 L 602.5 188.5 L 610.0 188.9 L 617.5 189.2 L 625.0 189.5" fill="none" stroke="#7fd6e0" stroke-width="2.5"/>
    <line x1="325" y1="30" x2="325" y2="198" stroke="#c4b2ff" stroke-width="2.5"/>
    <text x="325" y="22" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">Threshold τ (EER)</text>
    <text x="230" y="42" text-anchor="middle" fill="#f39a89" font-family="inherit" font-size="15">Impostor</text>
    <text x="420" y="42" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">Genuine</text>
    <text x="292" y="176" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">FRR</text>
    <text x="358" y="176" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">FAR</text>
  </g>
  <text x="355" y="224" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Similarity score s (lower scores reject, higher scores accept)</text>
</svg><figcaption>Overlapping impostor and genuine score curves drawn as matching Gaussians. Scores at or above $\tau$ are accepted, creating FAR on the impostor tail. Scores below $\tau$ are rejected, creating FRR on the genuine tail. Moving $\tau$ left or right trades one error for the other; EER sits at the midpoint where both tail areas are equal.</figcaption></figure>

Slide the threshold in the widget below and watch FAR and FRR trade places. Then increase how well the model separates people and notice how EER shrinks.

{{widget:eer}}

### DET curve and minDCF

Because one threshold rarely suits every product, papers summarise all thresholds at once with a **DET curve (Detection Error Tradeoff)**. It plots FRR (miss rate) on the vertical axis against FAR (false alarm rate) on the horizontal axis as $\tau$ sweeps across all scores. Both axes use a normal-deviate (probit) scale rather than linear percentages. On those stretched axes, Gaussian score distributions draw nearly straight lines, and a better system lies closer to the bottom-left corner.

EER weights false accepts and false rejects equally, which is wrong for high-security banking (letting an impostor in is far worse than asking a real customer to repeat a phrase). The **Detection Cost Function (DCF)** weights both errors by their cost and by how often genuine trials occur ($P_{\text{tar}}$):

$$\mathrm{DCF}(\tau) = C_{\text{miss}}\, P_{\text{tar}}\, P_{\text{miss}}(\tau) + C_{\text{fa}}\, (1 - P_{\text{tar}})\, P_{\text{fa}}(\tau)$$

Here $C_{\text{miss}}$ is the penalty for rejecting a real user, $C_{\text{fa}}$ is the penalty for accepting an impostor, and $P_{\text{tar}}$ is the prior probability that a trial is genuine. Systems usually divide $\mathrm{DCF}(\tau)$ by the **default cost** of a trivial dummy system that always accepts or always rejects:

$$C_{\text{def}} = \min\!\bigl(C_{\text{miss}}\, P_{\text{tar}},\; C_{\text{fa}}\, (1 - P_{\text{tar}})\bigr), \qquad \mathrm{normDCF}(\tau) = \frac{\mathrm{DCF}(\tau)}{C_{\text{def}}}$$

Minimising over all thresholds gives **minDCF**. A score below $1.0$ means the system beats the dummy baseline; $0.0$ is perfect.

Compute normDCF on our same ten trials with $C_{\text{miss}} = 1$, $C_{\text{fa}} = 1$, and $P_{\text{tar}} = 0.1$ (impostors are nine times more likely than genuine users). First, $C_{\text{def}} = \min(1 \times 0.1,\; 1 \times 0.9) = 0.1$.

- At $\tau = 0.55$ (the EER threshold): $P_{\text{miss}} = 0.20$ and $P_{\text{fa}} = 0.20$, so $\mathrm{DCF} = 1(0.1)(0.20) + 1(0.9)(0.20) = 0.02 + 0.18 = 0.20$, and $\mathrm{normDCF} = 0.20 / 0.1 = 2.00$ (worse than always rejecting!).
- At $\tau = 0.70$ (stricter gate): $P_{\text{miss}} = 0.60$ and $P_{\text{fa}} = 0.00$, so $\mathrm{DCF} = 1(0.1)(0.60) + 1(0.9)(0.00) = 0.06$, and $\mathrm{normDCF} = 0.06 / 0.1 = 0.60$.

When impostors dominate, the optimal threshold shifts **higher** than the EER threshold to cut down false accepts.

:::check A voice-unlock system lowers its threshold $\tau$ so fewer real owners get rejected. What happens to FRR and FAR?
FRR decreases because more genuine scores clear the lower bar, while FAR increases because more impostor scores clear it too.
:::

:::extra Not seen in these papers: replay and deepfake attacks
Speaker verification protects identity against casual impostors, but attackers can also try **spoofing** (presentation attacks). In **ASVspoof 2019** (Wang et al., 2019), benchmarks split threats into **replay attacks** (Physical Access: playing back a recorded clip through a speaker into a microphone, leaving room and loudspeaker artefacts) and **logical-access attacks** (synthetic speech from TTS or voice conversion, often called **deepfakes**). Defending a verification system requires a separate **countermeasure** classifier trained to distinguish genuine (*bona fide*) speech from replayed or synthesised audio, often evaluated alongside verification using joint metrics.
:::

{{pyq:D23F_9}}

## Embedding-based speaker diarization and DER

Now switch from checking one claimed speaker to transcribing a meeting with no prior enrollment. **Embedding-based speaker diarization** reuses that same speaker encoder inside a five-stage pipeline:

1. **Voice Activity Detection (VAD):** drop silence, background music, and non-speech noises so later stages only see active speech.
2. **Segmentation:** slice active speech into short overlapping sliding windows (commonly $1$ to $2$ s long with a $0.25$ to $0.5$ s hop), optionally refined by speaker-change detection. Each window should be short enough to hold mostly one speaker, yet long enough to extract a stable voice embedding.
3. **Speaker embedding extraction:** run each window through a pretrained speaker encoder (such as an x-vector TDNN, d-vector, or ECAPA-TDNN) to get one fixed-length vector per window.
4. **Similarity scoring and clustering:** compute pairwise similarity (cosine or PLDA) between all window embeddings. Group similar vectors using **agglomerative hierarchical clustering (AHC)** (which starts with each window as its own cluster and merges the closest pair repeatedly) or **spectral clustering** (which groups nodes using the eigenvalues of the similarity graph). If the number of speakers is unknown, estimate it using a stopping threshold or an eigengap.
5. **Resegmentation and post-processing:** smooth out brief one-frame flips, optionally resegment boundaries using speaker models, and merge adjacent turns belonging to the same speaker label.

<figure><svg viewBox="0 0 700 220" role="img" aria-label="Five-stage embedding-based speaker diarization pipeline turning raw meeting audio into a labelled timeline">
  <defs>
    <marker id="speaker-arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/>
    </marker>
  </defs>
  <rect x="14" y="34" width="110" height="60" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="69" y="60" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">1. VAD</text>
  <text x="69" y="80" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">drop silence</text>
  <rect x="144" y="34" width="120" height="60" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="204" y="60" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">2. Segment</text>
  <text x="204" y="80" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">1 to 2 s win</text>
  <rect x="284" y="34" width="110" height="60" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5"/>
  <text x="339" y="60" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">3. Embed</text>
  <text x="339" y="80" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">x-vectors</text>
  <rect x="414" y="34" width="132" height="60" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5"/>
  <text x="480" y="60" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">4. Cluster</text>
  <text x="480" y="80" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">AHC / spectral</text>
  <rect x="566" y="34" width="120" height="60" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="626" y="60" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">5. Smooth</text>
  <text x="626" y="80" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">merge turns</text>
  <line x1="124" y1="64" x2="140" y2="64" stroke="#9691a5" stroke-width="1.8" marker-end="url(#speaker-arr2)"/>
  <line x1="264" y1="64" x2="280" y2="64" stroke="#9691a5" stroke-width="1.8" marker-end="url(#speaker-arr2)"/>
  <line x1="394" y1="64" x2="410" y2="64" stroke="#9691a5" stroke-width="1.8" marker-end="url(#speaker-arr2)"/>
  <line x1="546" y1="64" x2="562" y2="64" stroke="#9691a5" stroke-width="1.8" marker-end="url(#speaker-arr2)"/>
  <text x="20" y="140" fill="#bebaca" font-family="inherit" font-size="15">Output timeline (anonymous labels):</text>
  <rect x="20" y="156" width="210" height="36" rx="6" fill="#c4b2ff" fill-opacity="0.28" stroke="#c4b2ff" stroke-width="1.5"/>
  <text x="125" y="179" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Speaker A</text>
  <rect x="234" y="156" width="60" height="36" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.2" stroke-dasharray="4,3"/>
  <text x="264" y="179" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">sil</text>
  <rect x="298" y="156" width="186" height="36" rx="6" fill="#7fd6e0" fill-opacity="0.28" stroke="#7fd6e0" stroke-width="1.5"/>
  <text x="391" y="179" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Speaker B</text>
  <rect x="488" y="156" width="192" height="36" rx="6" fill="#c4b2ff" fill-opacity="0.28" stroke="#c4b2ff" stroke-width="1.5"/>
  <text x="584" y="179" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Speaker A</text>
</svg><figcaption>The standard five-stage embedding-based diarization pipeline. Each window receives one speaker embedding, so clusters map directly to anonymous speaker labels on the output timeline.</figcaption></figure>

### Measuring diarization quality with DER

You score a diarization timeline with **Diarization Error Rate (DER)**. First find the best one-to-one mapping between predicted anonymous labels (Cluster 1, Cluster 2) and reference speakers (Alice, Bob). Then add three kinds of time errors and divide by total reference speaker time:

$$\mathrm{DER} = \frac{T_{\text{miss}} + T_{\text{fa}} + T_{\text{conf}}}{T_{\text{total}}}$$

- $T_{\text{miss}}$ **(missed speech):** reference has speech, system predicts silence (or misses one speaker during overlap).
- $T_{\text{fa}}$ **(false alarm):** reference is silent, system predicts speech.
- $T_{\text{conf}}$ **(speaker confusion):** reference has speech from Alice, system predicts speech from Bob.
- $T_{\text{total}}$: total duration of reference speech summed across all speakers (so 2 s of two-person overlap counts as 4 s of speaker time).

Many benchmarks add a small **forgiveness collar** (often $0.25$ s around reference boundaries) so tiny timing disagreements do not dominate the score, though overlap-aware evaluations sometimes use a 0 s collar.

Try a worked timeline calculation. Reference has Alice speaking from $0$ to $10$ s ($10$ s) and Bob speaking from $8$ to $18$ s ($10$ s). That gives $T_{\text{total}} = 10 + 10 = 20$ s, including a 2 s overlap from $8$ to $10$ s. Suppose the system maps label 1 to Alice and label 2 to Bob, outputting: Alice $0$ to $9$ s, Bob $9$ to $14$ s, Alice $14$ to $15$ s, Bob $15$ to $19$ s.

| Interval | Duration | Reference active | System output | Error |
| --- | --- | --- | --- | --- |
| $0$ to $8$ s | 8 s | Alice | Alice | None |
| $8$ to $9$ s | 1 s | Alice and Bob | Alice | 1 s miss (Bob missed) |
| $9$ to $10$ s | 1 s | Alice and Bob | Bob | 1 s miss (Alice missed) |
| $10$ to $14$ s | 4 s | Bob | Bob | None |
| $14$ to $15$ s | 1 s | Bob | Alice | 1 s speaker confusion |
| $15$ to $18$ s | 3 s | Bob | Bob | None |
| $18$ to $19$ s | 1 s | Silence | Bob | 1 s false alarm |

Summing the errors gives $T_{\text{miss}} = 2$ s, $T_{\text{fa}} = 1$ s, $T_{\text{conf}} = 1$ s:

$$\mathrm{DER} = \frac{2 + 1 + 1}{20} = \frac{4}{20} = 0.20 = 20\%$$

Notice that DER can even exceed 100% if a system creates large false alarms on top of missed speech.

### The overlap weakness

Clustering forces each window into **exactly one** cluster. Real conversations interrupt constantly: when Alice and Bob talk over each other, one window mixes both voices into a hybrid embedding, and the pipeline drops at least one speaker.

:::check In the DER calculation above, why does the total reference time equal 20 s even though all speech ends at 18 s?
DER sums speech duration across each speaker separately. Alice speaks 10 s and Bob speaks 10 s, so the 2 s overlap from 8 s to 10 s contributes 2 s for Alice plus 2 s for Bob, giving $10 + 10 = 20$ s total speaker time.
:::

{{pyq:D23A_8}}

## Overlapping speech, end-to-end diarization, and PIT

Clustering handles one speaker per window, and its modules (VAD, embedding, clustering) are trained separately. **End-to-End Neural Diarization (EEND)**, introduced by Fujita et al. (2019), replaces the entire pipeline with a single neural network trained directly for diarization.

Instead of clustering embeddings, EEND treats diarization as **frame-level multi-label classification**. For $T$ audio frames and $C$ output speaker slots, the network predicts a matrix of probabilities $\hat{y}_{t,c} \in (0, 1)$, representing whether speaker slot $c$ is active at frame $t$. Because each slot uses its own **sigmoid** (not a shared softmax across speakers), two slots can both output $0.9$ at the same frame. Overlapping speech works natively.

### The label permutation problem

During training, you compare predictions $\hat{y}$ against ground-truth binary labels $y$. Here is the catch: **speaker slot numbers are arbitrary**. Suppose Alice is reference row 1 and Bob is reference row 2. Now suppose your network cleanly separates both voices, except it puts Bob in slot 1 and Alice in slot 2.

That diarization is completely exact. Yet a naive fixed binary cross-entropy (BCE) loss comparing slot 1 to Alice and slot 2 to Bob will punish every single non-overlap frame with a huge loss. The network wastes capacity trying to guess arbitrary slot order instead of tracking consistent voices.

### Permutation Invariant Training (PIT) loss

**Permutation Invariant Training (PIT)** removes that penalty. It computes the utterance-level BCE loss under every possible permutation (re-ordering) $\phi \in \mathcal{P}_C$ of the $C$ speaker slots and keeps only the **smallest** one:

$$\mathcal{L}_{\text{PIT}} = \frac{1}{TC} \min_{\phi \in \mathcal{P}_C} \sum_{t=1}^{T} \sum_{c=1}^{C} \mathrm{BCE}\!\left(y_{t,\phi(c)},\, \hat{y}_{t,c}\right)$$

where binary cross-entropy uses natural log:

$$\mathrm{BCE}(y, p) = -\bigl[y \ln p + (1 - y)\ln(1 - p)\bigr]$$

Here $\phi$ is a one-to-one mapping from output slot $c$ to reference speaker $\phi(c)$, and $\mathcal{P}_C$ is the set of all $C!$ possible mappings. Gradients backpropagate only through the winning permutation $\phi^*$.

### Worked example with overlap ($C = 2, T = 3$)

Suppose Alice (A) and Bob (B) talk across 3 frames, overlapping on frame 3:
- Ground truth $y$: $t=1$: $[1, 0]$ (A only), $t=2$: $[0, 1]$ (B only), $t=3$: $[1, 1]$ (both A and B).
- Network predictions $\hat{y}$ (clean, but swapped): $t=1$: $[0.1, 0.9]$, $t=2$: $[0.85, 0.15]$, $t=3$: $[0.8, 0.9]$.

There are $2! = 2$ permutations to check:

1. **Identity mapping** (slot 1 $\to$ A, slot 2 $\to$ B):
   - $t=1$: $\mathrm{BCE}(1, 0.1) + \mathrm{BCE}(0, 0.9) = -\ln(0.1) - \ln(0.1) = 2.3026 + 2.3026 = 4.6052$
   - $t=2$: $\mathrm{BCE}(0, 0.85) + \mathrm{BCE}(1, 0.15) = -\ln(0.15) - \ln(0.15) = 1.8971 + 1.8971 = 3.7942$
   - $t=3$: $\mathrm{BCE}(1, 0.8) + \mathrm{BCE}(1, 0.9) = -\ln(0.8) - \ln(0.9) = 0.2231 + 0.1054 = 0.3285$
   - Total $= 8.7279$, mean over $T C = 6$ entries $= 1.4547$.

2. **Swapped mapping** (slot 1 $\to$ B, slot 2 $\to$ A):
   - $t=1$: $\mathrm{BCE}(0, 0.1) + \mathrm{BCE}(1, 0.9) = -\ln(0.9) - \ln(0.9) = 0.1054 + 0.1054 = 0.2107$
   - $t=2$: $\mathrm{BCE}(1, 0.85) + \mathrm{BCE}(0, 0.15) = -\ln(0.85) - \ln(0.85) = 0.1625 + 0.1625 = 0.3250$
   - $t=3$: $\mathrm{BCE}(1, 0.8) + \mathrm{BCE}(1, 0.9) = -\ln(0.8) - \ln(0.9) = 0.2231 + 0.1054 = 0.3285$
   - Total $= 0.8643$, mean over $T C = 6$ entries $= 0.1440$.

PIT takes the minimum: $\mathcal{L}_{\text{PIT}} = \min(1.4547,\ 0.1440) = 0.1440$. (Individual rounded lines can differ in the fourth decimal place because the totals are summed before rounding.)

<figure><svg viewBox="0 0 700 245" role="img" aria-label="PIT comparing two speaker-slot permutations and keeping the lower utterance-level loss">
  <defs>
    <marker id="speaker-arr3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/>
    </marker>
    <marker id="speaker-arr3-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7fd6e0"/>
    </marker>
  </defs>
  <rect x="18" y="28" width="166" height="82" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="101" y="54" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Reference y</text>
  <text x="101" y="76" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">A: 1   0   1</text>
  <text x="101" y="98" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">B: 0   1   1</text>
  <rect x="18" y="136" width="166" height="82" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5"/>
  <text x="101" y="162" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Predicted ŷ</text>
  <text x="101" y="184" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">1: 0.1  0.85  0.8</text>
  <text x="101" y="206" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">2: 0.9  0.15  0.9</text>
  <rect x="236" y="34" width="222" height="72" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="347" y="61" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Identity: 1 to A, 2 to B</text>
  <text x="347" y="86" text-anchor="middle" fill="#f39a89" font-family="inherit" font-size="15">Mean BCE = 1.4547</text>
  <rect x="236" y="140" width="222" height="72" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
  <text x="347" y="167" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Swapped: 1 to B, 2 to A</text>
  <text x="347" y="192" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">Mean BCE = 0.1440</text>
  <line x1="184" y1="69" x2="232" y2="69" stroke="#9691a5" stroke-width="1.6" marker-end="url(#speaker-arr3)"/>
  <line x1="184" y1="176" x2="232" y2="176" stroke="#7fd6e0" stroke-width="2" marker-end="url(#speaker-arr3-hi)"/>
  <line x1="184" y1="90" x2="232" y2="156" stroke="#7fd6e0" stroke-width="1.4" stroke-dasharray="4,3"/>
  <line x1="184" y1="156" x2="232" y2="90" stroke="#9691a5" stroke-width="1.4" stroke-dasharray="4,3"/>
  <line x1="458" y1="70" x2="510" y2="108" stroke="#9691a5" stroke-width="1.6" marker-end="url(#speaker-arr3)"/>
  <line x1="458" y1="176" x2="510" y2="138" stroke="#7fd6e0" stroke-width="2" marker-end="url(#speaker-arr3-hi)"/>
  <rect x="514" y="84" width="172" height="78" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
  <text x="600" y="114" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">min(1.4547,</text>
  <text x="600" y="138" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">0.1440) = 0.1440</text>
</svg><figcaption>Utterance-level PIT tests both slot assignments across all frames together, then backpropagates only through the winning swapped permutation.</figcaption></figure>

Type different error values into the widget below and watch PIT switch which matching it keeps for training.

{{widget:pit}}

### Critical detail: utterance-level, cost $O(C!)$, and unknown speaker counts

Two practical rules matter here:
1. **Pick** $\phi$ **once per utterance, never per frame.** Frame-level permutation lets slot 1 track Alice at $t=1$ and jump to Bob at $t=2$ with zero penalty, destroying speaker consistency.
2. **Complexity grows as** $O(C!)$. Checking 2 speakers needs $2! = 2$ permutations, 3 speakers needs $6$, and 4 speakers needs $24$. By 6 speakers you already have $720$ permutations, so basic EEND works best for small $C$.

Basic EEND also fixes the maximum number of speaker slots $C$ at design time. Later models such as **EEND-EDA** (Horiguchi et al., 2020) remove that fixed cap by feeding frame embeddings into an encoder-decoder that generates a variable number of speaker **attractor** vectors and stops when the meeting runs out of speakers.

:::check Why must PIT choose the winning permutation once for the whole utterance instead of separately at each frame?
If the permutation could change at every frame, the model would incur no penalty when speakers swap output slots mid-sentence, breaking speaker consistency across the timeline.
:::

{{pyq:D23F_7}}

## What gets asked

This table covers six end terms and seven quizzes. Speaker tasks carry 2 of 50 marks in the two recent end terms (May 2025, January 2026), 22 of 160 marks in the four older end terms (2022 and 2023), and 0 marks in the seven quizzes. Because that is a small sample of papers, treat the mark totals as what appeared rather than a prediction of future exams.

| Plain-English question pattern | Where it appeared | Marks |
| --- | --- | --- |
| Deep-learning & x-vector speaker verification + error metrics | September 2023 end term (morning) | 10 |
| Permutation invariant loss in end-to-end diarization | September 2023 end term (morning) | 5 |
| Embedding-based speaker diarization pipeline | September 2023 end term (afternoon) | 5 |
| Main objective of speaker diarization (MCQ) | September 2023 end term (morning) | 2 |
| Which system fails on same sentence, identical accent (MCQ) | May 2025 end term; January 2026 end term | 1 each |

## How to write the answer

### 10-mark answer: deep learning & x-vector verification with error metrics

1. **Define speaker verification** in one line (1-to-1 accept/reject decision from an enrolled voice and a test clip).
2. **Walk through the five pipeline steps:** preprocessing (VAD, MFCC/filterbank, CMVN), embedding training with noise and reverberation augmentation, enrollment, scoring, and threshold decision ($s \ge \tau$).
3. **Draw and explain the x-vector network** (Snyder et al., 2018): frame-level TDNN layers widening context (`frame1` to `frame5`, 1500 dims), statistics pooling (mean + std dev concatenated to 3000 dims to remove variable length $T$), `segment6` (512-dim x-vector, taken before ReLU), `segment7` + softmax discarded after training.
4. **Describe the scoring backend:** centering, LDA projection, length normalisation, and PLDA log-likelihood ratio (or cosine similarity).
5. **Define all five error metrics** with formulas and the trade-off: FAR, FRR, EER ($\mathrm{FAR}=\mathrm{FRR}$), DET curve (probit axes), and minDCF (cost-weighted, normalised). Note why raw accuracy misleads on imbalanced trials.

### 5-mark answer: PIT loss in end-to-end diarization

1. **Frame EEND** as frame-level multi-label classification: $T$ frames, $C$ slots, independent sigmoid outputs $\hat{y}_{t,c} \in (0, 1)$, so overlapping speech is allowed.
2. **State the permutation problem:** anonymous slots are arbitrary, so fixed BCE unfairly penalises swapped outputs.
3. **Write the utterance-level PIT formula** ($\frac{1}{TC}\min_{\phi \in \mathcal{P}_C}\sum_t\sum_c \mathrm{BCE}(y_{t,\phi(c)},\hat{y}_{t,c})$) and define $\phi$, $\mathcal{P}_C$, and BCE.
4. **Show a 2-speaker mini-example** proving swapped outputs get low loss instead of high loss.
5. **Close with two properties:** gradients flow only through $\phi^*$, permutation is chosen once per utterance (not per frame), and complexity is $O(C!)$.

## Do not lose marks here

- **Wrong:** Speaker verification fails less than ASR when two speakers read the same sentence with identical accents. **Right:** ASR ignores speaker identity and wants the same transcript; speaker verification loses all text and accent clues and faces its hardest test.
- **Wrong:** Diarization tells you that Alice is speaking at 12 s. **Right:** Identification matches known enrolled names; diarization outputs anonymous labels like Speaker A and Speaker B ("who spoke when").
- **Wrong:** The x-vector comes from the final softmax layer. **Right:** The softmax layer is thrown away after training; the 512-dim x-vector comes from `segment6` before its ReLU nonlinearity.
- **Wrong:** Lowering the threshold $\tau$ improves both FAR and FRR. **Right:** Lowering $\tau$ reduces FRR (fewer genuine rejects) but increases FAR (more impostors accepted).
- **Wrong:** Raw accuracy is the best metric for speaker verification. **Right:** Trial pairs are usually imbalanced toward impostors; report EER, DET curve, or minDCF instead.
- **Wrong:** DER divides errors by wall-clock recording length. **Right:** DER divides $T_{\text{miss}} + T_{\text{fa}} + T_{\text{conf}}$ by total reference speaker time, counting overlapping speakers separately.
- **Wrong:** PIT picks the best speaker permutation independently at each frame. **Right:** PIT picks one best permutation for the entire utterance so speakers do not swap slots mid-sentence.

## Quick recap

- Identification (1-to-$N$, named), verification (1-to-1, accept/reject), and diarization (anonymous, "who spoke when") answer three distinct questions.
- GMM-UBM adapts a shared background model per user with MAP; i-vectors compress GMM supervectors into one total variability space ($\mathbf{M} = \mathbf{m} + \mathbf{T}\mathbf{w}$) needing channel cleanup.
- X-vectors (Snyder et al., 2018) use TDNN frame layers, statistics pooling (mean + std dev), and `segment6` (512 dims before ReLU), dropping `segment7` and softmax after training.
- Cosine similarity ignores embedding length; PLDA scores length-normalised, LDA-projected embeddings using a log-likelihood ratio.
- Lowering threshold $\tau$ cuts FRR and raises FAR; EER sits where FAR equals FRR, DET plots FRR against FAR on probit axes, and minDCF weights asymmetric costs and trial priors.
- Embedding-based diarization runs VAD, overlapping segmentation, embedding extraction, clustering (AHC or spectral), and smoothing/resegmentation, evaluated by DER.
- Single-embedding clustering breaks on overlapped speech, where two people talk at once.
- EEND outputs independent per-slot probabilities $\hat{y}_{t,c} \in (0,1)$ and trains with utterance-level PIT ($\min_{\phi \in \mathcal{P}_C}$) at $O(C!)$ cost.

## Where this comes from

- David Snyder, Daniel Garcia-Romero, Gregory Sell, Daniel Povey, and Sanjeev Khudanpur, *X-Vectors: Robust DNN Embeddings for Speaker Recognition*, ICASSP 2018: [paper](https://www.danielpovey.com/files/2018_icassp_xvectors.pdf)
- Yusuke Fujita, Naoyuki Kanda, Shota Horiguchi, Kenji Nagamatsu, and Shinji Watanabe, *End-to-End Neural Speaker Diarization with Permutation-Free Objectives*, Interspeech 2019: [paper](https://arxiv.org/abs/1909.05952)
- Shota Horiguchi, Yusuke Fujita, Shinji Watanabe, Yawen Xue, and Kenji Nagamatsu, *End-to-End Speaker Diarization for an Unknown Number of Speakers with Encoder-Decoder Based Attractors*, Interspeech 2020: [paper](https://arxiv.org/abs/2005.09921)
- Brecht Desplanques, Jenthe Thienpondt, and Kris Demuynck, *ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification*, Interspeech 2020: [paper](https://arxiv.org/abs/2005.07143)
- Xin Wang, Junichi Yamagishi, Massimiliano Todisco, et al., *ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech*, 2019: [paper](https://arxiv.org/abs/1911.01601)

## Key terms

- **Speaker identification**: Matches an utterance against $N$ enrolled speaker profiles to decide which known person is speaking.
- **Speaker verification**: Performs a 1-to-1 accept or reject check on whether a test utterance matches one claimed speaker's enrolled voice.
- **Speaker diarization**: Splits a multi-speaker recording into time segments with anonymous labels to answer who spoke when.
- **Text-independent verification**: Verifies a speaker's identity regardless of what words are spoken in enrollment and test clips.
- **Universal Background Model (UBM)**: A large GMM trained on many diverse speakers to model the general acoustic space of speech.
- **MAP adaptation**: Shifts a UBM's parameters slightly toward a specific user's short enrollment speech instead of training from scratch.
- **i-vector**: A compact vector from a single total variability space capturing both speaker identity and recording channel variation.
- **x-vector**: A 512-dimensional speaker embedding extracted from the affine output of `segment6` in a TDNN with statistics pooling.
- **Statistics pooling**: Aggregates variable-length frame features into one fixed-size vector by concatenating their temporal mean and standard deviation.
- **PLDA**: Probabilistic Linear Discriminant Analysis backend that compares embeddings via a same-speaker versus different-speaker log-likelihood ratio.
- **Cosine similarity**: Dot product of two embeddings divided by the product of their norms, measuring angle regardless of length.
- **FAR (False Acceptance Rate)**: The fraction of impostor verification trials wrongly accepted at a given threshold.
- **FRR (False Rejection Rate)**: The fraction of genuine verification trials wrongly rejected at a given threshold.
- **EER (Equal Error Rate)**: The error rate at the threshold where FAR and FRR are equal.
- **DET curve**: A plot of miss rate (FRR) against false alarm rate (FAR) on normal-deviate (probit) axes across thresholds.
- **minDCF**: The minimum cost-weighted, normalised combination of miss and false alarm rates over all thresholds.
- **Diarization Error Rate (DER)**: The sum of missed speech, false-alarm speech, and speaker-confusion durations divided by total reference speaker time.
- **Permutation Invariant Training (PIT)**: An utterance-level diarization loss that evaluates all $C!$ speaker-slot permutations and keeps only the minimum error.

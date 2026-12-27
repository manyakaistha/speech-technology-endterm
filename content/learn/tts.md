After the last lesson on codecs and discrete speech tokens, you know how to squeeze raw audio into compact symbols or neural features. Now go the other way: turning written text back into clear, natural speech. One sentence can be spoken correctly in countless ways, so mapping letters to air pressure is much harder than reading a recipe. Here you learn the full text-to-speech pipeline, why classic and autoregressive neural systems struggled with speed and alignment, how FastSpeech generates an entire mel spectrogram in parallel, how FastSpeech 2 removes the teacher model, and how neural vocoders turn spectrograms back into waveforms.

:::pre Before you start
- Source, filter, pitch ($F_0$), voiced vs unvoiced sounds, phonemes, and prosody from [How people make and hear speech](learn-speech.html).
- Spectrograms, frame length, hop size, and mel spectrograms from [Spectrograms and MFCCs](learn-features.html).
- Hidden Markov models and state-duration modelling from [Hidden Markov models](learn-hmm.html).
- Word error rate (WER) and edit distance from [Building a classic speech recogniser](learn-asr.html).
- Recurrent encoder-decoder models and soft attention from [RNNs, LSTMs and attention](learn-rnn.html).
- Multi-head self-attention, positional encoding, residual connections, and LayerNorm from [Transformers](learn-transformers.html).
- 1-D convolutions, kernel size, channels, and receptive fields from [CNNs for speech](learn-cnn.html).
:::

## Why one sentence has many correct recordings

Try reading the sentence "I read the book" out loud twice. The first time, say it as if it happened yesterday; the second time, say it as a present habit. The letters are identical, yet the vowel in "read" changes sound completely. Even when the pronunciation is fixed, two people (or the same person on two mornings) produce different pitch contours, pauses, speeds, and loudness.

This is the **one-to-many mapping problem** in **text-to-speech (TTS)** synthesis. Automatic speech recognition (ASR) maps many different waveforms to one transcript. TTS has the harder reverse job: one short text string maps to many valid acoustic waveforms. If a neural network averages across all those valid ways to speak a sentence, the output sounds flat, muffled, or robotic.

To make the job manageable, almost every TTS system breaks text-to-speech into three parts:

1. **Text front end.** Clean and convert written text into pronounceable units.
   - **Text normalisation** turns written shorthand into spoken words: `"Dr. Smith paid USD 12.50 at 5:30"` becomes `"doctor smith paid twelve dollars fifty cents at five thirty"`.
   - **Grapheme-to-phoneme (G2P)** converts letters (**graphemes**) into pronunciation symbols (**phonemes**) using a pronunciation dictionary (lexicon) plus a fallback model for unfamiliar names or words. For example, `speech` becomes `s p iy ch`.
   - **Prosody** covers rhythm, stress, pitch melody ($F_0$), loudness, and pauses. Punctuation hints at prosody, though the model still has to infer natural phrasing.
2. **Acoustic model.** Map the phoneme sequence into a compact time-frequency representation, usually an **80-bin mel spectrogram**. A mel spectrogram has far fewer numbers than a raw waveform (roughly 80 to 86 frames per second instead of 22,050 samples per second) and keeps the vocal-tract shape and loudness cues that define words.
3. **Vocoder.** Convert the mel spectrogram back into a raw time-domain audio waveform that a speaker can play.

Suppose a sentence lasts 2 seconds at a sample rate of 22,050 Hz with a mel hop size of 256 samples. Compare how many raw audio samples the vocoder has to produce against how many mel frames the acoustic model has to produce:

- Raw samples: $2 \times 22{,}050 = 44{,}100$ samples.
- Mel frame step (hop duration): $\frac{256}{22{,}050} \approx 0.01161\text{ s} = 11.61\text{ ms}$.
- Mel frame rate: $\frac{22{,}050}{256} \approx 86.13\text{ frames/s}$.
- Total mel frames for 2 seconds: $\frac{44{,}100}{256} \approx 172$ frames (about 256 times fewer time steps than raw samples).

Splitting TTS into an acoustic model plus a vocoder lets the acoustic model work at about 80 to 86 steps per second instead of tens of thousands.

:::check Why is "text to speech" described as a one-to-many mapping problem, and what happens if a model handles it by averaging?
One written sentence can be spoken with many valid pitches, speeds, pauses, accents, and voices. Averaging across conflicting valid outputs blurs sharp acoustic details and produces flat, robotic, or muffled speech.
:::

## Earlier TTS: stitching clips and HMMs

Before deep neural networks dominated TTS, engineers relied on two main families. Understanding them shows why neural TTS was such a leap, and why older ideas like duration modelling came back inside FastSpeech.

**Concatenative synthesis** (especially **unit-selection synthesis**) records a large database of real speech from one voice actor and slices it into short audio units (phonemes, diphones covering half of one phone to half of the next, or syllables). At synthesis time, the system searches the database for a sequence of recorded clips that:
- match the target phonemes and prosody (low **target cost**), and
- join smoothly at the boundaries without sudden pitch or energy jumps (low **concatenation cost**).

A classic Viterbi-style search finds the lowest-cost chain of clips and stitches them together. When the right clip exists in the database, the speech sounds very natural because it is real human audio. When the database lacks a rare word or emotion, the joins pop or click audibly. Changing the speaker means recording a brand-new multi-hour studio database.

**Statistical parametric speech synthesis (SPSS)**, most famously **HMM-based TTS (HTS)**, went the other way. Instead of storing waveforms, it trains an HMM per context-dependent phoneme (like the triphones from [Building a classic speech recogniser](learn-asr.html)) to predict probability distributions of acoustic parameters: spectral envelope, pitch ($F_0$), and state duration. At synthesis time, the model generates a smooth sequence of parameters and feeds them into a classic source-filter vocoder.

| Method | What it stores | Main strength | Main weakness |
| --- | --- | --- | --- |
| Concatenative (unit selection) | Real recorded audio clips | Crisp, human-like segments when matched | Audible join glitches; huge database; rigid voice |
| HMM-based (HTS) | Small parameter distributions | Tiny footprint; smooth; easy voice/rate tweaks | Over-smoothed, buzzy, robotic sound |
| Neural TTS | Learned network weights | High naturalness; flexible end-to-end training | Needs data and GPU compute; alignment challenges |

Notice how both older families already treated **duration** explicitly (either picking clips of a certain length or sampling HMM state durations). That exact idea returns in modern non-autoregressive neural TTS.

:::check A small smart-home speaker has only 20 MB of storage and must sound smooth even on brand-new street names, though slightly robotic is acceptable. Between unit selection and HMM-based TTS, which fits better?
HMM-based TTS (HTS) fits better. It stores compact statistical parameters rather than a large library of recorded clips, so it fits in small memory and generalises smoothly to unseen phoneme combinations without audible clip-join glitches.
:::

## Autoregressive neural TTS and why it breaks

Early neural TTS replaced hand-crafted HMMs with an **autoregressive** encoder-decoder model with soft attention, just like the sequence-to-sequence models in [RNNs, LSTMs and attention](learn-rnn.html). A landmark example is **Tacotron 2** (Shen et al., 2018), which maps character embeddings straight to 80-bin mel spectrograms:

1. An **encoder** passes character embeddings through convolutional layers and a bidirectional LSTM.
2. A **decoder** RNN generates one mel-spectrogram frame $y_t$ at a time. At step $t$, the previous frame $y_{t-1}$ passes through a small 2-layer ReLU **pre-net** (256 units each), feeds into the decoder RNN, and queries the encoder via attention.
3. A **stop token** head applies a sigmoid to the decoder state and attention context to predict the probability that the sentence is finished. Generation stops at the first frame where that probability crosses $0.5$.
4. A modified **WaveNet** neural vocoder turns the mel spectrogram into a 24 kHz waveform.

Standard content-based attention can jump forward or backward when two words share similar letters. Tacotron 2 reduced that risk with **location-sensitive attention**, which extends additive attention by feeding cumulative attention weights from all earlier decoder steps (processed by 32 1-D convolution filters of length 31) into the next step's score. That nudges the model to march steadily forward through the text.

Even with location-sensitive attention, **autoregressive** generation has three serious weaknesses:

- **Slow inference.** Because frame $y_t$ depends on frame $y_{t-1}$, the decoder cannot compute all frames at once on a GPU. A 5-second utterance with 400 mel frames requires 400 sequential decoder steps.
- **Unreliable alignment (robustness errors).** Soft attention is only a soft weighted average at runtime; nothing strictly forces it to visit every phoneme exactly once. On tricky inputs (single letters, spelled words, repeated digits, or very long sentences), the attention can lose its place and cause **skipped words**, **repeated words**, or **runaway generation** (babbling when the stop token fails to trigger).
- **Exposure bias (train-test mismatch).** During training, the decoder usually receives the true previous mel frame (**teacher forcing**). At test time, it receives its own predicted previous frame. Small prediction errors pile up step after step.

The FastSpeech paper (Ren et al., 2019) tested Tacotron 2 and an autoregressive **Transformer TTS** model on 50 especially hard sentences (spellings, repeated numbers, long sentences). Here is Table 3 from that paper (counting at most one error per sentence per error type):

| System | Sentences with repeats | Sentences with skips | Error sentences (of 50) | Error rate |
| --- | --- | --- | --- | --- |
| Tacotron 2 | 4 | 11 | 12 | 24% |
| Transformer TTS | 7 | 15 | 17 | 34% |
| FastSpeech 1 | 0 | 0 | 0 | 0% |

Replacing autoregressive step-by-step decoding with a parallel model that explicitly assigns every phoneme a duration fixed both the speed bottleneck and the alignment failures.

:::check Explain exposure bias in an autoregressive TTS decoder in two sentences.
During training, the decoder receives the ground-truth previous mel frame as input (teacher forcing), so errors never accumulate. At inference time, it feeds on its own earlier predicted frames, so small mistakes compound across the sentence.
:::

## FastSpeech: generating all mel frames in parallel

**FastSpeech** (Ren et al., 2019) is a **non-autoregressive** acoustic model: given a phoneme sequence, it produces all frames of the mel spectrogram in **parallel** in one forward pass. Because there is no frame-by-frame loop and no runtime encoder-decoder attention matrix, it removes both sequential latency and attention-induced skips and repeats.

Look at the complete pipeline of **FastSpeech 1**:

1. Convert input text into a sequence of $m$ **phonemes** (using a vocabulary of 51 symbols including punctuation in FastSpeech 1).
2. Embed each phoneme into a vector and add sinusoidal **positional encodings** from [Transformers](learn-transformers.html), because self-attention has no built-in sense of order.
3. Pass the sequence through an **FFT Encoder**: a stack of $N$ **Feed-Forward Transformer (FFT) blocks** producing hidden vectors $\mathcal{H}_{\text{pho}} = [h_1, h_2, \dots, h_m]$.
4. Feed those vectors into a **Duration Predictor** (which predicts how many mel frames $d_i$ each phoneme lasts) and a **Length Regulator** (which repeats each $h_i$ exactly $d_i$ times to produce an expanded sequence of length $n = \sum_{i=1}^m d_i$).
5. Add positional encodings to the expanded sequence and pass all $n$ frames **in parallel** through an **FFT Decoder** (another stack of $N$ FFT blocks).
6. Apply a final **linear layer** to map each frame's hidden vector into an **80-dimensional mel spectrogram**.
7. Pass the mel spectrogram to a separate **neural vocoder** (WaveGlow in FastSpeech 1) to generate the raw audio waveform.

<figure><svg viewBox="0 0 700 302" role="img" aria-label="FastSpeech 1 architecture diagram from phonemes to waveform">
  <defs>
    <marker id="tts-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/>
    </marker>
    <marker id="tts-arr-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/>
    </marker>
    <marker id="tts-arr-sec" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7fd6e0"/>
    </marker>
  </defs>
  <rect x="18" y="26" width="110" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="73" y="51" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Phonemes</text>
  <text x="73" y="71" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">m symbols</text>
  <rect x="156" y="26" width="118" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="215" y="51" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Embed + PE</text>
  <text x="215" y="71" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">pos. encoding</text>
  <rect x="302" y="26" width="136" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="370" y="51" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">FFT Encoder</text>
  <text x="370" y="71" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">6 blocks</text>
  <rect x="470" y="26" width="198" height="58" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
  <text x="569" y="51" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">Length Regulator</text>
  <text x="569" y="71" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">expand m to n frames</text>
  <line x1="128" y1="55" x2="152" y2="55" stroke="#9691a5" stroke-width="1.8" marker-end="url(#tts-arr)"/>
  <line x1="274" y1="55" x2="298" y2="55" stroke="#9691a5" stroke-width="1.8" marker-end="url(#tts-arr)"/>
  <line x1="438" y1="55" x2="466" y2="55" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#tts-arr-hi)"/>
  <rect x="108" y="124" width="212" height="56" rx="8" fill="#24222e" stroke="#9691a5" stroke-width="1.4" stroke-dasharray="5 4"/>
  <text x="214" y="148" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Teacher attn (train only)</text>
  <text x="214" y="168" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">target d_i, log MSE loss</text>
  <rect x="378" y="124" width="192" height="56" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.6"/>
  <text x="474" y="148" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">Duration Predictor</text>
  <text x="474" y="168" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">2x Conv1D + Linear</text>
  <path d="M 370 84 L 370 104 L 424 104 L 424 120" fill="none" stroke="#9691a5" stroke-width="1.6" marker-end="url(#tts-arr)"/>
  <line x1="320" y1="152" x2="374" y2="152" stroke="#9691a5" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#tts-arr)"/>
  <path d="M 520 124 L 520 88" fill="none" stroke="#7fd6e0" stroke-width="1.8" marker-end="url(#tts-arr-sec)"/>
  <text x="582" y="110" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">scaled d_i</text>
  <path d="M 668 55 L 686 55 L 686 202 L 72 202 L 72 224" fill="none" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#tts-arr-hi)"/>
  <rect x="14" y="228" width="116" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="72" y="253" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">PE + FFT Dec</text>
  <text x="72" y="273" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">6 blocks</text>
  <rect x="148" y="228" width="94" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="195" y="253" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Linear</text>
  <text x="195" y="273" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">80 mel bins</text>
  <rect x="260" y="228" width="140" height="58" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.6"/>
  <text x="330" y="253" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">Mel Spectrogram</text>
  <text x="330" y="273" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">n x 80 (parallel)</text>
  <rect x="418" y="228" width="152" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="494" y="253" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Vocoder</text>
  <text x="494" y="273" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">WaveGlow / GAN</text>
  <rect x="588" y="228" width="96" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="636" y="253" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Wave</text>
  <text x="636" y="273" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">audio</text>
  <line x1="130" y1="257" x2="144" y2="257" stroke="#9691a5" stroke-width="1.8" marker-end="url(#tts-arr)"/>
  <line x1="242" y1="257" x2="256" y2="257" stroke="#9691a5" stroke-width="1.8" marker-end="url(#tts-arr)"/>
  <line x1="400" y1="257" x2="414" y2="257" stroke="#9691a5" stroke-width="1.8" marker-end="url(#tts-arr)"/>
  <line x1="570" y1="257" x2="584" y2="257" stroke="#9691a5" stroke-width="1.8" marker-end="url(#tts-arr)"/>
</svg><figcaption>Overall architecture of FastSpeech 1. Dashed elements are used only during training to supervise phoneme durations; a separate neural vocoder converts the mel spectrogram into audio.</figcaption></figure>

### Inside the Feed-Forward Transformer (FFT) block

A standard Transformer encoder block from [Transformers](learn-transformers.html) has two sub-layers: multi-head self-attention, followed by a position-wise dense feed-forward network (FFN). That dense FFN looks at **one position at a time**; it mixes channels at frame $t$ without seeing frame $t-1$ or $t+1$.

Speech is tightly continuous across neighbours. Adjacent phonemes blend through coarticulation, and adjacent mel frames share smooth formant tracks. FastSpeech's **FFT block** replaces the plain dense FFN with a **2-layer 1-D convolution** network with a **ReLU** activation between the two layers, wrapped in a residual connection and **LayerNorm**.

<figure><svg viewBox="0 0 700 318" role="img" aria-label="Comparison between a standard Transformer block and a FastSpeech FFT block">
  <defs>
    <marker id="tts-up" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/>
    </marker>
    <marker id="tts-up-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/>
    </marker>
  </defs>
  <text x="175" y="25" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16">Standard Transformer block</text>
  <text x="525" y="25" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="16">FastSpeech FFT block</text>
  <line x1="350" y1="14" x2="350" y2="296" stroke="#4b475c" stroke-width="1.4" stroke-dasharray="5 5"/>
  <rect x="75" y="46" width="210" height="40" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="180" y="71" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Add &amp; LayerNorm</text>
  <rect x="75" y="106" width="210" height="40" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="180" y="131" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">2-layer dense FFN</text>
  <rect x="75" y="166" width="210" height="40" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="180" y="191" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Add &amp; LayerNorm</text>
  <rect x="75" y="226" width="210" height="40" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="180" y="251" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Multi-head self-attention</text>
  <line x1="180" y1="226" x2="180" y2="210" stroke="#9691a5" stroke-width="1.6" marker-end="url(#tts-up)"/>
  <line x1="180" y1="166" x2="180" y2="150" stroke="#9691a5" stroke-width="1.6" marker-end="url(#tts-up)"/>
  <line x1="180" y1="106" x2="180" y2="90" stroke="#9691a5" stroke-width="1.6" marker-end="url(#tts-up)"/>
  <path d="M 180 278 L 180 270" fill="none" stroke="#9691a5" stroke-width="1.6" marker-end="url(#tts-up)"/>
  <path d="M 180 274 L 46 274 L 46 186 L 71 186" fill="none" stroke="#9691a5" stroke-width="1.4" marker-end="url(#tts-up)"/>
  <path d="M 180 158 L 46 158 L 46 66 L 71 66" fill="none" stroke="#9691a5" stroke-width="1.4" marker-end="url(#tts-up)"/>
  <text x="180" y="303" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Looks at 1 position at a time</text>
  <rect x="425" y="46" width="210" height="40" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="530" y="71" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Add &amp; LayerNorm</text>
  <rect x="425" y="106" width="210" height="40" rx="7" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
  <text x="530" y="131" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">2-layer 1D Conv + ReLU</text>
  <rect x="425" y="166" width="210" height="40" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="530" y="191" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Add &amp; LayerNorm</text>
  <rect x="425" y="226" width="210" height="40" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="530" y="251" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">Multi-head self-attention</text>
  <line x1="530" y1="226" x2="530" y2="210" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#tts-up-hi)"/>
  <line x1="530" y1="166" x2="530" y2="150" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#tts-up-hi)"/>
  <line x1="530" y1="106" x2="530" y2="90" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#tts-up-hi)"/>
  <path d="M 530 278 L 530 270" fill="none" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#tts-up-hi)"/>
  <path d="M 530 274 L 396 274 L 396 186 L 421 186" fill="none" stroke="#9691a5" stroke-width="1.4" marker-end="url(#tts-up)"/>
  <path d="M 530 158 L 396 158 L 396 66 L 421 66" fill="none" stroke="#9691a5" stroke-width="1.4" marker-end="url(#tts-up)"/>
  <text x="530" y="303" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">Blends local neighbours (k = 3 in FS1)</text>
</svg><figcaption>FastSpeech replaces the position-wise feed-forward network inside each Transformer block with a 2-layer 1-D convolution (with ReLU, residual connection, and LayerNorm) to model tight local dependencies between adjacent phonemes and mel frames.</figcaption></figure>

In the original **FastSpeech 1** paper (arXiv:1905.09263, Section 4.2):
- Both the encoder and decoder use $N = 6$ FFT blocks.
- Hidden dimension is **384**, with **2 attention heads**.
- The two 1-D convolutions inside each FFT block both have **kernel size 3**: layer 1 widens channels $384 \to 1536$ (followed by ReLU), and layer 2 projects back $1536 \to 384$.

Check the weight count inside one block (ignoring biases): a dense FFN ($384 \to 1536 \to 384$) has $384 \times 1536 + 1536 \times 384 = 1{,}179{,}648$ weights. Replacing it with kernel-size-3 1-D convolutions multiplies the weight count by $3$: $3 \times 1{,}179{,}648 = 3{,}538{,}944$ weights. That extra local filter capacity lets self-attention focus on long-range phrasing while the convolutions smooth local transitions. (Later, in **FastSpeech 2**'s own comparison table, both FastSpeech and FastSpeech 2 were re-configured with 4 blocks, hidden size 256, kernel size 9, and filter size 1024; always note which version a number belongs to.)

:::check Why does a FastSpeech FFT block use 1-D convolutions instead of a plain position-wise dense FFN?
A dense FFN processes each time step alone, ignoring neighbouring positions. A 1-D convolution mixes adjacent phonemes (coarticulation) and adjacent mel frames (smooth acoustic transitions) directly inside every block.
:::

## Duration predictor and length regulator

Parallel generation runs straight into a shape mismatch. A sentence with $m = 10$ phonemes might last $n = 150$ mel frames ($n \gg m$). An autoregressive model figures out when to switch from phoneme 1 to phoneme 2 while generating frames one by one. A parallel decoder cannot wait; it needs to know the exact output length $n$ and which phoneme owns every single frame **before** decoding begins.

FastSpeech solves this with two small modules sitting between the FFT encoder and the FFT decoder:

1. **Duration Predictor.** Stacked on top of the phoneme encoder's output vectors $h_1, \dots, h_m$, it predicts one scalar **phoneme duration** $d_i$ per phoneme (how many mel frames that phoneme should cover). In FastSpeech 1, it is a **2-layer 1-D convolution** (kernel size 3, $384 \to 384$ channels), each layer followed by **ReLU**, **LayerNorm**, and **dropout**, plus a final **linear layer** outputting one number per phoneme.
   - Instead of predicting $d_i$ directly, it predicts $\log d_i$ (the natural log). Raw phoneme durations are skewed right (most phones are short, a few vowels or pauses are long), so taking the log makes the target distribution closer to a bell curve and prevents large values from dominating the squared error.
2. **Length Regulator.** Given the phoneme hidden sequence $\mathcal{H}_{\text{pho}} = [h_1, h_2, \dots, h_m]$, the predicted duration sequence $\mathcal{D} = [d_1, d_2, \dots, d_m]$, and a positive **length factor** $\alpha$, the Length Regulator repeats each vector $h_i$ exactly $\operatorname{round}(\alpha \cdot d_i)$ times and concatenates the copies:

$$\mathcal{H}_{\text{mel}} = \mathcal{LR}(\mathcal{H}_{\text{pho}}, \mathcal{D}, \alpha), \qquad n = \sum_{i=1}^{m} \operatorname{round}(\alpha \cdot d_i)$$

The factor $\alpha$ controls **speaking speed** explicitly without retraining:
- $\alpha = 1.0$: normal speed.
- $\alpha > 1.0$: longer durations, **slower** speech.
- $\alpha < 1.0$: shorter durations, **faster** speech.

Because pitch and vocal-tract timbre live inside the hidden vectors and the decoder rather than the frame count, scaling $\alpha$ changes speaking rate with almost unchanged pitch. You can even insert or lengthen a pause by changing the duration of a silence token.

### Worked example: expanding a 4-phoneme word

Picture the word "maps" as four phoneme vectors $[h_1, h_2, h_3, h_4]$ corresponding to `m ae p s`. Suppose the Duration Predictor outputs $\mathcal{D} = [3, 5, 2, 4]$ mel frames, and each mel frame steps by $12.5\text{ ms}$ ($80\text{ frames/s}$).

- At $\alpha = 1.0$ (normal):
  - Counts: $[3, 5, 2, 4]$
  - Total frames: $3 + 5 + 2 + 4 = 14\text{ frames}$
  - Total duration: $14 \times 12.5 = 175.0\text{ ms}$
  - Sequence: $[h_1, h_1, h_1,\; h_2, h_2, h_2, h_2, h_2,\; h_3, h_3,\; h_4, h_4, h_4, h_4]$
- At $\alpha = 0.6$ (faster):
  - Scaled: $[3(0.6),\, 5(0.6),\, 2(0.6),\, 4(0.6)] = [1.8,\, 3.0,\, 1.2,\, 2.4]$
  - Rounded: $[2, 3, 1, 2]$
  - Total: $2 + 3 + 1 + 2 = 8\text{ frames} = 8 \times 12.5 = 100.0\text{ ms}$
- At $\alpha = 1.4$ (slower):
  - Scaled: $[3(1.4),\, 5(1.4),\, 2(1.4),\, 4(1.4)] = [4.2,\, 7.0,\, 2.8,\, 5.6]$
  - Rounded: $[4, 7, 3, 6]$
  - Total: $4 + 7 + 3 + 6 = 20\text{ frames} = 20 \times 12.5 = 250.0\text{ ms}$

Notice that two adjacent copies of $h_2$ start out identical inside $\mathcal{H}_{\text{mel}}$, yet they do **not** turn into identical mel frames. Adding **positional encodings** before the FFT decoder tells the decoder which copy is frame 1 of the vowel and which is frame 5, so it can draw a smooth onset, middle, and fade-out.

```python
phonemes = ["m", "ae", "p", "s"]
durations = [3, 5, 2, 4]
for alpha in (0.6, 1.0, 1.4):
    counts = [round(d * alpha) for d in durations]
    expanded = [p for p, c in zip(phonemes, counts) for _ in range(c)]
    print(f"alpha={alpha}: {len(expanded):2d} frames -> {' '.join(expanded)}")
```

Output:
```text
alpha=0.6:  8 frames -> m m ae ae ae p s s
alpha=1.0: 14 frames -> m m m ae ae ae ae ae p p s s s s
alpha=1.4: 20 frames -> m m m m ae ae ae ae ae ae ae p p p s s s s s s
```

<figure><svg viewBox="0 0 700 258" role="img" aria-label="Length regulator expanding four phoneme vectors at alpha 0.6, 1.0, and 1.4">
  <defs>
    <marker id="tts-dn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/>
    </marker>
  </defs>
  <rect x="132" y="16" width="90" height="44" rx="7" fill="#24222e" stroke="#c4b2ff" stroke-width="1.6"/>
  <text x="177" y="36" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">h1 (m)</text>
  <text x="177" y="53" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">d = 3</text>
  <rect x="242" y="16" width="90" height="44" rx="7" fill="#24222e" stroke="#7fd6e0" stroke-width="1.6"/>
  <text x="287" y="36" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">h2 (ae)</text>
  <text x="287" y="53" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">d = 5</text>
  <rect x="352" y="16" width="90" height="44" rx="7" fill="#24222e" stroke="#c4b2ff" stroke-width="1.6"/>
  <text x="397" y="36" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">h3 (p)</text>
  <text x="397" y="53" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">d = 2</text>
  <rect x="462" y="16" width="90" height="44" rx="7" fill="#24222e" stroke="#7fd6e0" stroke-width="1.6"/>
  <text x="507" y="36" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">h4 (s)</text>
  <text x="507" y="53" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">d = 4</text>
  <line x1="177" y1="60" x2="150" y2="108" stroke="#9691a5" stroke-width="1.5" marker-end="url(#tts-dn)"/>
  <line x1="287" y1="60" x2="250" y2="108" stroke="#9691a5" stroke-width="1.5" marker-end="url(#tts-dn)"/>
  <line x1="397" y1="60" x2="337.5" y2="108" stroke="#9691a5" stroke-width="1.5" marker-end="url(#tts-dn)"/>
  <line x1="507" y1="60" x2="412.5" y2="108" stroke="#9691a5" stroke-width="1.5" marker-end="url(#tts-dn)"/>
  <text x="16" y="135" fill="#eeedf3" font-family="inherit" font-size="15">alpha = 1.0</text>
  <text x="16" y="153" fill="#bebaca" font-family="inherit" font-size="15">14 frames</text>
  <rect x="114" y="114" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="139" y="114" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="164" y="114" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="189" y="114" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="214" y="114" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="239" y="114" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="264" y="114" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="289" y="114" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="314" y="114" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="339" y="114" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="364" y="114" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="389" y="114" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="414" y="114" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="439" y="114" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <text x="476" y="137" fill="#bebaca" font-family="inherit" font-size="15">175 ms (normal)</text>
  <text x="16" y="185" fill="#eeedf3" font-family="inherit" font-size="15">alpha = 0.6</text>
  <text x="16" y="203" fill="#bebaca" font-family="inherit" font-size="15">8 frames</text>
  <rect x="114" y="164" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="139" y="164" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="164" y="164" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="189" y="164" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="214" y="164" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="239" y="164" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="264" y="164" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="289" y="164" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <text x="330" y="187" fill="#bebaca" font-family="inherit" font-size="15">100 ms (faster)</text>
  <text x="16" y="235" fill="#eeedf3" font-family="inherit" font-size="15">alpha = 1.4</text>
  <text x="16" y="253" fill="#bebaca" font-family="inherit" font-size="15">20 frames</text>
  <rect x="114" y="214" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="139" y="214" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="164" y="214" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="189" y="214" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="214" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="239" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="264" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="289" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="314" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="339" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="364" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="389" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="414" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="439" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="464" y="214" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="489" y="214" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="514" y="214" width="22" height="34" rx="4" fill="#c4b2ff" fill-opacity="0.32" stroke="#c4b2ff" stroke-width="1.2"/>
  <rect x="539" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="564" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <rect x="589" y="214" width="22" height="34" rx="4" fill="#7fd6e0" fill-opacity="0.3" stroke="#7fd6e0" stroke-width="1.2"/>
  <text x="622" y="237" fill="#bebaca" font-family="inherit" font-size="15">250 ms</text>
</svg><figcaption>The Length Regulator copies each phoneme vector according to its rounded scaled duration. Every frame is ready before the decoder begins, so all frames decode in parallel. Time uses 12.5 ms per frame.</figcaption></figure>

:::check A word has 3 phonemes with predicted durations `[2, 6, 3]`. If the length factor is $\alpha = 1.2$, how many mel frames go into the FFT decoder, and how long is the output at 12.5 ms per frame?
Scaling gives $[2.4, 7.2, 3.6]$, which rounds to $[2, 7, 4]$. That totals $2 + 7 + 4 = 13$ frames, or $13 \times 12.5 = 162.5\text{ ms}$.
:::

Try changing the length factor $\alpha$ in the widget below from $1$ to $2$ and then to $0.5$, and watch how every sound's block strip stretches or shrinks while the total frame count is known before decoding starts.

{{widget:lengthreg}}

## Training FastSpeech 1 with a teacher, and how FastSpeech 2 improves it

There is one big catch in training **FastSpeech 1**: ordinary TTS datasets contain `(text, audio)` pairs, **not** ground-truth phoneme durations. To get target durations $d_i$ for training the Duration Predictor, FastSpeech 1 uses a **teacher-student** pipeline:

1. **Train an autoregressive Transformer TTS teacher** (same parameter scale: 6 encoder layers, 6 decoder layers, using 1-D convolutions instead of dense FFNs) on the training pairs.
2. **Extract phoneme durations from the teacher's attention matrix.** A multi-head Transformer has several decoder-to-encoder attention heads, and not all of them move diagonally from left to right. FastSpeech 1 scores each head with a **focus rate** $F$:

$$F = \frac{1}{S} \sum_{s=1}^{S} \max_{1 \le t \le T} a_{s,t}$$

Here $S$ is the number of mel frames (rows), $T$ is the number of phonemes (columns), and $a_{s,t}$ is the attention weight from mel frame $s$ to phoneme $t$. A sharp head puts nearly all weight on one phoneme per frame, giving a large $F$. Pick the head with the largest $F$, then count how many mel frames put their largest weight on phoneme $i$:

$$d_i = \sum_{s=1}^{S} \bigl[\arg\max_{t} a_{s,t} = i\bigr]$$

Here the bracket equals $1$ when the condition holds and $0$ otherwise. Notice $\sum_i d_i = S$, so every frame belongs to exactly one phoneme.

3. **Sequence-level knowledge distillation.** Instead of training FastSpeech 1 on the noisy, highly varied real recordings directly, the teacher generates synthetic mel spectrograms for every training sentence. FastSpeech 1 trains on `(source phonemes, teacher-generated mel spectrograms)`. That simplifies the output distribution and makes the one-to-many mapping easier for a parallel model to learn.
4. **Losses and inference.** During training, the **true** (teacher-extracted) durations expand the encoder states inside the Length Regulator, while the Duration Predictor is trained jointly using **MSE loss in the log domain** against $\ln d_i$. The mel decoder is supervised against the teacher's distilled mel spectrograms (FastSpeech 1 pairs this distillation target with reconstruction loss such as L1/MAE or MSE; FastSpeech 2 explicitly uses MAE loss). At **inference** time, the teacher is thrown away: the trained Duration Predictor predicts durations, and the pretrained vocoder turns the mel output into audio.

### Worked example: picking a teacher head and computing duration MSE

Suppose a teacher produces two attention heads for $S = 6$ mel frames and $T = 3$ phonemes (`s`, `i`, `t`). Each row sums to $1.00$:

- **Head A (sharp):** `[0.85, 0.10, 0.05]`, `[0.75, 0.20, 0.05]`, `[0.10, 0.80, 0.10]`, `[0.05, 0.70, 0.25]`, `[0.05, 0.75, 0.20]`, `[0.05, 0.10, 0.85]`
  - Row maxima: $0.85 + 0.75 + 0.80 + 0.70 + 0.75 + 0.85 = 4.70$
  - Focus rate: $F_A = 4.70 / 6 \approx 0.7833$
  - Winning phoneme column per row ($\arg\max$): `[0, 0, 1, 1, 1, 2]`
  - Extracted durations: $d = [2, 3, 1]$ (checks out: $2 + 3 + 1 = 6$)
- **Head B (blurry):** `[0.45, 0.30, 0.25]`, `[0.35, 0.40, 0.25]`, `[0.40, 0.30, 0.30]`, `[0.25, 0.45, 0.30]`, `[0.25, 0.30, 0.45]`, `[0.20, 0.35, 0.45]`
  - Row maxima: $0.45 + 0.40 + 0.40 + 0.45 + 0.45 + 0.45 = 2.60$
  - Focus rate: $F_B = 2.60 / 6 \approx 0.4333$
  - Winning columns: `[0, 1, 0, 1, 2, 2]` (jumps backward from phoneme 1 to 0!)

Head A wins easily ($0.7833 > 0.4333$), so FastSpeech 1 uses $d = [2, 3, 1]$.

Now compute the **log-domain MSE loss** for a Duration Predictor on our earlier 4-phoneme word `maps` with target durations $d = [3, 5, 2, 4]$ and predicted log-durations $\hat{\ell} = [1.00, 1.50, 0.90, 1.20]$ (natural log):

| Phoneme | Target $d_i$ | $\ln d_i$ | Pred $\hat{\ell}_i$ | Error $\hat{\ell}_i - \ln d_i$ | Squared error |
| --- | --- | --- | --- | --- | --- |
| `m` | 3 | 1.0986 | 1.00 | $-0.0986$ | 0.0097 |
| `ae` | 5 | 1.6094 | 1.50 | $-0.1094$ | 0.0120 |
| `p` | 2 | 0.6931 | 0.90 | $+0.2069$ | 0.0428 |
| `s` | 4 | 1.3863 | 1.20 | $-0.1863$ | 0.0347 |

Sum of squared errors $= 0.0097 + 0.0120 + 0.0428 + 0.0347 = 0.0992$.
Divide by 4 phonemes: $\text{MSE} = 0.0992 / 4 = \mathbf{0.0248}$.
Converting predictions back with $\exp(\hat{\ell}_i)$ gives roughly $[2.72, 4.48, 2.46, 3.32]$ frames, which round to $[3, 4, 2, 3]$.

In the FastSpeech 1 paper (Table 2, LJSpeech dataset), generating the mel spectrogram took **0.025 s** vs **6.735 s** for autoregressive Transformer TTS (a $269.40\times$ speedup). Including the WaveGlow vocoder, end-to-end audio synthesis took **0.180 s** vs **6.895 s** (a $38.30\times$ speedup as reported in Table 2).

### How FastSpeech 2 improves on FastSpeech 1

FastSpeech 1's teacher-student distillation worked, yet it had two drawbacks: training the teacher first was slow and complicated, and the teacher's simplified mel spectrograms lost subtle acoustic detail. **FastSpeech 2** (Ren et al., 2020) solved both issues by training directly on **real ground-truth mel spectrograms** (optimised with **MAE / L1 loss**) and replacing the single duration module with a **Variance Adaptor**:

| Feature | FastSpeech 1 (2019) | FastSpeech 2 (2020) |
| --- | --- | --- |
| Training targets | Distilled mel spectrograms from teacher | Real ground-truth mel spectrograms (MAE loss) |
| Duration source | Teacher attention head (max focus rate $F$) | **Montreal Forced Aligner (MFA)** on real audio |
| Extra prosody inputs | Duration only | **Variance Adaptor**: duration, **pitch** ($F_0$), **energy** |
| Pitch & energy modelling | Implicit in decoder | Pitch via CWT/iCWT + 256 log bins; energy via STFT L2 norm + 256 bins (MSE losses) |
| Training pipeline | Two-stage (train teacher, then student) | Single-stage ($3\times$ faster training reported) |
| Direct waveform variant | Always needs separate vocoder | Also introduces **FastSpeech 2s** (text to wave directly) |
| Reported paper config | 6 FFT blocks, dim 384, Conv1D $k=3$, 1536 inner | Table 7: 4 FFT blocks, dim 256, Conv1D $k=9$, 1024 inner |

:::check A teacher attention head has 4 mel frames and 2 phonemes, with weights `[0.9, 0.1]`, `[0.6, 0.4]`, `[0.2, 0.8]`, `[0.1, 0.9]`. Compute its focus rate $F$ and the extracted durations.
Row maxima are $0.9, 0.6, 0.8, 0.9$, summing to $3.2$. The focus rate is $F = 3.2 / 4 = 0.80$. Winning columns are `[0, 0, 1, 1]`, giving durations $[2, 2]$.
:::

{{pyq:D23A_9}}

## Turning a mel spectrogram back into sound

FastSpeech stops at the mel spectrogram. You cannot send a mel spectrogram straight to headphones for two reasons: the mel filterbank compresses frequency bins together, and taking the magnitude spectrogram throws away **phase**. Rebuilding a crisp, natural waveform from a mel spectrogram is the job of a **neural vocoder**.

Three families dominate neural vocoding:

- **Autoregressive (WaveNet, van den Oord et al., 2016).** Predicts one raw audio sample at a time conditioned on all earlier samples (originally over 8-bit $\mu$-law quantised levels) using **dilated causal convolutions** from [CNNs for speech](learn-cnn.html). Quality was a huge breakthrough over older buzz-noise vocoders, yet sample-by-sample decoding at 22,050 samples per second is slow.
- **Flow-based (WaveGlow, Prenger et al., 2018).** FastSpeech 1 paired its mel output with WaveGlow, a **normalising flow** that transforms random noise into a waveform in parallel through invertible layers, trained with a single maximum-likelihood loss. It ran far faster than WaveNet (over 500 kHz on a V100 GPU in the paper).
- **GAN-based (HiFi-GAN, Kong et al., 2020).** A fully convolutional generator upsamples the mel spectrogram via transposed convolutions and multi-receptive field fusion (MRF). Two types of discriminators force realism:
  - a **Multi-Period Discriminator (MPD)** that reshapes the 1-D waveform by prime periods `[2, 3, 5, 7, 11]` to inspect repeating sinusoidal pitch cycles, and
  - a **Multi-Scale Discriminator (MSD)** that inspects the waveform at multiple pooled resolutions to catch long-term structure.

HiFi-GAN reported generating 22.05 kHz audio $167.9\times$ **faster than real time** on a single V100 GPU while reaching MOS close to human speech.

| Vocoder family | Example | Generation | Key trade-off |
| --- | --- | --- | --- |
| Autoregressive | WaveNet | One sample at a time | Very natural; slow at inference |
| Flow-based | WaveGlow | Parallel (invertible) | Fast and single loss; large model |
| GAN-based | HiFi-GAN | Parallel (adversarial) | Very fast and high quality; trickier GAN training |

:::check Why does HiFi-GAN use a Multi-Period Discriminator (MPD) in addition to a Multi-Scale Discriminator (MSD)?
Speech contains repeating sinusoidal pitch cycles and harmonics. Reshaping the 1-D waveform by distinct periods `[2, 3, 5, 7, 11]` lets the MPD check periodic regularity directly, while the MSD checks consecutive long-term waveform patterns across scales.
:::

## Measuring TTS quality and two related tasks

You cannot score a TTS system by subtracting the predicted waveform from a recording, because a perfectly natural reading with slightly different timing or pitch would look "wrong" sample by sample. Two complementary evaluations are used instead.

**Mean Opinion Score (MOS)** measures **subjective naturalness**. Human listeners rate each audio clip on a 5-point scale (1 = bad, 5 = excellent), and researchers report the average with a **95% confidence interval**. Here are the LJSpeech MOS results from **FastSpeech 2** Table 1 (all neural models paired with Parallel WaveGAN): ground-truth recordings scored $4.30 \pm 0.07$, ground-truth mel through the vocoder scored $3.92 \pm 0.08$, Tacotron 2 scored $3.70 \pm 0.08$, Transformer TTS scored $3.72 \pm 0.07$, FastSpeech 1 scored $3.68 \pm 0.09$, **FastSpeech 2 scored** $3.83 \pm 0.08$, and FastSpeech 2s scored $3.71 \pm 0.09$. (Notice MOS scores only compare fairly inside the *same* listening test and vocoder; in FastSpeech 1's own test with WaveGlow, ground truth was $4.41$ and FastSpeech 1 was $3.84$.)

**Round-trip (closed-loop) evaluation** measures **intelligibility** automatically: feed text into **TTS**, then feed the generated audio into **ASR** to get text back. Because both ends of the loop are text strings, the metric that directly compares them is **Word Error Rate (WER)** from [Building a classic speech recogniser](learn-asr.html):

$$\text{WER} = \frac{S + D + I}{N}$$

Here $S$ is substitutions, $D$ is deletions, $I$ is insertions, and $N$ is the number of words in the original input text. Suppose you feed `"turn off the kitchen light please"` ($N = 6$ words) into TTS, and ASR transcribes `"turn of the kitchen light"`. That has $S = 1$ (`off` $\to$ `of`), $D = 1$ (`please` dropped), and $I = 0$:

$$\text{WER} = \frac{1 + 1 + 0}{6} = \frac{2}{6} \approx 33.3\%$$

A low round-trip WER proves that an ASR model can still understand the words. It does **not** prove the voice sounds natural, expressive, or like a specific speaker; prosody and audio quality still require listening tests like MOS. (Audio metrics such as SNR require a reference waveform, and perplexity only checks if a sentence sounds grammatically fluent, not whether it matches the input text.)

:::extra Two close cousins of TTS
**Voice conversion (VC)** changes *who* is speaking in an audio clip while keeping *what* was said (linguistic content) and often its timing and prosody. Unlike TTS, its input is speech, not text. **Singing voice synthesis (SVS)** goes from lyrics **plus a musical score** (exact target notes/pitches and beat durations) to a sung waveform, so pitch and duration follow the melody instead of free speech prosody. Neither appeared in these exam papers.
:::

:::check A TTS model achieves a round-trip WER of 1% under a strong ASR system. Can you conclude the synthesized voice sounds natural and matches the target speaker?
No. Low round-trip WER only shows the words survived the loop intelligibly for the ASR model. A robotic voice or the wrong speaker can still achieve very low WER, so naturalness and voice similarity need separate checks such as MOS.
:::

## What gets asked

This table covers six end terms and seven quizzes. That is a small sample for TTS (10 of 160 marks in the four older 2022–2023 end terms, 0 of 50 in the May 2025 and January 2026 end terms, and 0 marks in the seven quizzes), so do not treat past frequency alone as a ranking of importance.

| Question pattern | Appeared in | Marks |
| --- | --- | --- |
| Explain the FastSpeech TTS system in detail | September 2023 end term, afternoon | 10 |

## How to write the answer

For a 10-mark descriptive question explaining **FastSpeech**, draw a clean block diagram and fill in these eight numbered points:

1. **Motivation (what goes wrong without it).** State that autoregressive TTS (Tacotron 2, Transformer TTS) generates one mel frame at a time conditioned on the previous frame. This causes slow inference on long sentences, alignment errors (**skipped words, repeated words**, runaway generation), and exposure bias (teacher forcing during training vs own predictions at test time).
2. **High-level architecture.** Name it as a **non-autoregressive** parallel acoustic model: phoneme embeddings + positional encoding $\to$ **FFT Encoder** $\to$ **Length Regulator** (guided by a **Duration Predictor**) $\to$ positional encoding $\to$ **FFT Decoder** $\to$ linear layer $\to$ **80-bin mel spectrogram** $\to$ separate **neural vocoder** (e.g., WaveGlow or HiFi-GAN) to waveform.
3. **Feed-Forward Transformer (FFT) block.** State what is inside each block: multi-head self-attention + residual/LayerNorm, followed by a **2-layer 1-D convolution** network with ReLU + residual/LayerNorm instead of a plain dense FFN. Explain *why*: 1-D convolutions capture tight local dependencies between neighbouring phonemes and mel frames.
4. **Length mismatch & Duration Predictor.** Note that $m$ phonemes must expand to $n \gg m$ mel frames. Describe the Duration Predictor (2-layer 1-D Conv + ReLU + LayerNorm + dropout + linear layer) predicting each phoneme's frame count $d_i$ in the **log domain**.
5. **Length Regulator & speed control.** Write $\mathcal{H}_{\text{mel}} = \mathcal{LR}(\mathcal{H}_{\text{pho}}, \mathcal{D}, \alpha)$: repeat each phoneme vector $h_i$ exactly $\operatorname{round}(\alpha d_i)$ times so total length $n = \sum_i d_i$. State that $\alpha > 1$ slows speech, $\alpha < 1$ speeds it up, with nearly unchanged pitch. Give one tiny 3- or 4-phoneme example.
6. **Training via teacher distillation (FastSpeech 1).** Explain that there are no ground-truth phoneme durations in raw datasets, so FastSpeech 1 trains an autoregressive Transformer TTS teacher, chooses the most diagonal attention head (largest focus rate $F$), extracts hard durations $d_i$ by counting frames whose argmax points to phoneme $i$, trains the Duration Predictor with **log-domain MSE loss**, and supervises the mel decoder with **sequence-level knowledge distillation** from teacher-generated mel spectrograms.
7. **Vocoder step.** Explicitly note that FastSpeech outputs a **mel spectrogram**, not raw audio; a separate neural vocoder turns the mel spectrogram into a playable waveform.
8. **Benefits & brief FastSpeech 2 note.** Mention parallel mel speedup ($269.40\times$ mel, $38.30\times$ end-to-end with WaveGlow in the paper), elimination of skips/repeats on hard sentences, and explicit speed control. Add one sentence distinguishing FastSpeech 2 (replaces teacher distillation with MFA forced alignment, ground-truth mel with MAE loss, and adds pitch and energy predictors in a Variance Adaptor).

## Do not lose marks here

- **Wrong:** "FastSpeech generates the raw audio waveform directly." **Right:** FastSpeech (1 and 2) generates an **80-bin mel spectrogram**; a separate **vocoder** (WaveGlow, HiFi-GAN, etc.) generates the waveform. (Only the direct-waveform variant **FastSpeech 2s** skips the separate mel vocoder.)
- **Wrong:** "The FFT block stands for Fast Fourier Transform." **Right:** Inside FastSpeech, **FFT** stands for **Feed-Forward Transformer**.
- **Wrong:** "Increasing the length factor $\alpha > 1$ makes speech faster." **Right:** $\alpha$ multiplies phoneme durations, so $\alpha > 1$ produces *more* frames and **slower** speech, while $\alpha < 1$ produces **faster** speech.
- **Wrong:** "FastSpeech 1 trains with Montreal Forced Aligner durations plus pitch and energy predictors." **Right:** That is **FastSpeech 2**. FastSpeech 1 uses teacher-attention durations and sequence-level knowledge distillation from an autoregressive Transformer TTS teacher.
- **Wrong:** "The Duration Predictor predicts raw durations with cross-entropy." **Right:** It predicts durations in the **log domain** and is trained with **MSE loss**.
- **Wrong:** "Because the Length Regulator repeats $h_i$ identically, all frames of one phoneme come out identical." **Right:** **Positional encodings** added before the FFT decoder differentiate the repeated copies so the decoder produces smooth onset-to-offset trajectories.
- **Wrong:** "Low round-trip WER (text $\to$ TTS $\to$ ASR $\to$ text) proves high naturalness." **Right:** It only proves **intelligibility** to the ASR model; naturalness requires subjective evaluation such as **MOS**.

## Quick recap

- TTS is a **one-to-many mapping**: one text has many valid pronunciations, pitches, speeds, and voices.
- Modern pipelines split the task into **text front end** (normalisation, G2P, prosody), **acoustic model** (phonemes $\to$ mel spectrogram), and **vocoder** (mel spectrogram $\to$ waveform).
- Concatenative synthesis stitches recorded clips (natural but rigid); HMM-based synthesis (HTS) generates smooth parameters (compact but buzzy).
- Autoregressive neural TTS (Tacotron 2, Transformer TTS) suffers from **slow frame-by-frame inference**, **attention skips/repeats**, and **exposure bias**.
- **FastSpeech 1** generates all mel frames in **parallel** using **FFT blocks** (multi-head self-attention + 2-layer 1-D Conv + ReLU + residual + LayerNorm).
- A **Duration Predictor** predicts each phoneme's log-duration (MSE loss), and a **Length Regulator** repeats each phoneme vector $\operatorname{round}(\alpha d_i)$ times to resolve length mismatch and control speaking speed.
- FastSpeech 1 learns durations from an autoregressive teacher's sharpest attention head (max focus rate $F$) and uses sequence-level knowledge distillation; **FastSpeech 2** replaces distillation with MFA alignments, ground-truth mel targets (MAE loss), and a **Variance Adaptor** adding pitch and energy.
- Neural vocoders invert mel spectrograms to audio: autoregressive (WaveNet), flow-based (WaveGlow), and GAN-based (HiFi-GAN with MPD and MSD).
- Evaluate **naturalness** with human **MOS** and closed-loop **intelligibility** with round-trip **WER**.

## Where this comes from

- Yi Ren, Yangjun Ruan, Xu Tan, Tao Qin, Sheng Zhao, Zhou Zhao, Tie-Yan Liu, *FastSpeech: Fast, Robust and Controllable Text to Speech*, 2019, [arXiv:1905.09263](https://arxiv.org/abs/1905.09263).
- Yi Ren, Chenxu Hu, Xu Tan, Tao Qin, Sheng Zhao, Zhou Zhao, Tie-Yan Liu, *FastSpeech 2: Fast and High-Quality End-to-End Text to Speech*, 2020 (v8 revised 2022), [arXiv:2006.04558](https://arxiv.org/abs/2006.04558).
- Jonathan Shen et al., *Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions* (Tacotron 2), 2018, [arXiv:1712.05884](https://arxiv.org/abs/1712.05884).
- Aaron van den Oord et al., *WaveNet: A Generative Model for Raw Audio*, 2016, [arXiv:1609.03499](https://arxiv.org/abs/1609.03499).
- Ryan Prenger, Rafael Valle, Bryan Catanzaro, *WaveGlow: A Flow-based Generative Network for Speech Synthesis*, 2018, [arXiv:1811.00002](https://arxiv.org/abs/1811.00002).
- Jungil Kong, Jaehyeon Kim, Jaekyoung Bae, *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis*, 2020, [arXiv:2010.05646](https://arxiv.org/abs/2010.05646).

## Key terms

- **One-to-many mapping**: The TTS challenge that one written sentence corresponds to many valid spoken waveforms differing in pitch, timing, loudness, and voice.
- **Text normalisation**: Converting written forms such as abbreviations, numbers, and symbols into full spoken words before pronunciation lookup.
- **Grapheme-to-phoneme (G2P)**: Translating written letters (graphemes) into the sequence of phoneme symbols representing how a word is pronounced.
- **Acoustic model (TTS)**: The stage that converts linguistic units such as phonemes into an intermediate time-frequency target like a mel spectrogram.
- **Vocoder**: The stage that converts an acoustic representation such as a mel spectrogram back into a playable time-domain audio waveform.
- **Concatenative synthesis**: Classic TTS that selects and stitches together short recorded speech clips from a large speaker database.
- **HMM-based synthesis (HTS)**: Classic statistical parametric TTS that predicts acoustic parameters from context-dependent HMM distributions.
- **Location-sensitive attention**: An attention mechanism used in Tacotron 2 that incorporates cumulative past attention weights to encourage monotonic forward alignment.
- **Exposure bias**: The train-test mismatch in autoregressive decoders trained with ground-truth previous frames (teacher forcing) but evaluated on their own predictions.
- **Non-autoregressive TTS**: A synthesis model such as FastSpeech that generates all output mel-spectrogram frames in parallel rather than sequentially.
- **Feed-Forward Transformer (FFT) block**: A FastSpeech building block combining multi-head self-attention with a 2-layer 1-D convolution network, ReLU, residuals, and LayerNorm.
- **Duration Predictor**: A small 1-D convolutional module trained with log-domain MSE loss to predict how many mel frames each phoneme lasts.
- **Length Regulator**: The FastSpeech module that expands each phoneme hidden vector by its rounded scaled duration to match the target mel-spectrogram length.
- **Length factor**: A positive scalar multiplier $\alpha$ applied to predicted phoneme durations to slow speech ($\alpha > 1$) or speed it up ($\alpha < 1$).
- **Focus rate**: A score measuring how concentrated an attention head's weights are on one phoneme per frame so FastSpeech 1 can pick a diagonal teacher alignment.
- **Variance Adaptor**: The FastSpeech 2 module between encoder and decoder that injects duration, pitch, and energy predictors and embeddings.
- **Mean Opinion Score (MOS)**: A subjective human evaluation average on a 1-to-5 scale measuring perceived speech naturalness with a confidence interval.
- **Round-trip WER**: The word error rate between the original input text and the transcript produced by running TTS followed by ASR.

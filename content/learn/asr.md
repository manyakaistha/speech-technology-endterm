After [building Hidden Markov Models](learn-hmm.html), you can score a sequence of frames with a chain of hidden states, absorb variable sound durations with self-loops, and find the best state path with Viterbi decoding. You also have Gaussian mixtures inside each state to score continuous acoustic vectors. What is still missing is the bridge from hidden sound states to real English sentences. A phone does not emit state numbers; it needs words, pronunciations, context-dependent sound units, a rule for which word sequences sound like real language, and a fair way to measure mistakes. Here you assemble a full classical **automatic speech recognition (ASR)** system, build an N-gram language model by hand, and compute **Word Error Rate (WER)** from an edit-distance table.

:::pre Before you start
- Bayes' rule, conditional probability, probability chain rule, natural logs, and `argmax`: [Maths you need first](learn-foundations.html).
- Phonemes, coarticulation, and why sounds change duration: [How people make and hear speech](learn-speech.html).
- Frame extraction and MFCC feature vectors: [Spectrograms and MFCCs](learn-features.html).
- Gaussian Mixture Models (GMMs) and mixtures of bells: [K-means, Gaussians and GMMs](learn-gmm.html).
- Markov chains, self-loops, Viterbi decoding, and log-domain scores: [Hidden Markov models](learn-hmm.html).
:::

## The Bayes view: splitting listening from language

**The problem.** Raw speech sounds are often ambiguous. When someone says "ice cream" quickly in a noisy room, the waveform sounds nearly identical to "I scream". An acoustic matcher that listens only to the audio frequencies has no reason to know which phrase a speaker is more likely to mean.

**The idea.** Treat speech recognition as a noisy-channel puzzle. Imagine a speaker chose a sentence $W$ inside their head, and their mouth plus the room turned it into a list of acoustic feature vectors $X$ (such as MFCCs). To recover $W$ from $X$, you combine two separate experts: one that judges how well the audio matches each candidate sentence, and another that judges how likely that sentence is in the language itself.

**The mechanism.** Write $X = (x_1, x_2, \dots, x_T)$ for the sequence of $T$ acoustic feature vectors, and $W = (w_1, w_2, \dots, w_M)$ for a candidate sequence of $M$ words. You want the word sequence $\hat{W}$ with the highest posterior probability given the audio:

$$\hat{W} = \arg\max_{W} P(W \mid X).$$

Applying Bayes' rule flips the conditioning direction:

$$\hat{W} = \arg\max_{W} \frac{P(X \mid W)\, P(W)}{P(X)}.$$

Here $P(X)$ is the probability of observing the audio regardless of which sentence was spoken. Because $X$ is fixed while you compare different candidate sentences $W$, the denominator $P(X)$ is the same positive constant for every candidate. Dividing every score by the same positive number never changes which candidate wins, so you drop it:

$$\hat{W} = \arg\max_{W} \underbrace{P(X \mid W)}_{\text{acoustic model}}\, \underbrace{P(W)}_{\text{language model}}.$$

This equation defines the architecture of every classical recogniser. Four distinct modules cooperate inside it:

1. **Acoustic model (AM):** supplies $P(X \mid W)$. In a classical **GMM-HMM** recogniser, this role is split cleanly in two:
   - The **Hidden Markov Model (HMM)** handles **time and state transitions**. It tracks the order of sound states over frames and uses self-loops to model sounds spoken slowly or quickly.
   - The **Gaussian Mixture Model (GMM)** handles **continuous acoustic emissions**. Because an MFCC vector $x_t \in \mathbb{R}^d$ is a continuous list of real numbers rather than a discrete coin flip, each HMM state $s_j$ evaluates a weighted sum of $K$ Gaussian densities:
     $$b_j(x_t) = \sum_{k=1}^{K} \pi_{jk}\,\mathcal{N}(x_t \mid \mu_{jk}, \Sigma_{jk}),$$
     where $\pi_{jk}$ is the mixture weight (with $\sum_k \pi_{jk} = 1$), $\mu_{jk}$ is the mean vector, and $\Sigma_{jk}$ is the covariance matrix of component $k$ in state $j$. A mixture of Gaussians fits multiple speakers, accents, and microphones much better than a single bell curve.
2. **Pronunciation lexicon:** bridges words and sounds by listing the phoneme sequence for every word in the vocabulary.
3. **Language model (LM):** supplies the prior probability $P(W)$ of each word sequence, before listening to any audio.
4. **Decoder (search):** uses the lexicon to chain phoneme HMMs into word sequences and runs Viterbi search to find the $\hat{W}$ that maximises the combined score.

In practice, multiplying hundreds of small probabilities underflows floating-point arithmetic, so the decoder works in natural logs:

$$\hat{W} = \arg\max_{W} \bigl[\ln P(X \mid W) + \ln P(W)\bigr].$$

Parameters of the GMM-HMM are trained jointly with **Expectation-Maximisation** (the Baum-Welch algorithm described in [Hidden Markov models](learn-hmm.html)), while the LM is counted separately from large text corpora.

<figure><svg viewBox="0 0 700 325" role="img" aria-label="Diagram of a classical HMM-GMM speech recogniser showing waveform, features, acoustic model with HMM and GMM, pronunciation lexicon, language model, and decoder combining scores into text.">
<defs>
<marker id="asr-arrow1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/></marker>
<marker id="asr-arrow1p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/></marker>
</defs>
<rect x="14" y="138" width="112" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="70" y="163" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Waveform</text>
<text x="70" y="182" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">audio signal</text>
<rect x="160" y="138" width="114" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="217" y="163" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Features</text>
<text x="217" y="182" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">MFCCs (X)</text>
<line x1="126" y1="167" x2="158" y2="167" stroke="#9691a5" stroke-width="1.8" marker-end="url(#asr-arrow1)"/>
<rect x="308" y="20" width="222" height="78" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="419" y="45" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Acoustic model</text>
<text x="419" y="66" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">HMM (time) + GMM (frames)</text>
<text x="419" y="86" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">scores P(X | W)</text>
<rect x="308" y="128" width="222" height="78" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="419" y="153" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Decoder (search)</text>
<text x="419" y="174" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Viterbi over word graph</text>
<text x="419" y="194" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">argmax P(X | W) P(W)</text>
<rect x="284" y="236" width="128" height="68" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.6"/>
<text x="348" y="264" fill="#7fd6e0" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Lexicon</text>
<text x="348" y="285" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">word to phones</text>
<rect x="428" y="236" width="142" height="68" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.6"/>
<text x="499" y="264" fill="#7fd6e0" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Language model</text>
<text x="499" y="285" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">scores P(W)</text>
<line x1="274" y1="167" x2="306" y2="167" stroke="#9691a5" stroke-width="1.8" marker-end="url(#asr-arrow1)"/>
<line x1="419" y1="98" x2="419" y2="126" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#asr-arrow1p)"/>
<line x1="348" y1="236" x2="348" y2="208" stroke="#9691a5" stroke-width="1.8" marker-end="url(#asr-arrow1)"/>
<line x1="490" y1="236" x2="490" y2="208" stroke="#9691a5" stroke-width="1.8" marker-end="url(#asr-arrow1)"/>
<rect x="574" y="138" width="112" height="58" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="630" y="163" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Best text</text>
<text x="630" y="182" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">words Ŵ</text>
<line x1="530" y1="167" x2="572" y2="167" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#asr-arrow1p)"/>
</svg><figcaption>How the four parts of a classical recogniser meet inside the decoder to pick the word sequence with the highest product $P(X \mid W)\, P(W)$.</figcaption></figure>

**Worked example.** First, compare two candidate phrases for one recording $X$. Suppose the acoustic model slightly favours "I scream", while the language model strongly favours "ice cream":

- **"ice cream"**: $P(X \mid W) = 0.0040$, $P(W) = 0.0012$.
  Product: $0.0040 \times 0.0012 = 4.8 \times 10^{-6}$.
  Log score: $\ln(0.0040) + \ln(0.0012) = -5.5215 + (-6.7254) = -12.2469$.
- **"I scream"**: $P(X \mid W) = 0.0050$, $P(W) = 0.0002$.
  Product: $0.0050 \times 0.0002 = 1.0 \times 10^{-6}$.
  Log score: $\ln(0.0050) + \ln(0.0002) = -5.2983 + (-8.5172) = -13.8155$.

The decoder picks **"ice cream"** because its combined score is $4.8$ times larger ($-12.2469 > -13.8155$).

Second, look inside a single 1-D GMM emission at feature value $x_t = 1.5$ with two unit-variance Gaussians: component 1 has weight $\pi_1 = 0.6$, mean $\mu_1 = 1.0$, variance $\sigma_1^2 = 1.0$; component 2 has weight $\pi_2 = 0.4$, mean $\mu_2 = 3.0$, variance $\sigma_2^2 = 1.0$.

- $\mathcal{N}(1.5 \mid 1.0, 1.0) = \frac{1}{\sqrt{2\pi}} e^{-(1.5 - 1.0)^2 / 2} = 0.3989 \times e^{-0.125} = 0.3521$.
- $\mathcal{N}(1.5 \mid 3.0, 1.0) = \frac{1}{\sqrt{2\pi}} e^{-(1.5 - 3.0)^2 / 2} = 0.3989 \times e^{-1.125} = 0.1295$.
- Emission density: $b_j(1.5) = 0.6(0.3521) + 0.4(0.1295) = 0.2113 + 0.0518 = 0.2630$ (rounded from unrounded intermediates).

Notice this is a probability *density*, not a discrete probability, so its value can even exceed $1$ when variance is very small.

:::check A candidate sentence has $P(X \mid W) = 0.01$ and $P(W) = 0.002$. A second candidate has $P(X \mid W) = 0.004$ and $P(W) = 0.01$. If $P(X) = 0.0001$, which sentence wins, and does changing $P(X)$ affect your choice?
The first scores $0.01 \times 0.002 = 2 \times 10^{-5}$. The second scores $0.004 \times 0.01 = 4 \times 10^{-5}$. The second wins. Changing $P(X)$ divides both scores by the same positive constant, so the winner stays the second sentence.
:::

{{pyq:D23A_7}}

## The pronunciation lexicon and three-state phones

**The problem.** English has tens of thousands of words, and new names appear every day. If you tried to train one separate HMM for every whole word in a dictionary, rare words like "chrysalis" would never have enough training recordings, and you could not recognise any word missing from your audio dataset.

**The idea.** Break every word into a short sequence of reusable building blocks called **phonemes** (the distinct sound units of a language, typically around 40 to 50 in English). A **pronunciation lexicon** (or pronunciation dictionary) works like a lookup table connecting spelling to sound sequences.

**The mechanism.** Every entry in the lexicon maps a word to one or more phoneme sequences, for example:

- `pin -> /p/ /ih/ /n/`
- `tomato -> /t/ /ah/ /m/ /aa/ /t/ /ow/`
- `tomato -> /t/ /ah/ /m/ /ey/ /t/ /ow/` (second accepted pronunciation)

Words share the same underlying phoneme models. Training recordings of "pin", "map", and "apple" all contribute data to the single acoustic model for `/p/`. Even a brand-new word can be recognised as soon as you add one line to the lexicon.

Inside each phoneme, the acoustics do not stay constant from start to finish. A spoken phone normally passes through three distinct phases:
1. **Onset (state 1):** transitioning in from the previous sound.
2. **Steady middle (state 2):** the core target posture of the mouth.
3. **Offset (state 3):** transitioning out toward the next sound.

For that reason, classical ASR represents each phone as a **tri-state (3-state) left-to-right HMM**. Each state has a self-loop (stay in the same phase for another frame) and a forward transition (move to the next phase). Backward arrows are forbidden because a sound does not run in reverse.

To model a whole word, the recogniser looks up the word in the lexicon and concatenates the 3-state HMMs of its phonemes end to end. If a word has $L$ phonemes and each phoneme has $3$ emitting states, the word HMM has $3L$ emitting states.

**Worked example.** Consider the word `"pin"` with lexicon entry `/p/ /ih/ /n/`.

- Number of phonemes: $L = 3$.
- Each phoneme gets a 3-state left-to-right HMM:
  - `/p/`: states $p_1 \to p_2 \to p_3$
  - `/ih/`: states $ih_1 \to ih_2 \to ih_3$
  - `/n/`: states $n_1 \to n_2 \to n_3$
- Total emitting HMM states for `"pin"`: $3 \times 3 = 9$ states.

If someone speaks `"pin"` over 18 frames, the Viterbi path must start in $p_1$, finish in $n_3$, and step through every state in order while staying in self-loops whenever a phase lasts longer than one frame. For instance, the vowel `/ih/` might absorb 10 of the 18 frames while the short burst of `/p/` takes only 3 frames.

:::check A lexicon lists the word "plan" as `/p/ /l/ /ae/ /n/` (4 phonemes). If each phoneme uses a 3-state left-to-right HMM, how many emitting states make up "plan", and can the model spend 2 frames in state 1 and 0 frames in state 2?
There are $4 \times 3 = 12$ emitting states. In a standard left-to-right HMM without skip transitions, every emitting state must be visited at least once, so spending 0 frames in state 2 is impossible. Only a model that explicitly adds skip arrows can jump over a state.
:::

{{pyq:M25Q2_2}}

## From monophones to triphones and state tying

**The problem.** A **monophone** models each phoneme identically regardless of its neighbours. Yet human articulators move with inertia and blend adjacent sounds together (**coarticulation**, covered in [How people make and hear speech](learn-speech.html)). The `/p/` in "pin" (lips already spread for a front vowel) sounds measurably different from the `/p/` in "pool" (lips already puckered for a back vowel). A single `/p/` GMM has to smear both shapes together into one blurry distribution.

**The idea.** Give each phoneme its own specialised model for every pair of left and right neighbours. That context-dependent unit is a **triphone**.

**The mechanism.** Write a triphone as `L-P+R`, meaning centre phoneme `P` immediately preceded by left phoneme `L` and followed by right phoneme `R`. At the start and end of a word or utterance, insert a silence symbol `/sil/` so the first and last phonemes still have neighbours.

Exam questions love to test whether you confuse **triphone** with **tri-state**. Keep them completely separate:

- **Triphone** names the *sound unit* (context: left neighbour + centre + right neighbour).
- **Tri-state** names the *HMM topology* (time: 3 sequential states per unit).

They are independent choices. You can build 3-state monophones, or 3-state triphones (the classical ASR standard).

Now count the models in a language with $N$ phonemes:

- **Monophone models across the language:** $N$. With 3 states per model, that is $3N$ states.
- **Triphone models for one fixed centre phoneme `P`:** choose any of the $N$ phonemes for `L` and any of the $N$ phonemes for `R`. Repeating a phoneme is allowed (for example across word boundaries, such as "six **s**ongs" or "ba**d** **d**og"). So one centre phoneme has:
  $$\text{Triphones for one phoneme} = N \times N = N^2.$$
- **Triphone models across the entire language:** repeat for all $N$ centre phonemes:
  $$\text{Triphones in the language} = N \times N \times N = N^3.$$
- **HMM states across the language (3 states each):** $3N^3$.

That cubic explosion creates severe data sparsity. Many valid triphones occur only once or twice in hundreds of hours of recordings, so their GMMs cannot be estimated reliably. Classical ASR solves this with **decision-tree state tying**. Linguists ask yes/no phonetic questions (for example, "Is the left neighbour a nasal?" or "Is the right neighbour a front vowel?") at each branch of a decision tree. All triphone states that land in the same leaf share (tie) one pooled GMM, giving each tied state (sometimes called a **senone**) plenty of training frames while preserving context detail.

<figure><svg viewBox="0 0 700 282" role="img" aria-label="Diagram distinguishing triphones from tri-state HMMs using the word pin padded with silence, expanding into three context-dependent phones and nine sequential HMM states.">
<defs>
<marker id="asr-arrow2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/></marker>
</defs>
<text x="350" y="26" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">Padded phoneme sequence for "pin":   /sil/  -  /p/  -  /ih/  -  /n/  -  /sil/</text>
<rect x="26" y="50" width="194" height="52" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.7"/>
<text x="123" y="74" fill="#c4b2ff" font-family="inherit" font-size="16" font-weight="600" text-anchor="middle">sil-p+ih</text>
<text x="123" y="94" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">left sil, right ih</text>
<rect x="253" y="50" width="194" height="52" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.7"/>
<text x="350" y="74" fill="#c4b2ff" font-family="inherit" font-size="16" font-weight="600" text-anchor="middle">p-ih+n</text>
<text x="350" y="94" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">left p, right n</text>
<rect x="480" y="50" width="194" height="52" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.7"/>
<text x="577" y="74" fill="#c4b2ff" font-family="inherit" font-size="16" font-weight="600" text-anchor="middle">ih-n+sil</text>
<text x="577" y="94" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">left ih, right sil</text>
<line x1="123" y1="102" x2="123" y2="144" stroke="#9691a5" stroke-width="1.5" stroke-dasharray="4 4"/>
<line x1="350" y1="102" x2="350" y2="144" stroke="#9691a5" stroke-width="1.5" stroke-dasharray="4 4"/>
<line x1="577" y1="102" x2="577" y2="144" stroke="#9691a5" stroke-width="1.5" stroke-dasharray="4 4"/>
<rect x="20" y="148" width="206" height="82" rx="10" fill="none" stroke="#4b475c" stroke-width="1.4" stroke-dasharray="5 4"/>
<rect x="247" y="148" width="206" height="82" rx="10" fill="none" stroke="#4b475c" stroke-width="1.4" stroke-dasharray="5 4"/>
<rect x="474" y="148" width="206" height="82" rx="10" fill="none" stroke="#4b475c" stroke-width="1.4" stroke-dasharray="5 4"/>
<circle cx="57" cy="197" r="19" fill="#24222e" stroke="#7fd6e0" stroke-width="1.7"/>
<text x="57" y="202" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">s1</text>
<path d="M 47 180 C 44 156, 70 156, 67 179" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<circle cx="123" cy="197" r="19" fill="#24222e" stroke="#7fd6e0" stroke-width="1.7"/>
<text x="123" y="202" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">s2</text>
<path d="M 113 180 C 110 156, 136 156, 133 179" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<circle cx="189" cy="197" r="19" fill="#24222e" stroke="#7fd6e0" stroke-width="1.7"/>
<text x="189" y="202" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">s3</text>
<path d="M 179 180 C 176 156, 202 156, 199 179" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<line x1="76" y1="197" x2="103" y2="197" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<line x1="142" y1="197" x2="169" y2="197" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<line x1="208" y1="197" x2="264" y2="197" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#asr-arrow2)"/>
<circle cx="284" cy="197" r="19" fill="#24222e" stroke="#7fd6e0" stroke-width="1.7"/>
<text x="284" y="202" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">s4</text>
<path d="M 274 180 C 271 156, 297 156, 294 179" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<circle cx="350" cy="197" r="19" fill="#24222e" stroke="#7fd6e0" stroke-width="1.7"/>
<text x="350" y="202" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">s5</text>
<path d="M 340 180 C 337 156, 363 156, 360 179" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<circle cx="416" cy="197" r="19" fill="#24222e" stroke="#7fd6e0" stroke-width="1.7"/>
<text x="416" y="202" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">s6</text>
<path d="M 406 180 C 403 156, 429 156, 426 179" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<line x1="303" y1="197" x2="330" y2="197" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<line x1="369" y1="197" x2="396" y2="197" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<line x1="435" y1="197" x2="491" y2="197" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#asr-arrow2)"/>
<circle cx="511" cy="197" r="19" fill="#24222e" stroke="#7fd6e0" stroke-width="1.7"/>
<text x="511" y="202" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">s7</text>
<path d="M 501 180 C 498 156, 524 156, 521 179" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<circle cx="577" cy="197" r="19" fill="#24222e" stroke="#7fd6e0" stroke-width="1.7"/>
<text x="577" y="202" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">s8</text>
<path d="M 567 180 C 564 156, 590 156, 587 179" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<circle cx="643" cy="197" r="19" fill="#24222e" stroke="#7fd6e0" stroke-width="1.7"/>
<text x="643" y="202" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">s9</text>
<path d="M 633 180 C 630 156, 656 156, 653 179" fill="none" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<line x1="530" y1="197" x2="557" y2="197" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<line x1="596" y1="197" x2="623" y2="197" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow2)"/>
<text x="350" y="262" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">3 triphone units (purple)  x  3 HMM states each (cyan)  =  9 emitting states for "pin"</text>
</svg><figcaption>Triphone chooses the context-dependent sound unit (top row). Tri-state gives each unit three sequential HMM states with self-loops (bottom row).</figcaption></figure>

**Worked example.** Compare a toy language of $N = 12$ phonemes with a realistic English-sized set of $N = 40$ phonemes (each using 3 states per phone):

| Quantity | Formula | $N = 12$ | $N = 40$ |
| :--- | :---: | :---: | :---: |
| Monophones in language | $N$ | $12$ | $40$ |
| Triphones for **one** phoneme | $N^2$ | $144$ | $1{,}600$ |
| Triphones in whole language | $N^3$ | $1{,}728$ | $64{,}000$ |
| Monophone HMM states | $3N$ | $36$ | $120$ |
| Untied triphone HMM states | $3N^3$ | $5{,}184$ | $192{,}000$ |

State tying typically shrinks those $192{,}000$ untied triphone states down to a few thousand tied states, keeping the GMMs sharp and well trained.

For the single word `"pin"` (`/p/ /ih/ /n/` padded with `/sil/`):
- **Monophone states:** 3 phones $\times$ 3 states = **9 states**.
- **Unique triphones inside `"pin"`:** `sil-p+ih`, `p-ih+n`, and `ih-n+sil` (3 triphones).
- **Triphone states inside `"pin"`:** 3 triphones $\times$ 3 states = **9 states**.

Notice that for one isolated word where every phoneme occurs once, the state count stays 9. The explosion happens across the whole *language*, not inside a single word.

:::check A language has $N = 44$ phonemes. How many triphone models exist for one single phoneme, how many exist across the whole language, and how many untied emitting states does the whole language need with 3-state HMMs?
For one phoneme: $44^2 = 1{,}936$. Across the whole language: $44^3 = 85{,}184$. With 3 states per triphone: $3 \times 85{,}184 = 255{,}552$ untied emitting states.
:::

{{pyq:D23A_1}}

{{pyq:M25Q2_8}}

## How the decoding graph puts it all together

**The problem.** Even with a vocabulary of 10,000 words, a 5-word sentence has $10{,}000^5 = 10^{20}$ possible candidates. Listing every sentence and scoring each one separately against the audio is impossible.

**The idea.** Compile the acoustic HMMs, the state-tying map, the pronunciation lexicon, and the language model into one single giant state network called a **decoding graph**. Instead of scoring sentences one by one, you run Viterbi search once across that graph.

**The mechanism.** Follow a path from the start node to the end node of a decoding graph:

1. **Top level (language model):** words connect to following words with transition weights from $P(w_i \mid \text{history})$.
2. **Middle level (lexicon):** each word expands into its sequence of phonemes (or context-dependent triphones across word boundaries).
3. **Bottom level (HMM states):** each triphone expands into its 3-state left-to-right HMM with self-loop probabilities and tied-state GMM emission pointers.

Two practical tricks keep real-world decoding accurate and fast:
- **Language model weight $\lambda$:** acoustic log-likelihoods sum over hundreds of frames ($T$), while LM log-probabilities sum over only a handful of words ($M$). Without balancing, the acoustic score overwhelms the LM. Decoders therefore optimise $\ln P(X \mid W) + \lambda \ln P(W)$ (with $\lambda > 0$ tuned on validation data).
- **Beam pruning:** at each frame $t$, any partial path whose Viterbi score $\gamma_j(t)$ falls more than a fixed margin (the **beam width**) below the current best state score is dropped immediately, keeping memory and time manageable.

**Worked example.** Suppose the decoder compares two phrases inside the graph: `"buy two"` and `"buy to"`.

- `"buy two"`: $\ln P(X \mid W) = -6.215$, $\ln P(W) = -3.219$ (since $P(W) = 0.040$).
- `"buy to"`: $\ln P(X \mid W) = -5.809$, $\ln P(W) = -5.298$ (since $P(W) = 0.005$).

The audio slightly prefers `"buy to"` by about $0.405$ log units. With $\lambda = 1.0$:
- `"buy two"`: $-6.215 + 1.0(-3.219) = -9.434$.
- `"buy to"`: $-5.809 + 1.0(-5.298) = -11.107$.

`"buy two"` wins cleanly. If $\lambda$ is reduced to $0.2$, the two scores become $-6.859$ and $-6.869$, almost a tie. Making $\lambda$ too tiny lets weak acoustic noise overpower clear grammar.

:::check In the decoding graph, which module tells the search which word sequences are allowed to follow each other, and which module supplies the score for each individual audio frame $x_t$?
The language model supplies the word-to-word transition probabilities $P(w_i \mid \text{history})$, while the GMM inside each tied HMM state scores each individual frame $x_t$.
:::

## Language models and the N-gram assumption

**The problem.** The acoustic model cannot separate phrases that sound almost alike, such as "recognize speech" and "wreck a nice beach", nor can it prefer grammatical sentences over gibberish when audio is noisy. You need a mathematical model that assigns a probability $P(W)$ to any word sequence.

**The idea.** Use the probability chain rule to build a sentence probability one word at a time, then shorten the memory window so every count actually appears in a finite training corpus.

**The mechanism.** For a sentence $W = (w_1, w_2, \dots, w_T)$, the exact **chain rule of probability** states:

$$P(w_1, w_2, \dots, w_T) = \prod_{t=1}^{T} P(w_t \mid w_1, \dots, w_{t-1}).$$

That exact expression is impossible to estimate from text data because almost no full sentence repeats verbatim. An **$N$-gram language model** applies a Markov assumption: assume each word depends only on the previous $N - 1$ words:

$$P(w_t \mid w_1, \dots, w_{t-1}) \approx P(w_t \mid w_{t-N+1}, \dots, w_{t-1}).$$

Count carefully how many *previous* words each named model conditions on:

| Model | $N$ | Conditioning form | Previous words used |
| :--- | :---: | :---: | :---: |
| Unigram | $1$ | $P(w_t)$ | $0$ |
| Bigram | $2$ | $P(w_t \mid w_{t-1})$ | $1$ |
| Trigram | $3$ | $P(w_t \mid w_{t-2}, w_{t-1})$ | $2$ |
| 4-gram | $4$ | $P(w_t \mid w_{t-3}, w_{t-2}, w_{t-1})$ | $3$ |

Parameters come from **maximum likelihood estimation (MLE)**, which divides how often the full $N$-gram appears by how often its $(N-1)$-word prefix (history) appears:

$$P_{\text{MLE}}(w_t \mid w_{t-1}) = \frac{C(w_{t-1}, w_t)}{C(w_{t-1})}, \qquad P_{\text{MLE}}(w_t \mid w_{t-2}, w_{t-1}) = \frac{C(w_{t-2}, w_{t-1}, w_t)}{C(w_{t-2}, w_{t-1})}.$$

Here $C(\cdot)$ means the corpus count of that exact sequence. Larger $N$ captures more phrasing context, but suffers worse **data sparsity** (most long phrases never occur in training) and still misses long-range dependencies beyond $N - 1$ words.

**Worked example.** Suppose a large corpus has counts:
- $C(\text{"I drink"}) = 200$
- $C(\text{"I drink tea"}) = 90$
- $C(\text{"tea"}) = 400$

To find the trigram probability $P(\text{"tea"} \mid \text{"I drink"})$:

$$P(\text{"tea"} \mid \text{"I drink"}) = \frac{C(\text{"I drink tea"})}{C(\text{"I drink"})} = \frac{90}{200} = 0.45.$$

The count $C(\text{"tea"}) = 400$ is a distractor. Dividing by $400$ would instead estimate $P(\text{"I drink"} \mid \text{"tea"}) = 0.225$, conditioning on the wrong event.

:::check In a 4-gram language model, how many previous words does the probability of the current word depend on, and what is the denominator for estimating $P(\text{"now"} \mid \text{"please open the door"})$ with a trigram model?
A 4-gram spans 4 words total, so it conditions on $4 - 1 = 3$ previous words. A trigram model keeps only the last 2 previous words (`"the door"`), so the denominator is $C(\text{"the door"})$ and the numerator is $C(\text{"the door now"})$.
:::

{{pyq:J23_12}}

{{pyq:D23Q2_1}}

{{pyq:S22Q2_7}}

## Scoring a sentence with bigrams and boundary markers

**The problem.** Without knowing where sentences begin and end, a bigram model cannot tell whether a word tends to open a sentence ("Hello") or close it ("today"). Worse, probabilities across all possible sentences of all lengths would not form a proper distribution that sums to $1$.

**The idea.** Pad every training sentence and every test sentence with boundary tokens, then list every consecutive pair of words and multiply their MLE probabilities.

**The mechanism.** In standard textbooks, two *different* markers are used: `<s>` at the start and `</s>` at the end. Consider a training corpus of $M$ sentences written as `<s>` $w_1 \dots w_k$ `</s>`. For a test sentence `<s>` $w_1 \dots w_m$ `</s>`, the bigram probability is:

$$P(w_1, \dots, w_m, \text{</s>} \mid \text{<s>}) = \prod_{i=1}^{m+1} P(w_i \mid w_{i-1}),$$

where $w_0 = \text{<s>}$ and $w_{m+1} = \text{</s>}$. Notice you never predict `<s>` itself; it only serves as context for the first real word.

**Worked example A (separate `<s>` and `</s>`).** Train on these 4 sentences:
- `<s> we read books </s>`
- `<s> we write notes </s>`
- `<s> they read notes </s>`
- `<s> they read books </s>`

Score `<s> we read notes </s>`:
1. Pairs: (`<s>`, `we`), (`we`, `read`), (`read`, `notes`), (`notes`, `</s>`).
2. Counts and probabilities:
   - $P(\text{we} \mid \text{<s>}) = 2/4 = 0.5$ (context `<s>` starts 4 pairs: `we` twice, `they` twice).
   - $P(\text{read} \mid \text{we}) = 1/2 = 0.5$ (context `we` is followed by `read` once, `write` once).
   - $P(\text{notes} \mid \text{read}) = 1/3$ (context `read` is followed by `books` twice, `notes` once).
   - $P(\text{</s>} \mid \text{notes}) = 2/2 = 1$ (context `notes` is always followed by `</s>`).
3. Multiply: $\frac{1}{2} \times \frac{1}{2} \times \frac{1}{3} \times 1 = \frac{1}{12} \approx 0.0833$.

### Course paper convention: `<s>` at both ends

Some quiz papers in this course reuse the *same* symbol `<s>` for both sentence start and sentence end, writing `<s> Leo buys tea <s>`. That introduces a famous counting trap.

In a corpus of $M$ sentences padded this way, `<s>` appears **$2M$ times as a raw token**: $M$ times on the left and $M$ times on the right. Yet the ending `<s>` never has a word after it, so it **never begins a bigram**. When `<s>` is the conditioning context $w_{i-1}$, the denominator $C(\text{<s>})$ is the number of bigrams that *start* with `<s>`, which is $M$, not $2M$.

<figure><svg viewBox="0 0 700 226" role="img" aria-label="Diagram showing two training sentences marked with the same start and end symbol, highlighting that only the left markers begin bigrams and enter the denominator.">
<defs>
<marker id="asr-arrow3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/></marker>
<marker id="asr-arrow3g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/></marker>
<marker id="asr-arrow3c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#7fd6e0"/></marker>
</defs>
<text x="165" y="26" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Starts a pair (counts)</text>
<text x="535" y="26" fill="#7fd6e0" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Ends a pair (never a context)</text>
<rect x="120" y="48" width="66" height="38" rx="6" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="153" y="72" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">&lt;s&gt;</text>
<rect x="234" y="48" width="84" height="38" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="276" y="72" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Leo</text>
<rect x="366" y="48" width="84" height="38" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="408" y="72" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">buys</text>
<rect x="502" y="48" width="66" height="38" rx="6" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="535" y="72" fill="#7fd6e0" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">&lt;s&gt;</text>
<line x1="186" y1="67" x2="232" y2="67" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#asr-arrow3)"/>
<line x1="318" y1="67" x2="364" y2="67" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow3g)"/>
<line x1="450" y1="67" x2="500" y2="67" stroke="#7fd6e0" stroke-width="1.8" marker-end="url(#asr-arrow3c)"/>
<rect x="120" y="108" width="66" height="38" rx="6" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="153" y="132" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">&lt;s&gt;</text>
<rect x="234" y="108" width="84" height="38" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="276" y="132" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Mia</text>
<rect x="366" y="108" width="84" height="38" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="408" y="132" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">reads</text>
<rect x="502" y="108" width="66" height="38" rx="6" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="535" y="132" fill="#7fd6e0" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">&lt;s&gt;</text>
<line x1="186" y1="127" x2="232" y2="127" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#asr-arrow3)"/>
<line x1="318" y1="127" x2="364" y2="127" stroke="#9691a5" stroke-width="1.5" marker-end="url(#asr-arrow3g)"/>
<line x1="450" y1="127" x2="500" y2="127" stroke="#7fd6e0" stroke-width="1.8" marker-end="url(#asr-arrow3c)"/>
<rect x="76" y="168" width="548" height="40" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<text x="350" y="193" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">4 raw &lt;s&gt; tokens  →  only 2 begin a bigram  →  denominator is 2, not 4</text>
</svg><figcaption>When a paper reuses &lt;s&gt; at both ends of a sentence, count only the left &lt;s&gt; tokens that have a word after them as the bigram denominator.</figcaption></figure>

**Worked example B (single `<s>` at both ends).** Train on $M = 5$ sentences:
- `<s> Leo buys tea <s>`
- `<s> Leo buys pie <s>`
- `<s> Mia buys cake <s>`
- `<s> Leo makes tea <s>`
- `<s> Sam eats pie <s>`

Score `<s> Leo buys cake <s>`:

| Bigram $(w_{i-1}, w_i)$ | Pair count | Context count (starts a pair) | Probability |
| :--- | :---: | :---: | :---: |
| (`<s>`, `Leo`) | $3$ | $5$ (not $10$) | $3/5 = 0.6000$ |
| (`Leo`, `buys`) | $2$ | $3$ | $2/3 \approx 0.6667$ |
| (`buys`, `cake`) | $1$ | $3$ | $1/3 \approx 0.3333$ |
| (`cake`, `<s>`) | $1$ | $1$ | $1/1 = 1.0000$ |

Multiply: $\frac{3}{5} \times \frac{2}{3} \times \frac{1}{3} \times 1 = \frac{2}{15} \approx 0.1333$.

Check the next-word probabilities out of `<s>`: `Leo` ($3/5$) + `Mia` ($1/5$) + `Sam` ($1/5$) $= 5/5 = 1$. If you mistakenly divided by the raw count $10$, those probabilities would sum to only $0.5$, breaking a core law of probability, and the sentence score would be cut in half ($1/15$).

Here is a short Python check that counts contexts strictly as the left word of each pair:

```python
from collections import Counter

lines = [
    "<s> Leo buys tea <s>",
    "<s> Leo buys pie <s>",
    "<s> Mia buys cake <s>",
    "<s> Leo makes tea <s>",
    "<s> Sam eats pie <s>",
]
ctx, pairs = Counter(), Counter()
for line in lines:
    toks = line.split()
    for a, b in zip(toks, toks[1:]):
        ctx[a] += 1
        pairs[(a, b)] += 1
target = "<s> Leo buys cake <s>".split()
prob = 1.0
for a, b in zip(target, target[1:]):
    prob *= pairs[(a, b)] / ctx[a]
print("ctx['<s>'] =", ctx['<s>'], "  P =", round(prob, 4))
```

Output:

```text
ctx['<s>'] = 5   P = 0.1333
```

:::check In a corpus of 6 sentences marked with `<s>` at both start and end, 3 sentences begin with `The`, 2 with `A`, and 1 with `One`. What is $P(\text{The} \mid \text{<s>})$, and why?
$P(\text{The} \mid \text{<s>}) = 3/6 = 0.5$. There are 12 raw `<s>` tokens in total, but only the 6 opening `<s>` tokens start a bigram. Using 12 would make the starting probabilities sum to only $0.5$ instead of $1$.
:::

{{pyq:J26Q2_12}}

## Zero counts, smoothing, and perplexity

**The problem.** Take Worked example A from above (`<s> we read books </s>`, `<s> we write notes </s>`, `<s> they read notes </s>`, `<s> they read books </s>`) and score a perfectly grammatical unseen sentence: `<s> they write books </s>`.

- $P(\text{they} \mid \text{<s>}) = 2/4 = 0.5$
- $P(\text{write} \mid \text{they}) = 0/2 = 0$
- $P(\text{books} \mid \text{write}) = 0/1 = 0$
- $P(\text{</s>} \mid \text{books}) = 2/2 = 1$

Because probabilities are multiplied, a single unseen bigram collapses the entire sentence score to $0$. Inside an ASR decoder, a zero LM probability kills that sentence completely, no matter how clearly the speaker pronounced it.

**The idea.** Steal a tiny slice of probability mass from frequent, seen pairs and redistribute it to unseen pairs. That repair is called **smoothing**.

**The mechanism.** The easiest method is **add-one (Laplace) smoothing**. Pretend every possible pair $(w_{i-1}, w_i)$ appeared one extra time in training. Let $V$ be the size of the predictable vocabulary (every distinct word except `<s>`, including `</s>`):

$$P_{+1}(w_i \mid w_{i-1}) = \frac{C(w_{i-1}, w_i) + 1}{C(w_{i-1}) + V}.$$

Adding $V$ to the denominator keeps the probabilities out of every context summing to exactly $1$, because there are $V$ possible choices for $w_i$.

In practice, add-one smoothing steals too much mass from common pairs when $V$ is large (say 50,000 words). Real systems use smarter methods such as **backoff** (if a trigram is missing, fall back to a weighted bigram or unigram) or **Kneser-Ney smoothing** (which tracks how many different contexts a word appears in rather than just its raw count).

**Worked example.** Return to Worked example A. The predictable vocabulary is `{'</s>', 'books', 'notes', 'read', 'they', 'we', 'write'}`, so $V = 7$. Re-score `<s> they write books </s>` with add-one smoothing:

- $P_{+1}(\text{they} \mid \text{<s>}) = (2 + 1) / (4 + 7) = 3/11 \approx 0.2727$
- $P_{+1}(\text{write} \mid \text{they}) = (0 + 1) / (2 + 7) = 1/9 \approx 0.1111$
- $P_{+1}(\text{books} \mid \text{write}) = (0 + 1) / (1 + 7) = 1/8 = 0.1250$
- $P_{+1}(\text{</s>} \mid \text{books}) = (2 + 1) / (2 + 7) = 3/9 \approx 0.3333$

Product: $\frac{3}{11} \times \frac{1}{9} \times \frac{1}{8} \times \frac{3}{9} \approx 0.00126$. The sentence probability is no longer zero.

Check the distribution after context `we` ($C(\text{we}) = 2$): `read` gets $2/9$, `write` gets $2/9$, and the other 5 vocabulary words each get $1/9$. Sum: $(2 + 2 + 5 \times 1)/9 = 9/9 = 1$. Notice how sharply `read` dropped, from $1/2 = 0.5000$ down to $2/9 \approx 0.2222$.

:::extra Perplexity: judging a language model without audio
To compare two language models on a held-out test text $W$ of $M$ predicted words (excluding `<s>`, including `</s>`), compute its **perplexity**:

$$\text{PP}(W) = P(W)^{-1/M}.$$

Think of perplexity as the average number of equally likely words the model hesitates between at each step. A sentence of $M = 4$ words with $P(W) = 1/16$ has $\text{PP} = (1/16)^{-1/4} = 2.0$ (like guessing a fair coin flip at each word), whereas $P(W) = 1/81$ gives $\text{PP} = (1/81)^{-1/4} = 3.0$. Lower perplexity means a sharper, less surprised language model on fluent text. Perplexity measures **fluency** only, never whether a transcript matches what was actually said.
:::

:::check In a corpus with vocabulary size $V = 10$ (excluding `<s>`, including `</s>`), context `"hot"` appeared 4 times and never preceded `"rain"`. What is $P_{+1}(\text{rain} \mid \text{hot})$ under add-one smoothing?
$P_{+1}(\text{rain} \mid \text{hot}) = \frac{0 + 1}{4 + 10} = \frac{1}{14} \approx 0.0714$.
:::

Try the bigram trainer below: first inspect the default sentence `you like coffee` (which scores about $0.1111$ because every pair appeared in training), then change it to `you drink coffee` with **Add-one smoothing** set to **Off** to see the product collapse to zero, and finally switch **Add-one smoothing** to **On** to watch the unseen pairs turn positive while seen pairs drop slightly. Note that this widget uses separate `<s>` and `</s>` markers, unlike the single-`<s>` quiz convention.

{{widget:bigram}}

## Measuring recognition errors: edit distance and WER

**The problem.** Checking whether an ASR transcript matches the true sentence exactly ("100% right or 0% right") is too harsh. Missing one small word in a 20-word sentence is far better than producing total nonsense. You also need to compare sentences of *different* lengths when the recogniser drops words or hallucinates extra ones.

**The idea.** Align the true sentence (**reference**) and the recogniser's output (**hypothesis**) using the fewest possible single-word edits, then divide that edit count by the number of words actually spoken.

**The mechanism.** Three edit operations convert the hypothesis into the reference, each costing $1$:
- **Substitution ($S$):** one wrong word replaces the right word (swap).
- **Deletion ($D$):** a spoken word is missing from the hypothesis (miss).
- **Insertion ($I$):** an extra word appears in the hypothesis that was never spoken (extra).

Matching words cost $0$. With $N$ words in the **reference**, **Word Error Rate (WER)** is:

$$\text{WER} = \frac{S + D + I}{N} \qquad (\text{often shown as a percentage } \times 100\%).$$

Note carefully that the denominator $N$ is the **reference** word count, not the hypothesis count. Because a recogniser can insert many extra words, $S + D + I$ can exceed $N$, so **WER can be above $100\%$**.

To guarantee the minimum edit count on paper, fill a **Levenshtein edit-distance table** $D[i, j]$ where rows index the first $i$ reference words ($r_1 \dots r_i$) and columns index the first $j$ hypothesis words ($h_1 \dots h_j$):
- Top row: $D[0, j] = j$ (inserting $j$ words).
- Left column: $D[i, 0] = i$ (deleting $i$ words).
- Inner cells:
  $$D[i, j] = \min \begin{cases} D[i-1, j-1] + c & \text{(diagonal: } c = 0 \text{ if } r_i = h_j \text{, else } 1 \text{ for } S\text{)} \\ D[i-1, j] + 1 & \text{(from above: } D\text{)} \\ D[i, j-1] + 1 & \text{(from left: } I\text{)} \end{cases}$$

The bottom-right cell $D[N, M]$ equals $S + D + I$. Trace back from $D[N, M]$ to $D[0, 0]$ to read off the alignment.

**Worked example.**
- Reference ($N = 6$): `"big red box on the desk"`
- Hypothesis (6 words): `"small red on the old desk"`

Fill the table row by row (`eps` means empty prefix):

| Ref \ Hyp | `eps` | `small` | `red` | `on` | `the` | `old` | `desk` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`eps`** | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| **`big`** | 1 | **1** | 2 | 3 | 4 | 5 | 6 |
| **`red`** | 2 | 2 | **1** | 2 | 3 | 4 | 5 |
| **`box`** | 3 | 3 | **2** | 2 | 3 | 4 | 5 |
| **`on`** | 4 | 4 | 3 | **2** | 3 | 4 | 5 |
| **`the`** | 5 | 5 | 4 | 3 | **2** | **3** | 4 |
| **`desk`** | 6 | 6 | 5 | 4 | 3 | 3 | **3** |

Trace the bold minimum-cost path backwards from bottom-right ($3$) to top-left ($0$):
- `desk` = `desk` (diagonal, cost 0: match)
- `–` $\to$ `old` (left arrow, cost 1: **I**)
- `the` = `the` (diagonal, cost 0: match)
- `on` = `on` (diagonal, cost 0: match)
- `box` $\to$ `–` (up arrow, cost 1: **D**)
- `red` = `red` (diagonal, cost 0: match)
- `big` $\to$ `small` (diagonal, cost 1: **S**)

Count: $S = 1$, $D = 1$, $I = 1$, $N = 6$. Therefore:

$$\text{WER} = \frac{1 + 1 + 1}{6} = \frac{3}{6} = 50.0\%.$$

### Round-trip (closed-loop) TTS-then-ASR evaluation

Suppose you feed a sentence into a text-to-speech (TTS) system to generate audio, and then pass that audio into an ASR system to recover text. Both the input and output of this closed loop are **text strings**, and there is no original human recording to compare against.

<figure><svg viewBox="0 0 700 220" role="img" aria-label="Diagram of a closed-loop evaluation sending original text through TTS to audio, then through ASR to reconstructed text, comparing the two text strings with Word Error Rate.">
<defs>
<marker id="asr-arrow4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/></marker>
<marker id="asr-arrow4p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/></marker>
</defs>
<rect x="16" y="42" width="126" height="58" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="79" y="67" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Original text</text>
<text x="79" y="86" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">reference W</text>
<rect x="176" y="42" width="76" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="214" y="76" fill="#7fd6e0" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">TTS</text>
<rect x="286" y="42" width="128" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="350" y="67" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Synth. audio</text>
<text x="350" y="86" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">no ref. wav</text>
<rect x="448" y="42" width="76" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="486" y="76" fill="#7fd6e0" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">ASR</text>
<rect x="558" y="42" width="126" height="58" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="621" y="67" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Output text</text>
<text x="621" y="86" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">hypothesis Ŵ</text>
<line x1="142" y1="71" x2="174" y2="71" stroke="#9691a5" stroke-width="1.8" marker-end="url(#asr-arrow4)"/>
<line x1="252" y1="71" x2="284" y2="71" stroke="#9691a5" stroke-width="1.8" marker-end="url(#asr-arrow4)"/>
<line x1="414" y1="71" x2="446" y2="71" stroke="#9691a5" stroke-width="1.8" marker-end="url(#asr-arrow4)"/>
<line x1="524" y1="71" x2="556" y2="71" stroke="#9691a5" stroke-width="1.8" marker-end="url(#asr-arrow4)"/>
<path d="M 79 102 L 79 152 L 621 152 L 621 102" fill="none" stroke="#c4b2ff" stroke-width="2" marker-start="url(#asr-arrow4p)" marker-end="url(#asr-arrow4p)"/>
<rect x="192" y="132" width="316" height="40" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.6"/>
<text x="350" y="157" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Compare texts: WER = (S + D + I) / N</text>
<text x="350" y="200" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">SNR/mel need a real recording; perplexity only checks fluency, not exact match</text>
</svg><figcaption>Closed-loop TTS-to-ASR evaluation compares the starting text directly against the recovered text with Word Error Rate.</figcaption></figure>

That rules out three common distractors:
- **SNR** and **mel-spectrogram cosine similarity** compare waveforms or spectrograms, which requires a reference recording and does not measure whether the words survived the loop.
- **Perplexity** only checks if the reconstructed text sounds fluent, not whether it matches the original input sentence. A fluent wrong sentence gets low perplexity and terrible WER.

**WER** between the original and reconstructed text directly measures round-trip text accuracy. Remember one limit: low round-trip WER proves intelligibility to the ASR model, not naturalness or voice quality.

:::check Reference: `"she read the book"`. Hypothesis: `"he read a new book"`. Compute $S$, $D$, $I$, $N$, and WER.
There are 2 substitutions (`she` to `he`, and `the` to `new` or `a`), 0 deletions, and 1 insertion (`a` or `new`). The reference length is $N = 4$ (not 5). So $\text{WER} = (2 + 0 + 1)/4 = 3/4 = 75\%$.
:::

{{pyq:J26_8}}

Try the WER calculator below: start with the default example, then replace the hypothesis with `"please stop right here"` against reference `"go now"` to see a WER above 100%, and check how each swap, miss, and extra adds 1 to the numerator while $N$ stays tied to the reference.

{{widget:wer}}

## What gets asked

This table covers **six end terms and seven quizzes** (26 marks total in this topic: 2 of 50 marks in the two recent end terms, 8 of 160 in the four older end terms, and 16 marks across the seven quizzes). That is a small sample, so treat the counts as a map of what appeared rather than a prediction.

| Question pattern | Where it appeared | Marks |
| :--- | :--- | :---: |
| Triphone vs tri-state models and state counts for a word | May 2025 Quiz 2 | 5 |
| Bigram probability of a full sentence | January 2026 Quiz 2; September 2023 Quiz 2 | 3 each |
| Round-trip TTS-to-ASR metric (WER) | January 2026 end term; May 2025 end term | 1 each |
| Roles of HMM and GMM in classical ASR | September 2023 end term (afternoon); May 2025 Quiz 2 | 3; 1 |
| Explaining language modelling and N-gram models | January 2023 end term (afternoon) | 3 |
| Counting triphone models for a single phoneme | September 2023 end term (afternoon) | 2 |
| Role of the pronunciation lexicon | May 2025 Quiz 2 | 1 |
| N-gram probability from corpus counts | September 2022 Quiz 2 | 2 |
| Number of previous words in an N-gram | September 2023 Quiz 2 | 1 |

## How to write the answer

### 1. Bigram probability of a sentence (3 marks)

1. State the bigram formula with the Markov assumption: $P(w_1, \dots, w_n) = \prod_{i=2}^n P(w_i \mid w_{i-1})$ and $P(w_i \mid w_{i-1}) = C(w_{i-1}, w_i) / C(w_{i-1})$.
2. Explicitly list every consecutive pair `(prev, curr)` in the target sentence.
3. For each pair, write both its pair count and the number of bigrams **starting** with `prev` in the training corpus (when `<s>` marks both ends, use the number of sentences $M$, not $2M$, and briefly explain why).
4. Multiply the fractions step by step, simplifying before giving both the exact fraction and decimal.
5. Sanity-check that the probabilities out of `<s>` sum to $1$.

### 2. Triphone vs tri-state and word state counts (5 marks)

1. Define **triphone** as the *linguistic/context unit* (`L-P+R`) motivated by coarticulation.
2. Define **tri-state** as the *HMM topology* (3 sequential emitting states per unit, modelling onset, steady middle, and offset).
3. State that the two choices are orthogonal (you can have 3-state monophones or 3-state triphones).
4. For the given word of $L$ phonemes: compute monophone states as $L \times 3$.
5. Pad the word with `/sil/` on both sides, write out every `L-P+R` triphone explicitly, count the unique units, and multiply by 3 states per unit to give the total triphone states for that word.
6. Close with one sentence noting that while one short word keeps $3L$ states, a full language explodes to $N^3$ triphones and needs decision-tree state tying.

## Do not lose marks here

- **Dividing by $2M$ for `<s>`:** Wrong: counting both opening and closing `<s>` tokens in the denominator. Right: only opening `<s>` tokens start a bigram, so the denominator is $M$.
- **Off-by-one N-gram history:** Wrong: saying a trigram uses 3 previous words. Right: an $N$-gram spans $N$ words total and conditions on $N - 1$ previous words (trigram uses 2, bigram uses 1).
- **Conditioning on the wrong count:** Wrong: dividing $C(w_1, w_2, w_3)$ by $C(w_3)$. Right: always divide by the history count $C(w_1, w_2)$.
- **Confusing HMM and GMM roles:** Wrong: saying the HMM computes continuous feature likelihoods. Right: the HMM models state transitions and time; the GMM computes emission densities $b_j(x_t)$ inside each state.
- **Confusing triphone with tri-state:** Wrong: thinking "triphone" means 3 states per phone. Right: triphone means left+centre+right context; tri-state means 3 HMM states per unit.
- **Single phoneme vs whole language triphones:** Wrong: answering $N^3$ when asked for *one* phoneme, or subtracting 1 as $(N-1)^2$. Right: $N^2$ for one phoneme (self-neighbours allowed), $N^3$ for the entire language.
- **Dividing WER by hypothesis length:** Wrong: $(S+D+I) / \text{len}(\text{hyp})$. Right: always divide by $N$, the **reference** word count (so WER can exceed $100\%$).
- **Picking perplexity for round-trip TTS-to-ASR:** Wrong: choosing perplexity because it evaluates text. Right: perplexity checks fluency, not exact match; choose WER.

## Quick recap

- Classical ASR applies Bayes' rule: $\hat{W} = \arg\max_W P(X \mid W) P(W)$, dropping the constant $P(X)$ and working in logs.
- Inside the GMM-HMM acoustic model, the HMM tracks time and transitions while each state's GMM scores continuous feature vectors $x_t$.
- The lexicon maps words to phoneme sequences; the language model scores word sequences $P(W)$.
- Standard phone HMMs are 3-state left-to-right models (onset, middle, offset) with self-loops.
- Triphones (`L-P+R`) capture coarticulation: $N^2$ models per phoneme, $N^3$ across the language, compressed via decision-tree state tying.
- An $N$-gram model keeps $N - 1$ previous words; MLE divides the full $N$-gram count by its $(N-1)$-word prefix count.
- When `<s>` marks both sentence start and end, only the opening `<s>` tokens start bigrams, so the denominator is the number of sentences $M$.
- Zero counts multiply the whole sentence probability to zero; add-one smoothing adds $1$ to the numerator and $V$ to the denominator.
- $\text{WER} = (S + D + I) / N$ uses minimum edit distance divided by the reference length $N$, and is the right metric for round-trip TTS-to-ASR text reconstruction.

## Key terms

- **Acoustic model**: The module that estimates $P(X \mid W)$, measuring how well the audio features match a candidate word sequence.
- **Language model**: The module that assigns a prior probability $P(W)$ to any sequence of words based on text patterns.
- **Pronunciation lexicon**: A dictionary that maps each word to one or more sequences of phonemes.
- **GMM-HMM**: A classical acoustic model pairing HMMs for time and transitions with GMMs for continuous frame emissions.
- **Tri-state HMM**: A three-state left-to-right HMM representing a phone's onset, steady middle, and offset phases.
- **Monophone**: A context-independent phone model that ignores its left and right neighbouring sounds.
- **Triphone**: A context-dependent phone unit written `L-P+R` that depends on its immediate left and right neighbours.
- **State tying**: Grouping similar triphone HMM states (via a decision tree) so they share one pooled GMM with enough training data.
- **Decoding graph**: The combined search network uniting HMM states, lexicon pronunciations, and language-model word transitions for Viterbi decoding.
- **Chain rule of probability**: The exact identity factoring a joint sentence probability into a product of conditional word probabilities.
- **N-gram model**: A language model that approximates each word's full history using only the previous $N - 1$ words.
- **Maximum likelihood estimation (MLE)**: Estimating probabilities directly as corpus frequency ratios (pair count divided by context count).
- **Add-one smoothing**: Repairing zero counts by adding $1$ to every $N$-gram count and $V$ to every context denominator.
- **Perplexity**: The inverse geometric mean word probability $P(W)^{-1/M}$, measuring how surprised a language model is by a text.
- **Word Error Rate (WER)**: The edit distance $(S + D + I)$ between hypothesis and reference divided by the reference word count $N$.
- **Levenshtein edit distance**: The minimum number of word substitutions, deletions, and insertions needed to transform one sequence into another.
- **Round-trip evaluation**: Passing text through TTS to audio and back through ASR to text, then scoring reconstruction accuracy with WER.

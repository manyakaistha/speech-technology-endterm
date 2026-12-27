After the previous lesson on how a body makes sound and how an ear hears it, you know that speech is a pressure wave shaped by a buzzing or noisy source and a moving vocal tract. A phone records that wave as thousands of numbers per second, and raw samples are hard for a recogniser to use directly because the same word can be spoken louder, higher-pitched, or shifted by a few milliseconds. What is still missing is a compact, frame-by-frame representation that keeps the vocal-tract shape and throws away clutter. This lesson turns a raw waveform into a time-frequency picture (a spectrogram) and then into Mel-Frequency Cepstral Coefficients (MFCCs), the classic feature vector of speech recognition. Along the way you will see why every step in the pipeline exists, work small examples by hand, and learn why modern neural networks stop one step before the end.

:::pre Before you start
- Logarithms, summation notation, cosine values, and complex magnitude: see [Maths you need first](learn-foundations.html).
- Waveforms, sampling rate $f_s$, the Nyquist limit, and the Discrete Fourier Transform (DFT): see [Sound as numbers](learn-signal.html).
- Source and filter, voiced and unvoiced sounds, pitch $F_0$ versus formants, consonant classes, and how the ear resolves frequency: see [How people make and hear speech](learn-speech.html).
:::

## Why one Fourier transform of a sentence fails

### The problem

Suppose someone says "see" and then someone else says "ease". Both recordings contain the same two sounds, a sharp hiss for `/s/` and a steady vowel `/i/`, just in opposite order. If you feed an entire recording into a single Discrete Fourier Transform (DFT), the result tells you how much energy appeared at each frequency across the whole clip. It throws away *when* each frequency happened.

Check that on a tiny synthetic pair. Signal A plays a $200\text{ Hz}$ sine wave for $0.5\text{ s}$ and then a $600\text{ Hz}$ sine wave for $0.5\text{ s}$. Signal B plays $600\text{ Hz}$ first and $200\text{ Hz}$ second. Both are sampled at $1600\text{ Hz}$ ($1600$ samples total). A single DFT of the whole $1600$ samples gives the exact same magnitude at every test frequency:

- At $200\text{ Hz}$: $|X_A| / N = 0.2500$ and $|X_B| / N = 0.2500$.
- At $400\text{ Hz}$: $|X_A| / N = 0.0000$ and $|X_B| / N = 0.0000$.
- At $600\text{ Hz}$: $|X_A| / N = 0.2500$ and $|X_B| / N = 0.2500$.

The global magnitude spectrum cannot tell "200 then 600" from "600 then 200". For a sentence of speech, one global transform mashes vowels, fricatives, silences, and stops into a single unrecognizable soup.

### The idea in plain words

Think of a movie reel. One long-exposure photo of an entire football match shows a grey blur because the players never stop moving. If you snap a short photo every few milliseconds instead, each frame looks almost frozen, and flipping through the frames tells you what happened in order.

Speech behaves the same way at two different time scales, so you need two precise terms:

- A signal is **stationary** if its statistical and frequency properties stay the same over time (for example, an unbroken pure tone).
- A signal is **non-stationary** if its frequency content keeps changing over time. Speech is non-stationary over a whole word or sentence.
- A signal is **quasi-stationary** if it looks nearly stationary inside a brief slice of time. Because your jaw, tongue, and lips have physical mass and cannot teleport, the vocal-tract shape barely changes over about $20\text{ to }30\text{ ms}$.

Both labels describe speech correctly at different scales. Over a sentence, speech is **non-stationary**, which is why one global Fourier transform fails. Over a $20\text{ to }25\text{ ms}$ slice, speech is **quasi-stationary**, which is why taking a separate Fourier transform of each short slice works.

:::note Watch how the two terms fit together
In speech courses, questions asking why we use the Short-Time Fourier Transform (STFT) normally expect **quasi-stationary** as the main label because the slides describe a short speech frame that way. In any written explanation, state both halves: speech is non-stationary across an entire utterance (so one global transform fails), and quasi-stationary over a short $20\text{ to }30\text{ ms}$ frame (so a frame-level transform is meaningful).
:::

### Quick intuition check

Over a $20\text{ ms}$ frame, vocal folds vibrating at $125\text{ Hz}$ complete $0.020 \times 125 = 2.5$ pitch cycles. That is long enough to measure frequency content, yet short enough that a vowel does not turn into a different sound midway through the frame.

:::check A student takes one DFT over a whole 3-second recording of "cat" and another over "tack". Will the two magnitude spectra clearly separate the two words?
No. Both words share the same three sounds in reverse order, so a single global magnitude spectrum averages their frequencies together and loses the timing order. You need short frames that preserve *when* each sound happens.
:::

## Pre-emphasis, framing, and windowing

Before running a Fourier transform on each short slice, classical speech pipelines apply three light preparation steps: **pre-emphasis**, **framing**, and **windowing**. Each step solves a specific physical or mathematical problem.

### Pre-emphasis balances the spectrum

When voiced air leaves your lips, natural radiation and the shape of the glottal pulse cause voiced speech to lose energy at higher frequencies (roughly a $-6\text{ dB}$ drop per octave above a few hundred hertz). The first formant ($F_1$) sits loud and tall, while higher formants ($F_2, F_3$) that help distinguish vowels and consonants can look faint by comparison.

**Pre-emphasis** boosts high frequencies and suppresses very low ones with a one-line high-pass filter:

$$x'[n] = x[n] - \alpha\, x[n - 1]$$

Here $x[n]$ is the $n$-th raw sample, $x[n-1]$ is the previous sample, $x'[n]$ is the filtered output, and $\alpha$ is the pre-emphasis constant, typically between $0.95$ and $0.97$. Why does subtracting most of the previous sample boost high frequencies? A slow wave barely changes from one sample to the next, so $x[n] - 0.97\,x[n-1]$ cancels almost everything. A fast wave swings sharply between samples, so the subtraction reinforces the swing.

Work it out on four samples with $\alpha = 0.97$ (take $x[-1] = 0$):

1. **Slow wave** $x = [1.0,\; 0.98,\; 0.95,\; 0.90]$:
   - $x'[0] = 1.0 - 0 = 1.0000$
   - $x'[1] = 0.98 - 0.97(1.0) = 0.0100$
   - $x'[2] = 0.95 - 0.97(0.98) = -0.0006$
   - $x'[3] = 0.90 - 0.97(0.95) = -0.0215$
2. **Fast alternating wave** $x = [1.0,\; -1.0,\; 1.0,\; -1.0]$:
   - $x'[0] = 1.0 - 0 = 1.0000$
   - $x'[1] = -1.0 - 0.97(1.0) = -1.9700$
   - $x'[2] = 1.0 - 0.97(-1.0) = 1.9700$
   - $x'[3] = -1.0 - 0.97(1.0) = -1.9700$

At $f_s = 16000\text{ Hz}$ and $\alpha = 0.97$, the filter gain is only $0.083$ ($-21.6\text{ dB}$) at $200\text{ Hz}$, $0.386$ ($-8.3\text{ dB}$) at $1000\text{ Hz}$, $1.393$ ($+2.9\text{ dB}$) at $4000\text{ Hz}$, and $1.970$ ($+5.9\text{ dB}$) at the $8000\text{ Hz}$ Nyquist limit. Low frequencies shrink and high formants stand out clearly.

### Framing slices audio into overlapping chunks

**Framing** chops the pre-emphasised signal of length $N$ samples into short overlapping segments. Two numbers control it:

- The **frame length** (or window length) $L$: how many samples are inside one slice, typically $20\text{ to }25\text{ ms}$.
- The **hop size** (or frame shift) $H$: how many samples you step forward to start the next slice, typically $10\text{ ms}$.

The overlap between consecutive frames is $L - H$. Why overlap at all instead of placing frames edge to edge? First, the tapering window in the next step shrinks samples near the edges of every frame almost to zero; overlapping lets samples that were crushed at the edge of frame $m$ sit in the bright centre of frame $m + 1$. Second, a $10\text{ ms}$ hop tracks transitions smoothly at $100$ frames per second without making each individual frame too short to resolve frequencies.

Convert milliseconds to samples first using the sampling rate $f_s$:

$$L = f_s \times T_w, \qquad H = f_s \times T_h$$

With no padding at the end, the exact number of complete frames that fit inside $N$ samples is:

$$M_{\text{frames}} = \left\lfloor \frac{N - L}{H} \right\rfloor + 1$$

Here $\lfloor \cdot \rfloor$ means round down to the nearest whole number. Think about why the $+1$ is there: once you place the first frame (consuming $L$ samples), there are $N - L$ samples left, and you can slide forward $\lfloor (N - L)/H \rfloor$ additional hops.

Work a real example for $1\text{ s}$ of speech at $f_s = 16000\text{ Hz}$, with $T_w = 25\text{ ms}$ and $T_h = 10\text{ ms}$:

- $N = 16000 \times 1 = 16000$ samples.
- $L = 16000 \times 0.025 = 400$ samples.
- $H = 16000 \times 0.010 = 160$ samples.
- Overlap $= L - H = 400 - 160 = 240$ samples ($15\text{ ms}$, or $240 / 400 = 60\%$).
- $M_{\text{frames}} = \lfloor (16000 - 400) / 160 \rfloor + 1 = \lfloor 15600 / 160 \rfloor + 1 = \lfloor 97.5 \rfloor + 1 = 97 + 1 = 98$ frames.

Notice that frame $97$ (the $98$-th frame, counting from $0$) starts at $97 \times 160 = 15520$ and ends at $15520 + 400 - 1 = 15919$, leaving $80$ trailing samples unused unless you pad the end with zeros.

```python
fs = 16000
N = 16000                 # 1 second of audio
win_len = int(0.025 * fs) # 400 samples
hop_len = int(0.010 * fs) # 160 samples
n_frames = (N - win_len) // hop_len + 1
print(f"win={win_len}, hop={hop_len}, frames={n_frames}")
print(f"frame 0: samples 0 to {win_len - 1}")
print(f"frame 1: samples {hop_len} to {hop_len + win_len - 1}")
print(f"frame {n_frames - 1}: samples {(n_frames - 1) * hop_len} to {(n_frames - 1) * hop_len + win_len - 1}")
```

Output:

```text
win=400, hop=160, frames=98
frame 0: samples 0 to 399
frame 1: samples 160 to 559
frame 97: samples 15520 to 15919
```

### Windowing cuts spectral leakage

If you slice out a raw frame directly, you effectively multiply the signal by a **rectangular window** ($1$ inside the frame, $0$ outside). The wave almost never happens to equal zero at both cut edges, so the sudden drop creates artificial sharp cliffs. The DFT interprets a slice as if it repeated forever end to end; those sudden cliffs become fake jumps every $L$ samples, spraying fake energy across unrelated frequencies. That artifact is called **spectral leakage**.

To suppress spectral leakage, multiply every sample in the frame by a smooth tapered **window function** $w[n]$ before taking the DFT. The most common choice in classical MFCCs is the **Hamming window**:

$$w[n] = 0.54 - 0.46 \cos\!\left(\frac{2\pi n}{L - 1}\right), \qquad n = 0, 1, \dots, L - 1$$

At the centre ($n = (L - 1)/2$), $\cos(\pi) = -1$, so $w = 0.54 + 0.46 = 1.00$ and the audio passes through untouched. At both edges ($n = 0$ and $n = L - 1$), $\cos(0) = \cos(2\pi) = 1$, so $w = 0.54 - 0.46 = 0.08$. (A **Hann** window uses $0.50 - 0.50\cos(\cdots)$, tapering all the way to $0$.)

Try a tiny $L = 5$ Hamming window on the flat frame $x = [2, 2, 2, 2, 2]$:

- $n = 0$: $\cos(0) = 1 \implies w[0] = 0.54 - 0.46(1) = 0.08$, output $0.16$.
- $n = 1$: $\cos(\pi/2) = 0 \implies w[1] = 0.54 - 0 = 0.54$, output $1.08$.
- $n = 2$: $\cos(\pi) = -1 \implies w[2] = 0.54 + 0.46 = 1.00$, output $2.00$.
- $n = 3$: $\cos(3\pi/2) = 0 \implies w[3] = 0.54 - 0 = 0.54$, output $1.08$.
- $n = 4$: $\cos(2\pi) = 1 \implies w[4] = 0.54 - 0.46(1) = 0.08$, output $0.16$.

The sharp step `[0, 2, 2, 2, 2, 2, 0]` becomes a gentle hill `[0.16, 1.08, 2.00, 1.08, 0.16]`.

<figure><svg viewBox="0 0 700 264" role="img" aria-label="Overlapping Hamming windows sliding across a speech waveform, showing frame length, hop size, and overlap">
<defs>
<marker id="features-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 9 5 L 1 9 z" fill="#9691a5"/></marker>
<marker id="features-arr-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 9 5 L 1 9 z" fill="#c4b2ff"/></marker>
<marker id="features-arr-cy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 9 5 L 1 9 z" fill="#7fd6e0"/></marker>
</defs>
<line x1="40" y1="58" x2="660" y2="58" stroke="#4b475c" stroke-width="1"/>
<polyline points="40.0,56.9 42.6,53.9 45.2,52.2 47.8,52.1 50.3,53.1 52.9,54.5 55.5,55.4 58.1,55.3 60.7,54.3 63.2,53.4 65.8,53.4 68.4,55.0 71.0,58.2 73.6,62.2 76.2,65.8 78.8,67.7 81.3,67.5 83.9,65.3 86.5,62.3 89.1,59.5 91.7,58.0 94.2,57.9 96.8,58.6 99.4,58.8 102.0,57.6 104.6,54.7 107.2,50.7 109.8,47.0 112.3,45.2 114.9,46.3 117.5,50.0 120.1,55.2 122.7,60.3 125.2,63.7 127.8,64.7 130.4,63.9 133.0,62.5 135.6,62.1 138.2,63.6 140.8,66.5 143.3,69.5 145.9,70.8 148.5,68.8 151.1,63.6 153.7,56.3 156.2,49.0 158.8,44.1 161.4,42.8 164.0,44.8 166.6,48.6 169.2,52.1 171.8,53.6 174.3,52.9 176.9,51.1 179.5,50.3 182.1,52.4 184.7,58.0 187.2,66.0 189.8,74.0 192.4,79.3 195.0,79.9 197.6,75.8 200.2,68.6 202.8,61.2 205.3,56.0 207.9,54.2 210.5,55.0 213.1,56.3 215.7,55.7 218.2,52.0 220.8,45.7 223.4,39.0 226.0,34.8 228.6,35.6 231.2,41.8 233.8,51.7 236.3,62.2 238.9,70.0 241.5,73.4 244.1,72.4 246.7,69.1 249.2,66.3 251.8,66.0 254.4,68.6 257.0,72.5 259.6,74.8 262.2,73.1 264.8,66.6 267.3,56.5 269.9,45.7 272.5,37.6 275.1,34.5 277.7,36.8 280.2,42.6 282.8,49.2 285.4,53.7 288.0,54.9 290.6,53.7 293.2,52.3 295.8,53.3 298.3,58.1 300.9,66.1 303.5,74.9 306.1,81.5 308.7,83.2 311.2,79.3 313.8,71.3 316.4,62.0 319.0,54.5 321.6,50.8 324.2,50.7 326.8,52.4 329.3,53.6 331.9,52.2 334.5,48.0 337.1,42.6 339.7,38.5 342.2,38.2 344.8,42.7 347.4,51.2 350.0,61.2 352.6,69.5 355.2,73.9 357.8,74.0 360.3,70.8 362.9,67.0 365.5,64.6 368.1,64.9 370.7,67.1 373.2,69.2 375.8,69.0 378.4,65.0 381.0,57.6 383.6,48.6 386.2,40.9 388.8,37.0 391.3,37.9 393.9,42.8 396.5,49.3 399.1,55.0 401.7,57.9 404.2,58.1 406.8,56.9 409.4,56.5 412.0,58.7 414.6,64.0 417.2,70.9 419.8,76.9 422.3,79.6 424.9,77.6 427.5,71.1 430.1,62.4 432.7,54.3 435.2,49.2 437.8,47.8 440.4,49.2 443.0,51.4 445.6,52.0 448.2,50.1 450.8,46.2 453.3,42.3 455.9,40.9 458.5,43.7 461.1,50.8 463.7,60.2 466.2,69.2 468.8,75.0 471.4,76.3 474.0,73.6 476.6,68.9 479.2,64.8 481.8,62.9 484.3,63.6 486.9,65.4 489.5,66.1 492.1,63.8 494.7,58.0 497.2,50.0 499.8,42.3 502.4,37.5 505.0,37.3 507.6,41.5 510.2,48.3 512.8,55.1 515.3,59.7 517.9,61.3 520.5,60.6 523.1,59.4 525.7,59.9 528.2,62.8 530.8,67.7 533.4,72.6 536.0,75.5 538.6,74.6 541.2,69.8 543.8,62.5 546.3,55.1 548.9,49.7 551.5,47.6 554.1,48.4 556.7,50.7 559.2,52.6 561.8,52.9 564.4,51.3 567.0,49.1 569.6,47.8 572.2,49.0 574.8,52.9 577.3,58.8 579.9,64.9 582.5,69.3 585.1,70.8 587.7,69.4 590.2,66.1 592.8,62.5 595.4,60.2 598.0,59.5 600.6,60.1 603.2,60.7 605.8,60.2 608.3,58.0 610.9,54.3 613.5,50.4 616.1,47.5 618.7,46.9 621.2,48.8 623.8,52.3 626.4,56.3 629.0,59.4 631.6,61.0 634.2,61.0 636.8,60.2 639.3,59.8 641.9,60.3 644.5,61.9 647.1,63.9 649.7,65.4 652.2,65.5 654.8,63.7 657.4,60.5 660.0,56.8" fill="none" stroke="#eeedf3" stroke-width="1.6"/>
<text x="40" y="22" fill="#bebaca" font-size="15">Speech waveform (time left to right)</text>
<rect x="100" y="30" width="190" height="148" fill="none" stroke="#4b475c" stroke-width="1" stroke-dasharray="4,4"/>
<rect x="176" y="30" width="190" height="148" fill="none" stroke="#4b475c" stroke-width="1" stroke-dasharray="4,4"/>
<line x1="40" y1="178" x2="660" y2="178" stroke="#9691a5" stroke-width="1.2"/>
<polygon points="100.0,178 100.0,172.6 103.2,172.4 106.3,171.9 109.5,171.0 112.7,169.9 115.8,168.4 119.0,166.6 122.2,164.5 125.3,162.2 128.5,159.7 131.7,156.9 134.8,154.0 138.0,150.9 141.2,147.8 144.3,144.5 147.5,141.3 150.7,138.0 153.8,134.8 157.0,131.6 160.2,128.6 163.3,125.6 166.5,122.9 169.7,120.3 172.8,118.0 176.0,116.0 179.2,114.2 182.3,112.7 185.5,111.5 188.7,110.7 191.8,110.2 195.0,110.0 198.2,110.2 201.3,110.7 204.5,111.5 207.7,112.7 210.8,114.2 214.0,116.0 217.2,118.0 220.3,120.3 223.5,122.9 226.7,125.6 229.8,128.6 233.0,131.6 236.2,134.8 239.3,138.0 242.5,141.3 245.7,144.5 248.8,147.8 252.0,150.9 255.2,154.0 258.3,156.9 261.5,159.7 264.7,162.2 267.8,164.5 271.0,166.6 274.2,168.4 277.3,169.9 280.5,171.0 283.7,171.9 286.8,172.4 290.0,172.6 290.0,178" fill="rgba(196,178,255,0.10)" stroke="none"/><polyline points="100.0,172.6 103.2,172.4 106.3,171.9 109.5,171.0 112.7,169.9 115.8,168.4 119.0,166.6 122.2,164.5 125.3,162.2 128.5,159.7 131.7,156.9 134.8,154.0 138.0,150.9 141.2,147.8 144.3,144.5 147.5,141.3 150.7,138.0 153.8,134.8 157.0,131.6 160.2,128.6 163.3,125.6 166.5,122.9 169.7,120.3 172.8,118.0 176.0,116.0 179.2,114.2 182.3,112.7 185.5,111.5 188.7,110.7 191.8,110.2 195.0,110.0 198.2,110.2 201.3,110.7 204.5,111.5 207.7,112.7 210.8,114.2 214.0,116.0 217.2,118.0 220.3,120.3 223.5,122.9 226.7,125.6 229.8,128.6 233.0,131.6 236.2,134.8 239.3,138.0 242.5,141.3 245.7,144.5 248.8,147.8 252.0,150.9 255.2,154.0 258.3,156.9 261.5,159.7 264.7,162.2 267.8,164.5 271.0,166.6 274.2,168.4 277.3,169.9 280.5,171.0 283.7,171.9 286.8,172.4 290.0,172.6" fill="none" stroke="#c4b2ff" stroke-width="2.2"/><text x="195.0" y="100.0" fill="#c4b2ff" font-size="15" text-anchor="middle">Frame 0</text><polygon points="176.0,178 176.0,172.6 179.2,172.4 182.3,171.9 185.5,171.0 188.7,169.9 191.8,168.4 195.0,166.6 198.2,164.5 201.3,162.2 204.5,159.7 207.7,156.9 210.8,154.0 214.0,150.9 217.2,147.8 220.3,144.5 223.5,141.3 226.7,138.0 229.8,134.8 233.0,131.6 236.2,128.6 239.3,125.6 242.5,122.9 245.7,120.3 248.8,118.0 252.0,116.0 255.2,114.2 258.3,112.7 261.5,111.5 264.7,110.7 267.8,110.2 271.0,110.0 274.2,110.2 277.3,110.7 280.5,111.5 283.7,112.7 286.8,114.2 290.0,116.0 293.2,118.0 296.3,120.3 299.5,122.9 302.7,125.6 305.8,128.6 309.0,131.6 312.2,134.8 315.3,138.0 318.5,141.3 321.7,144.5 324.8,147.8 328.0,150.9 331.2,154.0 334.3,156.9 337.5,159.7 340.7,162.2 343.8,164.5 347.0,166.6 350.2,168.4 353.3,169.9 356.5,171.0 359.7,171.9 362.8,172.4 366.0,172.6 366.0,178" fill="rgba(127,214,224,0.10)" stroke="none"/><polyline points="176.0,172.6 179.2,172.4 182.3,171.9 185.5,171.0 188.7,169.9 191.8,168.4 195.0,166.6 198.2,164.5 201.3,162.2 204.5,159.7 207.7,156.9 210.8,154.0 214.0,150.9 217.2,147.8 220.3,144.5 223.5,141.3 226.7,138.0 229.8,134.8 233.0,131.6 236.2,128.6 239.3,125.6 242.5,122.9 245.7,120.3 248.8,118.0 252.0,116.0 255.2,114.2 258.3,112.7 261.5,111.5 264.7,110.7 267.8,110.2 271.0,110.0 274.2,110.2 277.3,110.7 280.5,111.5 283.7,112.7 286.8,114.2 290.0,116.0 293.2,118.0 296.3,120.3 299.5,122.9 302.7,125.6 305.8,128.6 309.0,131.6 312.2,134.8 315.3,138.0 318.5,141.3 321.7,144.5 324.8,147.8 328.0,150.9 331.2,154.0 334.3,156.9 337.5,159.7 340.7,162.2 343.8,164.5 347.0,166.6 350.2,168.4 353.3,169.9 356.5,171.0 359.7,171.9 362.8,172.4 366.0,172.6" fill="none" stroke="#7fd6e0" stroke-width="2.2"/><text x="271.0" y="100.0" fill="#7fd6e0" font-size="15" text-anchor="middle">Frame 1</text><polygon points="252.0,178 252.0,172.6 255.2,172.4 258.3,171.9 261.5,171.0 264.7,169.9 267.8,168.4 271.0,166.6 274.2,164.5 277.3,162.2 280.5,159.7 283.7,156.9 286.8,154.0 290.0,150.9 293.2,147.8 296.3,144.5 299.5,141.3 302.7,138.0 305.8,134.8 309.0,131.6 312.2,128.6 315.3,125.6 318.5,122.9 321.7,120.3 324.8,118.0 328.0,116.0 331.2,114.2 334.3,112.7 337.5,111.5 340.7,110.7 343.8,110.2 347.0,110.0 350.2,110.2 353.3,110.7 356.5,111.5 359.7,112.7 362.8,114.2 366.0,116.0 369.2,118.0 372.3,120.3 375.5,122.9 378.7,125.6 381.8,128.6 385.0,131.6 388.2,134.8 391.3,138.0 394.5,141.3 397.7,144.5 400.8,147.8 404.0,150.9 407.2,154.0 410.3,156.9 413.5,159.7 416.7,162.2 419.8,164.5 423.0,166.6 426.2,168.4 429.3,169.9 432.5,171.0 435.7,171.9 438.8,172.4 442.0,172.6 442.0,178" fill="none" stroke="none"/><polyline points="252.0,172.6 255.2,172.4 258.3,171.9 261.5,171.0 264.7,169.9 267.8,168.4 271.0,166.6 274.2,164.5 277.3,162.2 280.5,159.7 283.7,156.9 286.8,154.0 290.0,150.9 293.2,147.8 296.3,144.5 299.5,141.3 302.7,138.0 305.8,134.8 309.0,131.6 312.2,128.6 315.3,125.6 318.5,122.9 321.7,120.3 324.8,118.0 328.0,116.0 331.2,114.2 334.3,112.7 337.5,111.5 340.7,110.7 343.8,110.2 347.0,110.0 350.2,110.2 353.3,110.7 356.5,111.5 359.7,112.7 362.8,114.2 366.0,116.0 369.2,118.0 372.3,120.3 375.5,122.9 378.7,125.6 381.8,128.6 385.0,131.6 388.2,134.8 391.3,138.0 394.5,141.3 397.7,144.5 400.8,147.8 404.0,150.9 407.2,154.0 410.3,156.9 413.5,159.7 416.7,162.2 419.8,164.5 423.0,166.6 426.2,168.4 429.3,169.9 432.5,171.0 435.7,171.9 438.8,172.4 442.0,172.6" fill="none" stroke="#c4b2ff" stroke-width="2.2" stroke-dasharray="6,4"/><text x="347.0" y="100.0" fill="#c4b2ff" font-size="15" text-anchor="middle">Frame 2</text>
<line x1="102" y1="198" x2="288" y2="198" stroke="#c4b2ff" stroke-width="1.8" marker-start="url(#features-arr-hi)" marker-end="url(#features-arr-hi)"/>
<text x="195.0" y="218" fill="#eeedf3" font-size="15" text-anchor="middle">L = 25 ms (400 samples)</text>
<line x1="102" y1="236" x2="174" y2="236" stroke="#7fd6e0" stroke-width="1.8" marker-start="url(#features-arr-cy)" marker-end="url(#features-arr-cy)"/>
<text x="172" y="256" fill="#7fd6e0" font-size="15" text-anchor="end">H = 10 ms</text>
<line x1="178" y1="236" x2="288" y2="236" stroke="#9691a5" stroke-width="1.8" marker-start="url(#features-arr)" marker-end="url(#features-arr)"/>
<text x="190" y="256" fill="#bebaca" font-size="15" text-anchor="start">Overlap = 15 ms (60%)</text>
<text x="652" y="122" fill="#bebaca" font-size="15" text-anchor="end">Hamming tapers</text>
<text x="652" y="142" fill="#bebaca" font-size="15" text-anchor="end">edges to 0.08</text>
<text x="652" y="162" fill="#bebaca" font-size="15" text-anchor="end">to cut leakage</text>
</svg><figcaption>Overlapping Hamming windows of length $L = 25\text{ ms}$ advance by a hop of $H = 10\text{ ms}$ (160 samples at 16 kHz), so each adjacent frame shares 15 ms (60%) of audio and edges taper smoothly instead of cutting abruptly.</figcaption></figure>

:::check A 200 ms clip is sampled at 8000 Hz. Using a 25 ms frame and a 10 ms hop with no padding, how many frames do you get?
Convert to samples first: $N = 8000 \times 0.200 = 1600$, $L = 8000 \times 0.025 = 200$, and $H = 8000 \times 0.010 = 80$. Then $\lfloor (1600 - 200)/80 \rfloor + 1 = \lfloor 1400/80 \rfloor + 1 = \lfloor 17.5 \rfloor + 1 = 18$ frames.
:::

## The Short-Time Fourier Transform and the window trade-off

### Computing the STFT and power spectrum

The **Short-Time Fourier Transform (STFT)** applies an $N$-point DFT (computed fast via the FFT, typically with $N$ as the next power of $2$ at or above $L$, padding the extra slots with zeros) to every windowed frame:

$$X[m, k] = \sum_{n=0}^{L-1} x[mH + n]\, w[n]\, e^{-j 2\pi k n / N}$$

Read every symbol in order:

- $m$ is the frame index (time axis).
- $k$ is the frequency bin index ($0$ to $N - 1$), representing frequency $f_k = k\, f_s / N\text{ Hz}$.
- $x[mH + n]$ grabs the $n$-th sample of frame $m$, starting at sample $mH$.
- $w[n]$ is the window weight (such as Hamming).
- $e^{-j 2\pi k n / N}$ compares the windowed frame against a complex sinusoid spinning $k$ cycles per $N$ samples (just as in [Sound as numbers](learn-signal.html)).

Because speech is a real-valued signal, bins above $N / 2$ mirror bins below $N / 2$ (the Nyquist limit). So we keep only the first $N / 2 + 1$ bins, from $0\text{ Hz}$ up to $f_s / 2$. For a $512$-point FFT at $16\text{ kHz}$, that is $257$ unique frequency bins spanning $0$ to $8000\text{ Hz}$, spaced by $16000 / 512 = 31.25\text{ Hz}$.

Each $X[m, k]$ is a complex number containing a magnitude and a phase. Phoneme identity depends primarily on *how much energy* sits at each frequency, not on the exact starting phase of the wave, so speech recognition converts each frame into the **power spectrum**:

$$P[m, k] = \frac{1}{N} \left| X[m, k] \right|^2$$

Quick check on a tiny $N = 4$ frame $x = [1, 0, -1, 0]$ (one cycle of a cosine):

- $k = 0$: $X[0] = 1 + 0 - 1 + 0 = 0$, so $P[0] = 0$.
- $k = 1$: $X[1] = 1(1) + 0 + (-1)(-1) + 0 = 2$, so $|X[1]|^2 = 4$ and $P[1] = 4 / 4 = 1.0$.
- $k = 2$: $X[2] = 1 - 0 - 1 + 0 = 0$, so $P[2] = 0$.
- $k = 3$: $X[3] = 2$, so $P[3] = 1.0$ (the mirror image of $k = 1$).

### The time-frequency trade-off

Once you pick a window duration $T_w$ (in seconds), you are forced into a fundamental trade-off between **time resolution** (how sharply you can tell *when* a sudden event occurred) and **frequency resolution** (how finely you can tell two *close frequencies* apart).

- **Time resolution** scales with window length: $\Delta t \propto T_w$. A shorter window smears sudden clicks and stop releases across fewer milliseconds.
- **Frequency resolution** scales inversely with window length: $\Delta f \propto 1 / T_w$. To tell two close frequencies apart, the window must stay open long enough for the two waves to fall out of step with each other.

Compare three window lengths at $f_s = 16000\text{ Hz}$:

| Window length $T_w$ | Samples $L$ | Typical FFT size $N$ | Unique bins ($N/2 + 1$) | Bin spacing $f_s / N$ | Frequency detail $\approx 1 / T_w$ | Spectrogram type |
|---|---|---|---|---|---|---|
| $5\text{ ms}$ | $80$ | $128$ | $65$ | $125.00\text{ Hz}$ | $200\text{ Hz}$ (poor) | Wideband |
| $25\text{ ms}$ | $400$ | $512$ | $257$ | $31.25\text{ Hz}$ | $40\text{ Hz}$ (balanced) | Compromise (ASR standard) |
| $50\text{ ms}$ | $800$ | $1024$ | $513$ | $15.62\text{ Hz}$ | $20\text{ Hz}$ (good) | Narrowband |

Notice a subtle distinction that trips up many beginners. Padding a $5\text{ ms}$ frame with zeros up to $N = 1024$ gives you closer *bin spacing* ($15.62\text{ Hz}$), which draws a smoother curve between samples, but it adds zero new information. Real frequency resolution (whether two close peaks merge into one lump or stay separated) depends on the **actual window duration** $T_w$, not the zero-padded FFT size.

This trade-off produces the two classic spectrogram styles:

- A **wideband spectrogram** uses a **short window** (about $3\text{ to }5\text{ ms}$). It has **good time resolution** and **poor frequency resolution**. Individual pitch harmonics ($125, 250, 375\text{ Hz}$) blur together into thick dark bands that clearly show the vocal-tract **formants** ($F_1, F_2, F_3$). In voiced regions you see sharp vertical lines (glottal pulse striations), and stop bursts appear razor sharp in time.
- A **narrowband spectrogram** uses a **long window** (about $30\text{ to }50\text{ ms}$). It has **good frequency resolution** and **poor time resolution**. Individual pitch harmonics separate cleanly into fine horizontal stripes, making pitch ($F_0$) easy to read, while rapid bursts and consonant transitions smear sideways in time.

<figure><svg viewBox="0 0 700 250" role="img" aria-label="Comparison of a short-window wideband spectrogram and a long-window narrowband spectrogram of two close tones plus a sharp click">
<defs>
<linearGradient id="features-band" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#c4b2ff" stop-opacity="0.08"/><stop offset="50%" stop-color="#c4b2ff" stop-opacity="0.88"/><stop offset="100%" stop-color="#c4b2ff" stop-opacity="0.08"/></linearGradient>
<linearGradient id="features-blur" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#7fd6e0" stop-opacity="0.0"/><stop offset="50%" stop-color="#7fd6e0" stop-opacity="0.72"/><stop offset="100%" stop-color="#7fd6e0" stop-opacity="0.0"/></linearGradient>
</defs>
<text x="190" y="22" fill="#eeedf3" font-size="15" text-anchor="middle" font-weight="600">Short window (~5 ms): wideband</text>
<rect x="65" y="34" width="250" height="145" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<rect x="66" y="76" width="248" height="46" fill="url(#features-band)"/>
<rect x="186" y="35" width="8" height="143" fill="#7fd6e0" opacity="0.9"/>
<line x1="65" y1="179" x2="315" y2="179" stroke="#9691a5" stroke-width="1.2"/>
<line x1="65" y1="34" x2="65" y2="179" stroke="#9691a5" stroke-width="1.2"/>
<text x="58" y="96" fill="#bebaca" font-size="15" text-anchor="end">440</text>
<text x="58" y="114" fill="#bebaca" font-size="15" text-anchor="end">400</text>
<text x="58" y="177" fill="#bebaca" font-size="15" text-anchor="end">0 Hz</text>
<text x="190" y="198" fill="#7fd6e0" font-size="15" text-anchor="middle">Sharp click</text>
<text x="190" y="220" fill="#bebaca" font-size="15" text-anchor="middle">Two tones blur into one band</text>
<text x="190" y="240" fill="#eeedf3" font-size="15" text-anchor="middle">Good time, poor frequency</text>
<text x="540" y="22" fill="#eeedf3" font-size="15" text-anchor="middle" font-weight="600">Long window (~50 ms): narrowband</text>
<rect x="415" y="34" width="250" height="145" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<rect x="502" y="35" width="76" height="143" fill="url(#features-blur)"/>
<line x1="416" y1="88" x2="664" y2="88" stroke="#c4b2ff" stroke-width="5" opacity="0.92"/>
<line x1="416" y1="108" x2="664" y2="108" stroke="#c4b2ff" stroke-width="5" opacity="0.92"/>
<line x1="415" y1="179" x2="665" y2="179" stroke="#9691a5" stroke-width="1.2"/>
<line x1="415" y1="34" x2="415" y2="179" stroke="#9691a5" stroke-width="1.2"/>
<text x="408" y="93" fill="#bebaca" font-size="15" text-anchor="end">440</text>
<text x="408" y="114" fill="#bebaca" font-size="15" text-anchor="end">400</text>
<text x="408" y="177" fill="#bebaca" font-size="15" text-anchor="end">0 Hz</text>
<text x="540" y="198" fill="#7fd6e0" font-size="15" text-anchor="middle">Smeared click</text>
<text x="540" y="220" fill="#bebaca" font-size="15" text-anchor="middle">Two tones split cleanly apart</text>
<text x="540" y="240" fill="#eeedf3" font-size="15" text-anchor="middle">Good frequency, poor time</text>
</svg><figcaption>Same signal, two window lengths. A short window pins down the click in time but merges 400 Hz and 440 Hz into one band; a long window separates the two tones cleanly but smears the click sideways.</figcaption></figure>

Drag the window-length slider from $5\text{ ms}$ up to $100\text{ ms}$ in the widget below. Watch the $400\text{ Hz}$ and $440\text{ Hz}$ lines split apart as the window grows, while the sharp vertical click in the middle blurs sideways.

{{widget:spectrogram}}

:::check A speech recording is analysed first with a 10 ms window and then with a 40 ms window. What happens to the frequency resolution and the time resolution?
The frequency detail improves by a factor of $4$: $1 / T_w$ drops from $1 / 0.010 = 100\text{ Hz}$ down to $1 / 0.040 = 25\text{ Hz}$, so close frequencies separate much more cleanly. At the same time, time detail gets $4$ times worse, averaging events over $40\text{ ms}$ instead of $10\text{ ms}$.
:::

{{pyq:J26Q1_7}}

## Reading a spectrogram

### The picture

A **spectrogram** stacks the power spectrum (usually in decibels, $\log P[m, k]$) of every frame side by side as an image:

- **Horizontal axis**: time (frame index $m$ or seconds).
- **Vertical axis**: frequency ($0\text{ Hz}$ at the bottom up to $f_s / 2$ at the top).
- **Colour or brightness**: energy strength at that time and frequency (brighter on dark plots, or darker on classic grayscale plots).

### Visual signatures of speech sounds

Every major class of speech sound leaves a recognizable footprint on a spectrogram:

| Sound class | What it looks like | Why |
|---|---|---|
| Silence / pause | Empty dark region | Little acoustic energy at any frequency |
| Vowels (`/a/`, `/i/`, `/u/`) | Strong horizontal **formant bands** ($F_1, F_2, F_3$); vertical striations (wideband) or horizontal harmonics (narrowband) | Voiced glottal buzz excites vocal-tract resonances |
| Unvoiced fricatives (`/s/`, `/sh/`) | Wide cloud of speckled noise with no clear horizontal bars; `/s/` sits high (above $\sim 3.5\text{ kHz}$), `/sh/` sits slightly lower ($\sim 2\text{ to }3\text{ kHz}$) | Turbulent air through a tight gap acts like filtered white noise |
| Unvoiced stops (`/p/`, `/t/`, `/k/`) | A quiet horizontal **closure gap**, followed by a thin, sharp vertical **release burst**, then brief **aspiration** noise | Lips or tongue block airflow completely, then pop open abruptly |
| Nasals (`/m/`, `/n/`) | Faint bands with most energy concentrated low (often a strong nasal murmur below $500\text{ Hz}$) | Sound exits through the damped nasal cavity |
| Glides and vowel transitions (`/w/`, `/j/`) | Bending, sloping formant bands | The mouth smoothly glides from one shape to another |

### Worked walkthrough: reading "seat" (`/s i t/`)

Trace the word "seat" from left to right over $0.5\text{ s}$ on a $0\text{ to }6\text{ kHz}$ schematic spectrogram:

1. **First** $0.13\text{ s}$ (`/s/`): A bright speckled cloud sits above about $3.5\text{ kHz}$ with almost nothing below it. That high-frequency aperiodic noise is the unmistakable signature of `/s/`.
2. **Next** $0.19\text{ s}$ (`/i/`, as in "ee"): The noise shuts off and three steady horizontal bars appear: a very low $F_1$ around $270\text{ Hz}$, a high $F_2$ around $2290\text{ Hz}$, and $F_3$ around $3010\text{ Hz}$. Faint vertical stripes run underneath because the vocal folds are vibrating. That wide gap between low $F_1$ and high $F_2$ identifies the vowel `/i/`.
3. **Quiet gap** ($\sim 0.08\text{ s}$): Energy drops nearly to zero while the tongue tip presses against the alveolar ridge to seal off airflow.
4. **Final** $0.10\text{ s}$ (`/t/`): A razor-thin vertical bar flashes across almost all frequencies at once as trapped air bursts free, followed by a brief puff of fading broadband noise (aspiration).

<figure><svg viewBox="0 0 700 272" role="img" aria-label="Schematic spectrogram of the word seat showing high-frequency noise for s, three formant bands for ee, a silence closure gap, and a vertical release burst for t">
<rect x="70" y="38" width="585" height="180" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<line x1="216" y1="38" x2="216" y2="218" stroke="#4b475c" stroke-width="1" stroke-dasharray="4,4"/>
<line x1="426" y1="38" x2="426" y2="218" stroke="#4b475c" stroke-width="1" stroke-dasharray="4,4"/>
<line x1="510" y1="38" x2="510" y2="218" stroke="#4b475c" stroke-width="1" stroke-dasharray="4,4"/>
<circle cx="110.3" cy="48.3" r="1.9" fill="#7fd6e0" opacity="0.63"/><circle cx="126.1" cy="43.8" r="1.8" fill="#7fd6e0" opacity="0.54"/><circle cx="189.8" cy="112.6" r="2.3" fill="#7fd6e0" opacity="0.80"/><circle cx="160.2" cy="103.2" r="1.7" fill="#7fd6e0" opacity="0.64"/><circle cx="95.9" cy="109.5" r="2.9" fill="#7fd6e0" opacity="0.85"/><circle cx="148.5" cy="54.8" r="2.0" fill="#7fd6e0" opacity="0.61"/><circle cx="198.7" cy="100.3" r="2.8" fill="#7fd6e0" opacity="0.35"/><circle cx="137.8" cy="46.3" r="2.4" fill="#7fd6e0" opacity="0.26"/><circle cx="184.2" cy="102.0" r="2.2" fill="#7fd6e0" opacity="0.69"/><circle cx="153.0" cy="91.4" r="2.7" fill="#7fd6e0" opacity="0.71"/><circle cx="204.8" cy="73.9" r="1.9" fill="#7fd6e0" opacity="0.31"/><circle cx="135.3" cy="51.0" r="2.5" fill="#7fd6e0" opacity="0.75"/><circle cx="181.0" cy="69.6" r="2.0" fill="#7fd6e0" opacity="0.39"/><circle cx="80.4" cy="61.7" r="2.9" fill="#7fd6e0" opacity="0.47"/><circle cx="200.4" cy="55.7" r="2.5" fill="#7fd6e0" opacity="0.82"/><circle cx="121.1" cy="64.3" r="3.1" fill="#7fd6e0" opacity="0.33"/><circle cx="91.2" cy="107.4" r="2.2" fill="#7fd6e0" opacity="0.77"/><circle cx="168.9" cy="63.8" r="2.4" fill="#7fd6e0" opacity="0.33"/><circle cx="93.0" cy="59.3" r="2.6" fill="#7fd6e0" opacity="0.64"/><circle cx="140.8" cy="56.9" r="2.6" fill="#7fd6e0" opacity="0.40"/><circle cx="190.9" cy="100.0" r="2.9" fill="#7fd6e0" opacity="0.70"/><circle cx="129.4" cy="52.9" r="2.4" fill="#7fd6e0" opacity="0.33"/><circle cx="161.4" cy="112.1" r="2.7" fill="#7fd6e0" opacity="0.53"/><circle cx="133.1" cy="45.2" r="2.8" fill="#7fd6e0" opacity="0.30"/><circle cx="203.3" cy="98.8" r="2.2" fill="#7fd6e0" opacity="0.36"/><circle cx="114.2" cy="76.8" r="3.0" fill="#7fd6e0" opacity="0.80"/><circle cx="103.3" cy="64.4" r="2.0" fill="#7fd6e0" opacity="0.59"/><circle cx="129.7" cy="42.9" r="2.2" fill="#7fd6e0" opacity="0.67"/><circle cx="138.7" cy="60.1" r="2.7" fill="#7fd6e0" opacity="0.64"/><circle cx="148.8" cy="84.9" r="2.2" fill="#7fd6e0" opacity="0.40"/><circle cx="131.5" cy="108.5" r="3.0" fill="#7fd6e0" opacity="0.40"/><circle cx="199.6" cy="82.6" r="1.6" fill="#7fd6e0" opacity="0.85"/><circle cx="110.7" cy="80.4" r="3.0" fill="#7fd6e0" opacity="0.58"/><circle cx="203.4" cy="92.2" r="2.1" fill="#7fd6e0" opacity="0.78"/><circle cx="150.2" cy="90.7" r="2.1" fill="#7fd6e0" opacity="0.28"/><circle cx="136.8" cy="96.4" r="1.7" fill="#7fd6e0" opacity="0.88"/><circle cx="151.7" cy="63.5" r="2.6" fill="#7fd6e0" opacity="0.67"/><circle cx="137.9" cy="60.1" r="2.4" fill="#7fd6e0" opacity="0.72"/><circle cx="82.4" cy="102.0" r="3.0" fill="#7fd6e0" opacity="0.73"/><circle cx="172.5" cy="80.1" r="3.1" fill="#7fd6e0" opacity="0.90"/><circle cx="157.5" cy="97.7" r="2.4" fill="#7fd6e0" opacity="0.29"/><circle cx="156.8" cy="59.7" r="1.6" fill="#7fd6e0" opacity="0.74"/><circle cx="198.4" cy="73.8" r="2.5" fill="#7fd6e0" opacity="0.48"/><circle cx="151.1" cy="44.2" r="2.5" fill="#7fd6e0" opacity="0.51"/><circle cx="86.9" cy="52.0" r="2.0" fill="#7fd6e0" opacity="0.32"/><circle cx="114.2" cy="81.8" r="3.1" fill="#7fd6e0" opacity="0.53"/><circle cx="163.6" cy="84.5" r="2.7" fill="#7fd6e0" opacity="0.48"/><circle cx="113.8" cy="107.0" r="2.4" fill="#7fd6e0" opacity="0.82"/><circle cx="161.9" cy="95.1" r="2.0" fill="#7fd6e0" opacity="0.63"/><circle cx="96.8" cy="58.6" r="2.1" fill="#7fd6e0" opacity="0.32"/><circle cx="134.5" cy="97.3" r="2.8" fill="#7fd6e0" opacity="0.67"/><circle cx="115.3" cy="91.2" r="2.1" fill="#7fd6e0" opacity="0.53"/><circle cx="171.5" cy="79.1" r="2.6" fill="#7fd6e0" opacity="0.74"/><circle cx="113.0" cy="99.0" r="2.8" fill="#7fd6e0" opacity="0.87"/><circle cx="190.8" cy="53.5" r="2.4" fill="#7fd6e0" opacity="0.63"/><circle cx="167.3" cy="42.6" r="1.7" fill="#7fd6e0" opacity="0.53"/><circle cx="184.0" cy="58.2" r="3.1" fill="#7fd6e0" opacity="0.50"/><circle cx="163.8" cy="85.0" r="2.3" fill="#7fd6e0" opacity="0.33"/><circle cx="151.2" cy="108.0" r="1.8" fill="#7fd6e0" opacity="0.34"/><circle cx="182.5" cy="110.7" r="1.8" fill="#7fd6e0" opacity="0.75"/><circle cx="106.7" cy="97.8" r="2.9" fill="#7fd6e0" opacity="0.82"/><circle cx="187.8" cy="48.5" r="3.0" fill="#7fd6e0" opacity="0.69"/><circle cx="157.6" cy="82.9" r="2.7" fill="#7fd6e0" opacity="0.83"/><circle cx="174.9" cy="73.6" r="2.0" fill="#7fd6e0" opacity="0.76"/><circle cx="142.0" cy="84.3" r="1.8" fill="#7fd6e0" opacity="0.41"/><circle cx="132.2" cy="51.9" r="2.6" fill="#7fd6e0" opacity="0.77"/><circle cx="107.0" cy="58.4" r="2.8" fill="#7fd6e0" opacity="0.31"/><circle cx="203.5" cy="70.4" r="1.8" fill="#7fd6e0" opacity="0.53"/><circle cx="91.5" cy="101.7" r="2.3" fill="#7fd6e0" opacity="0.42"/><circle cx="153.9" cy="67.9" r="2.0" fill="#7fd6e0" opacity="0.72"/><circle cx="107.7" cy="110.2" r="1.7" fill="#7fd6e0" opacity="0.75"/><circle cx="188.5" cy="55.1" r="2.1" fill="#7fd6e0" opacity="0.45"/><circle cx="195.9" cy="99.1" r="1.7" fill="#7fd6e0" opacity="0.55"/><circle cx="178.4" cy="73.0" r="1.7" fill="#7fd6e0" opacity="0.83"/><circle cx="166.7" cy="48.5" r="2.0" fill="#7fd6e0" opacity="0.73"/><circle cx="111.1" cy="103.1" r="1.7" fill="#7fd6e0" opacity="0.70"/><circle cx="183.1" cy="54.8" r="2.7" fill="#7fd6e0" opacity="0.40"/><circle cx="100.7" cy="69.6" r="2.7" fill="#7fd6e0" opacity="0.89"/><circle cx="134.7" cy="78.5" r="1.9" fill="#7fd6e0" opacity="0.71"/><circle cx="85.9" cy="78.2" r="3.1" fill="#7fd6e0" opacity="0.68"/><circle cx="108.0" cy="69.3" r="2.5" fill="#7fd6e0" opacity="0.82"/><circle cx="112.7" cy="108.0" r="2.6" fill="#7fd6e0" opacity="0.87"/><circle cx="160.9" cy="113.0" r="1.9" fill="#7fd6e0" opacity="0.47"/><circle cx="176.4" cy="80.9" r="1.7" fill="#7fd6e0" opacity="0.31"/><circle cx="168.7" cy="103.8" r="2.8" fill="#7fd6e0" opacity="0.67"/><circle cx="135.6" cy="95.8" r="1.8" fill="#7fd6e0" opacity="0.33"/><circle cx="126.2" cy="78.3" r="1.9" fill="#7fd6e0" opacity="0.43"/><circle cx="83.2" cy="44.6" r="2.1" fill="#7fd6e0" opacity="0.75"/><circle cx="138.4" cy="73.4" r="2.2" fill="#7fd6e0" opacity="0.79"/><circle cx="147.6" cy="104.1" r="2.5" fill="#7fd6e0" opacity="0.42"/><circle cx="98.3" cy="78.8" r="2.3" fill="#7fd6e0" opacity="0.38"/><circle cx="112.1" cy="112.5" r="2.8" fill="#7fd6e0" opacity="0.52"/><circle cx="205.4" cy="81.9" r="2.0" fill="#7fd6e0" opacity="0.79"/><circle cx="128.1" cy="105.5" r="1.9" fill="#7fd6e0" opacity="0.63"/><circle cx="148.0" cy="63.8" r="2.1" fill="#7fd6e0" opacity="0.88"/><circle cx="94.1" cy="92.2" r="3.1" fill="#7fd6e0" opacity="0.77"/><circle cx="149.2" cy="89.3" r="2.8" fill="#7fd6e0" opacity="0.36"/><circle cx="129.5" cy="67.5" r="2.9" fill="#7fd6e0" opacity="0.83"/><circle cx="165.4" cy="62.8" r="1.8" fill="#7fd6e0" opacity="0.65"/><circle cx="97.2" cy="45.6" r="1.9" fill="#7fd6e0" opacity="0.73"/><circle cx="180.3" cy="75.9" r="2.7" fill="#7fd6e0" opacity="0.67"/><circle cx="93.4" cy="45.5" r="2.7" fill="#7fd6e0" opacity="0.61"/><circle cx="187.6" cy="65.7" r="3.1" fill="#7fd6e0" opacity="0.50"/><circle cx="114.5" cy="98.1" r="3.0" fill="#7fd6e0" opacity="0.39"/><circle cx="116.5" cy="64.6" r="2.9" fill="#7fd6e0" opacity="0.44"/><circle cx="178.7" cy="63.1" r="2.2" fill="#7fd6e0" opacity="0.68"/><circle cx="86.8" cy="45.1" r="2.4" fill="#7fd6e0" opacity="0.82"/><circle cx="136.5" cy="106.2" r="2.9" fill="#7fd6e0" opacity="0.51"/><circle cx="94.6" cy="71.9" r="1.9" fill="#7fd6e0" opacity="0.57"/><circle cx="193.1" cy="63.3" r="2.1" fill="#7fd6e0" opacity="0.90"/><circle cx="154.6" cy="49.3" r="2.8" fill="#7fd6e0" opacity="0.29"/><circle cx="94.4" cy="104.9" r="2.6" fill="#7fd6e0" opacity="0.72"/><circle cx="130.6" cy="59.2" r="2.1" fill="#7fd6e0" opacity="0.29"/><circle cx="177.6" cy="72.7" r="1.7" fill="#7fd6e0" opacity="0.36"/><circle cx="149.4" cy="82.5" r="1.7" fill="#7fd6e0" opacity="0.47"/><circle cx="188.9" cy="46.7" r="2.7" fill="#7fd6e0" opacity="0.88"/><circle cx="191.4" cy="97.0" r="2.5" fill="#7fd6e0" opacity="0.41"/><circle cx="94.4" cy="81.5" r="2.6" fill="#7fd6e0" opacity="0.66"/><circle cx="136.8" cy="56.2" r="2.5" fill="#7fd6e0" opacity="0.65"/><circle cx="193.7" cy="107.3" r="1.7" fill="#7fd6e0" opacity="0.45"/><circle cx="139.4" cy="103.0" r="2.5" fill="#7fd6e0" opacity="0.82"/><circle cx="154.6" cy="65.8" r="2.8" fill="#7fd6e0" opacity="0.75"/><circle cx="177.6" cy="95.3" r="2.3" fill="#7fd6e0" opacity="0.47"/><circle cx="167.4" cy="68.8" r="1.9" fill="#7fd6e0" opacity="0.48"/><circle cx="187.9" cy="77.3" r="2.2" fill="#7fd6e0" opacity="0.47"/><circle cx="122.8" cy="81.1" r="2.1" fill="#7fd6e0" opacity="0.87"/><circle cx="143.7" cy="62.9" r="2.2" fill="#7fd6e0" opacity="0.66"/><circle cx="142.1" cy="52.3" r="2.5" fill="#7fd6e0" opacity="0.40"/><circle cx="205.3" cy="53.8" r="2.9" fill="#7fd6e0" opacity="0.70"/><circle cx="156.2" cy="70.8" r="2.2" fill="#7fd6e0" opacity="0.64"/><circle cx="174.2" cy="80.2" r="2.5" fill="#7fd6e0" opacity="0.41"/><circle cx="194.8" cy="42.5" r="1.8" fill="#7fd6e0" opacity="0.67"/><circle cx="171.2" cy="51.0" r="3.0" fill="#7fd6e0" opacity="0.70"/><circle cx="109.6" cy="102.1" r="3.0" fill="#7fd6e0" opacity="0.40"/><circle cx="107.1" cy="51.2" r="2.3" fill="#7fd6e0" opacity="0.72"/><circle cx="563.2" cy="65.0" r="1.5" fill="#bebaca" opacity="0.50"/><circle cx="538.0" cy="89.0" r="1.5" fill="#bebaca" opacity="0.42"/><circle cx="599.1" cy="175.5" r="1.5" fill="#bebaca" opacity="0.27"/><circle cx="595.8" cy="117.5" r="1.5" fill="#bebaca" opacity="0.38"/><circle cx="597.3" cy="172.1" r="1.5" fill="#bebaca" opacity="0.31"/><circle cx="570.2" cy="60.3" r="1.5" fill="#bebaca" opacity="0.32"/><circle cx="548.0" cy="154.8" r="1.5" fill="#bebaca" opacity="0.18"/><circle cx="588.8" cy="142.9" r="1.5" fill="#bebaca" opacity="0.19"/><circle cx="578.1" cy="154.7" r="1.5" fill="#bebaca" opacity="0.33"/><circle cx="591.5" cy="105.3" r="1.5" fill="#bebaca" opacity="0.35"/><circle cx="570.6" cy="75.5" r="1.5" fill="#bebaca" opacity="0.48"/><circle cx="593.0" cy="88.7" r="1.5" fill="#bebaca" opacity="0.46"/><circle cx="586.8" cy="141.9" r="1.5" fill="#bebaca" opacity="0.34"/><circle cx="566.2" cy="93.1" r="1.5" fill="#bebaca" opacity="0.43"/><circle cx="548.6" cy="67.9" r="1.5" fill="#bebaca" opacity="0.51"/><circle cx="540.2" cy="80.5" r="1.5" fill="#bebaca" opacity="0.38"/><circle cx="569.4" cy="115.5" r="1.5" fill="#bebaca" opacity="0.45"/><circle cx="537.4" cy="89.4" r="1.5" fill="#bebaca" opacity="0.21"/><circle cx="563.7" cy="119.9" r="1.5" fill="#bebaca" opacity="0.34"/><circle cx="585.6" cy="109.5" r="1.5" fill="#bebaca" opacity="0.34"/><circle cx="563.0" cy="97.1" r="1.5" fill="#bebaca" opacity="0.42"/><circle cx="554.3" cy="141.3" r="1.5" fill="#bebaca" opacity="0.32"/><circle cx="554.7" cy="123.4" r="1.5" fill="#bebaca" opacity="0.31"/><circle cx="597.5" cy="166.3" r="1.5" fill="#bebaca" opacity="0.38"/><circle cx="569.3" cy="49.8" r="1.5" fill="#bebaca" opacity="0.22"/><circle cx="585.5" cy="78.7" r="1.5" fill="#bebaca" opacity="0.26"/><circle cx="542.8" cy="87.1" r="1.5" fill="#bebaca" opacity="0.18"/><circle cx="560.0" cy="88.9" r="1.5" fill="#bebaca" opacity="0.23"/><circle cx="597.0" cy="111.8" r="1.5" fill="#bebaca" opacity="0.27"/><circle cx="583.1" cy="166.6" r="1.5" fill="#bebaca" opacity="0.37"/><circle cx="591.2" cy="104.5" r="1.5" fill="#bebaca" opacity="0.45"/><circle cx="582.7" cy="172.0" r="1.5" fill="#bebaca" opacity="0.38"/><circle cx="553.7" cy="117.4" r="1.5" fill="#bebaca" opacity="0.27"/><circle cx="568.3" cy="96.1" r="1.5" fill="#bebaca" opacity="0.34"/><circle cx="540.9" cy="94.7" r="1.5" fill="#bebaca" opacity="0.42"/><circle cx="552.9" cy="105.3" r="1.5" fill="#bebaca" opacity="0.49"/><circle cx="547.8" cy="127.9" r="1.5" fill="#bebaca" opacity="0.38"/><circle cx="553.5" cy="74.0" r="1.5" fill="#bebaca" opacity="0.36"/><circle cx="599.1" cy="139.7" r="1.5" fill="#bebaca" opacity="0.50"/><circle cx="582.8" cy="82.6" r="1.5" fill="#bebaca" opacity="0.36"/><circle cx="541.0" cy="84.6" r="1.5" fill="#bebaca" opacity="0.43"/><circle cx="600.9" cy="132.5" r="1.5" fill="#bebaca" opacity="0.34"/><circle cx="599.8" cy="69.2" r="1.5" fill="#bebaca" opacity="0.44"/><circle cx="531.1" cy="154.9" r="1.5" fill="#bebaca" opacity="0.26"/>
<line x1="224" y1="123.5" x2="224" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="235" y1="123.5" x2="235" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="246" y1="123.5" x2="246" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="257" y1="123.5" x2="257" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="268" y1="123.5" x2="268" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="279" y1="123.5" x2="279" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="290" y1="123.5" x2="290" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="301" y1="123.5" x2="301" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="312" y1="123.5" x2="312" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="323" y1="123.5" x2="323" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="334" y1="123.5" x2="334" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="345" y1="123.5" x2="345" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="356" y1="123.5" x2="356" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="367" y1="123.5" x2="367" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="378" y1="123.5" x2="378" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="389" y1="123.5" x2="389" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="400" y1="123.5" x2="400" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/><line x1="411" y1="123.5" x2="411" y2="216" stroke="#c4b2ff" stroke-width="1.2" opacity="0.22"/>
<rect x="222" y="204.9" width="198" height="10" rx="4" fill="#c4b2ff" opacity="0.95"/>
<rect x="222" y="144.3" width="198" height="10" rx="4" fill="#c4b2ff" opacity="0.80"/>
<rect x="222" y="123.2" width="198" height="9" rx="4" fill="#c4b2ff" opacity="0.58"/>
<rect x="515" y="42" width="9" height="172" rx="2" fill="#7fd6e0" opacity="0.95"/>
<text x="143" y="25" fill="#7fd6e0" font-size="15" text-anchor="middle">/s/ fricative</text>
<text x="321" y="25" fill="#c4b2ff" font-size="15" text-anchor="middle">/i/ vowel ("ee")</text>
<text x="468" y="25" fill="#bebaca" font-size="15" text-anchor="middle">closure</text>
<text x="568" y="25" fill="#7fd6e0" font-size="15" text-anchor="middle">/t/ burst</text>
<text x="143" y="156" fill="#bebaca" font-size="15" text-anchor="middle">noise above</text>
<text x="143" y="176" fill="#bebaca" font-size="15" text-anchor="middle">~3.5 kHz</text>
<text x="434" y="213.9" fill="#c4b2ff" font-size="15" text-anchor="start">F1 (270)</text>
<text x="434" y="155.3" fill="#c4b2ff" font-size="15" text-anchor="start">F2 (2.3k)</text>
<text x="434" y="129.7" fill="#c4b2ff" font-size="15" text-anchor="start">F3 (3.0k)</text>
<text x="468" y="80" fill="#bebaca" font-size="15" text-anchor="middle">quiet</text>
<text x="468" y="99" fill="#bebaca" font-size="15" text-anchor="middle">gap</text>
<text x="572" y="198" fill="#bebaca" font-size="15" text-anchor="middle">aspiration</text>
<line x1="70" y1="218" x2="655" y2="218" stroke="#9691a5" stroke-width="1.2"/>
<line x1="70" y1="38" x2="70" y2="218" stroke="#9691a5" stroke-width="1.2"/>
<text x="62" y="48" fill="#bebaca" font-size="15" text-anchor="end">6 kHz</text>
<text x="62" y="133.0" fill="#bebaca" font-size="15" text-anchor="end">3 kHz</text>
<text x="62" y="218" fill="#bebaca" font-size="15" text-anchor="end">0</text>
<text x="70" y="240" fill="#bebaca" font-size="15" text-anchor="start">0 s</text>
<text x="362" y="240" fill="#eeedf3" font-size="15" text-anchor="middle">Time</text>
<text x="655" y="240" fill="#bebaca" font-size="15" text-anchor="end">0.5 s</text>
<text x="362" y="262" fill="#bebaca" font-size="15" text-anchor="middle">Brighter marks = stronger energy at that time and frequency</text>
</svg><figcaption>Schematic spectrogram of the word "seat" (/s i t/): high-frequency noise for /s/, three horizontal formant bands ($F_1, F_2, F_3$) for /i/, a quiet closure gap, and a sharp vertical release burst for /t/ followed by brief aspiration.</figcaption></figure>

:::check You inspect a spectrogram and see a 60 ms silent gap followed immediately by a sharp vertical spike across all frequencies, and then a vowel whose $F_1$ is low and $F_2$ is high. What sequence of sound types occurred?
A stop consonant (closure gap plus release burst, such as `/p/`, `/t/`, or `/k/`) followed by a high front vowel like `/i/` ("ee").
:::

## The mel filterbank

### Why linear hertz wastes effort

A $512$-point FFT hands you $257$ evenly spaced bins from $0$ to $8000\text{ Hz}$, each $31.25\text{ Hz}$ wide. That treats $200\text{ to }400\text{ Hz}$ with the exact same importance as $4000\text{ to }4200\text{ Hz}$. Human ears do not hear that way. From [How people make and hear speech](learn-speech.html), the cochlea separates low frequencies far more finely than high frequencies: the jump from $200\text{ Hz}$ to $400\text{ Hz}$ sounds like a whole octave, while $4000\text{ Hz}$ to $4200\text{ Hz}$ sounds like a tiny nudge.

### The mel scale formula

The **mel scale** warps frequency in hertz ($f$) into perceptual units called **mels** ($m$):

$$m = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right)$$

And its inverse converts back from mels to hertz:

$$f = 700 \left(10^{m / 2595} - 1\right)$$

Check the scaling on a $200\text{ Hz}$ gap in two places:

- Low end: $200\text{ Hz} \to 283.23\text{ mel}$ and $400\text{ Hz} \to 509.38\text{ mel}$. Difference: $226.15\text{ mel}$.
- High end: $4000\text{ Hz} \to 2146.06\text{ mel}$ and $4200\text{ Hz} \to 2193.03\text{ mel}$. Difference: $46.96\text{ mel}$.

The same $200\text{ Hz}$ step feels almost five times larger at $200\text{ Hz}$ than at $4000\text{ Hz}$. Below about $1000\text{ Hz}$ ($999.99\text{ mel}$) the scale is nearly linear; above $1000\text{ Hz}$ it flattens logarithmically.

### Building triangular filters with real numbers

A **mel filterbank** groups the dense linear FFT bins into a smaller number $M$ (typically $20\text{ to }40$ for MFCCs, or $40\text{ to }80$ for modern neural nets) of overlapping **triangular filters** that are evenly spaced in *mels*. Each filter $H_i(f)$ rises linearly from $0$ at edge $f_{i-1}$, peaks at $1$ at centre $f_i$, and falls linearly back to $0$ at edge $f_{i+1}$.

To build $M$ filters covering $[f_{\min}, f_{\max}]$, you need $M + 2$ boundary points:

1. Convert $f_{\min}$ and $f_{\max}$ to mels: $m_{\min}$ and $m_{\max}$.
2. Space $M + 2$ points evenly between $m_{\min}$ and $m_{\max}$.
3. Convert every point back to hertz to get $f_0, f_1, \dots, f_{M+1}$.
4. (In code) map each hertz edge to its nearest FFT bin index using $b_i = \lfloor (N + 1) f_i / f_s \rfloor$.
5. For each filter $i = 1 \dots M$, compute its weighted energy sum over the power spectrum:
   $$E_i = \sum_{k} H_i[k]\, P[k]$$

Work a complete small example with $M = 4$ **filters from** $0$ **to** $4000\text{ Hz}$ ($6$ boundary points):

- $m_{\min} = 2595 \log_{10}(1 + 0/700) = 0.00\text{ mel}$.
- $m_{\max} = 2595 \log_{10}(1 + 4000/700) = 2146.06\text{ mel}$.
- Equal step in mel: $2146.06 / (4 + 1) = 429.21\text{ mel}$.

Convert each point back with $f = 700(10^{m/2595} - 1)$:

| Point | Mel value | Frequency (Hz) | Nearest bin ($N = 512, f_s = 8000$) |
|---|---|---|---|
| $0$ | $0.00$ | $0.0$ | $0$ |
| $1$ | $429.21$ | $324.5$ | $20$ |
| $2$ | $858.43$ | $799.3$ | $51$ |
| $3$ | $1287.64$ | $1494.3$ | $95$ |
| $4$ | $1716.85$ | $2511.4$ | $161$ |
| $5$ | $2146.06$ | $4000.0$ | $256$ |

Look at how the four triangular filters widen as frequency increases:

- Filter 1: $[0.0,\; 324.5,\; 799.3]\text{ Hz}$, base width $799.3\text{ Hz}$.
- Filter 2: $[324.5,\; 799.3,\; 1494.3]\text{ Hz}$, base width $1169.8\text{ Hz}$.
- Filter 3: $[799.3,\; 1494.3,\; 2511.4]\text{ Hz}$, base width $1712.1\text{ Hz}$.
- Filter 4: $[1494.3,\; 2511.4,\; 4000.0]\text{ Hz}$, base width $2505.7\text{ Hz}$.

Now pass a toy power spectrum with three tones through Filter 1 ($f_0 = 0.0, f_1 = 324.5, f_2 = 799.3\text{ Hz}$) in Python:

```python
import math
def to_mel(f): return 2595 * math.log10(1 + f / 700)
def to_hz(m):  return 700 * (10 ** (m / 2595) - 1)

m_pts = [i * to_mel(4000) / 5 for i in range(6)]
f0, f1, f2 = [to_hz(m) for m in m_pts[:3]]
tones = [(200, 10.0), (500, 4.0), (1500, 20.0)]
energy = 0.0
for fq, pwr in tones:
    if f0 <= fq <= f1:   w = (fq - f0) / (f1 - f0)
    elif f1 < fq <= f2:  w = (f2 - fq) / (f2 - f1)
    else:                w = 0.0
    print(f"tone {fq} Hz: w={w:.3f}, contrib={w * pwr:.3f}")
    energy += w * pwr
print(f"Filter 1 energy = {energy:.3f}, ln(E1) = {math.log(energy):.3f}")
```

Output:

```text
tone 200 Hz: w=0.616, contrib=6.164
tone 500 Hz: w=0.630, contrib=2.521
tone 1500 Hz: w=0.000, contrib=0.000
Filter 1 energy = 8.685, ln(E1) = 2.162
```

Filter 1 pools energy near its peak around $325\text{ Hz}$ and completely ignores the $1500\text{ Hz}$ tone. Overlapping triangles also smooth away small shifts in frequency so two slightly different pronunciations of the same vowel give similar filterbank energies.

Click both play buttons in the widget below with the default $200\text{ Hz}$ gap, then raise the number of filters to $26$ and observe how tightly they cluster below $1000\text{ Hz}$ compared with above $4000\text{ Hz}$.

{{widget:mel}}

:::check Compute the mel difference for a 200 Hz gap from 500 to 700 Hz, and compare it with 3000 to 3200 Hz. (Use $m = 2595 \log_{10}(1 + f / 700)$.)
At $500\text{ Hz}$: $m = 2595 \log_{10}(1 + 500/700) \approx 607.45\text{ mel}$. At $700\text{ Hz}$: $m = 2595 \log_{10}(2) \approx 781.17\text{ mel}$. Gap: $781.17 - 607.45 = 173.72\text{ mel}$ (unrounded difference $173.73\text{ mel}$). At $3000\text{ Hz}$: $m \approx 1876.45\text{ mel}$; at $3200\text{ Hz}$: $m \approx 1935.78\text{ mel}$. Gap: $1935.78 - 1876.45 = 59.33\text{ mel}$. The low-end $200\text{ Hz}$ jump is nearly three times larger on the mel scale.
:::

## Log compression and the DCT

### Why take the logarithm

After the mel filterbank, each frame is a list of $M$ positive energies $E_1, \dots, E_M$. Next we take the logarithm of each energy: $\ln(E_i)$ (some implementations use $\log_{10}$ or dB, which only rescales the values by a constant).

Two reasons drive this step:

1. **Human loudness perception:** Your ear does not perceive a sound with $10\times$ more acoustic power as $10\times$ louder; it perceives loudness roughly logarithmically. A quiet consonant and a loud vowel can sit in the same reasonable numeric range after taking $\log$.
2. **Separating source from filter:** From [How people make and hear speech](learn-speech.html), speech power is the *product* of the source spectrum and the vocal-tract filter: $S[k] = E_{\text{src}}[k] \cdot H_{\text{tract}}[k]$. Taking a log turns multiplication into addition:
   $$\ln S[k] = \ln E_{\text{src}}[k] + \ln H_{\text{tract}}[k]$$

See what happens to a loud frame versus a quiet frame when every filterbank energy is multiplied by $10$:

- Quiet frame $E = [10, 100, 50, 2]$ versus loud frame $10E = [100, 1000, 500, 20]$.
- On the **linear** scale, the difference is $[90, 900, 450, 18]$, completely distorted by frequency.
- On the **natural log** scale, $\ln(E) = [2.303, 4.605, 3.912, 0.693]$ and $\ln(10E) = [4.605, 6.908, 6.215, 2.996]$. Every single bin shifts up by the exact same constant: $\ln(10) = 2.303$.

### Why apply the Discrete Cosine Transform (DCT)

After log compression you have a list of $M$ **log-mel filterbank energies**. Stopping here is actually what modern neural networks do (see the final section). Classical MFCCs take one more step: the **Discrete Cosine Transform (DCT)** across the $M$ log-mel values:

$$c_n = \sum_{m=0}^{M-1} \ln(E_{m+1}) \cos\!\left(\frac{\pi n (m + 0.5)}{M}\right), \qquad n = 0, 1, \dots, M - 1$$

Here $m$ indexes the mel filter ($0$ to $M - 1$), $n$ indexes the output **cepstral coefficient**, and $c_n$ measures how strongly the log-mel curve matches a cosine waving $n/2$ cycles across the filterbank.

Why run a cosine transform on a spectrum? It gives you two huge wins at once:

1. **Separating the spectral envelope from pitch ripple.** The smooth arch across the log-mel curve comes from the vocal-tract shape (**spectral envelope**), which tells you the phoneme. Fast up-and-down wiggles across the curve come from pitch harmonics or noise jitter. Just like a Fourier transform separates slow waves from fast waves, the **low-index** DCT coefficients capture the smooth envelope, and the **high-index** coefficients capture the fast ripple. Keeping only the first $12\text{ to }13$ coefficients drops the unwanted ripple and compresses $26\text{ to }40$ bins down to $13$ numbers. (Because this is a transform of a log-spectrum, the result is called the **cepstrum**, an anagram of *spectrum*, and the index axis $n$ is called **quefrency**, an anagram of *frequency*.)
2. **Decorrelating the features.** Adjacent mel filters overlap heavily, so if filter $5$ rises, filters $4$ and $6$ rise too. Classical HMM-GMM recognisers (covered in the next two lessons) normally assume **diagonal covariance matrices**, which treat every feature dimension as uncorrelated with the others. The DCT's cosine basis functions are orthogonal, so the resulting MFCCs are roughly uncorrelated, matching what HMM-GMM models expect.

### Worked 4-filter DCT example by hand

Compare two 4-bin log-mel vectors that have the exact same average value ($2.5$, sum $10$):

- A **smooth envelope** sloping gently downward: $y_{\text{env}} = [4, 3, 2, 1]$.
- A **fast pitch-like ripple** jumping up and down every bin: $y_{\text{rip}} = [4, 1, 4, 1]$.

First write out the four cosine rows for $M = 4$ using $\cos(\pi n (m + 0.5) / 4)$:

- $n = 0$: $[1.0000,\; 1.0000,\; 1.0000,\; 1.0000]$ (measures overall level)
- $n = 1$: $[0.9239,\; 0.3827,\; -0.3827,\; -0.9239]$ (slow tilt: low minus high)
- $n = 2$: $[0.7071,\; -0.7071,\; -0.7071,\; 0.7071]$ (single arch: edges minus middle)
- $n = 3$: $[0.3827,\; -0.9239,\; 0.9239,\; -0.3827]$ (fast alternating ripple)

Now multiply element-by-element and add:

| Coeff | Smooth envelope $[4, 3, 2, 1]$ | Fast ripple $[4, 1, 4, 1]$ |
|---|---|---|
| $c_0$ (average loudness) | $4 + 3 + 2 + 1 = \mathbf{10.00}$ | $4 + 1 + 4 + 1 = \mathbf{10.00}$ |
| $c_1$ (broad tilt) | $3.696 + 1.148 - 0.765 - 0.924 = \mathbf{3.15}$ | $3.696 + 0.383 - 1.531 - 0.924 = \mathbf{1.62}$ |
| $c_2$ (arch) | $2.828 - 2.121 - 1.414 + 0.707 = \mathbf{0.00}$ | $2.828 - 0.707 - 2.828 + 0.707 = \mathbf{0.00}$ |
| $c_3$ (fast ripple) | $1.531 - 2.772 + 1.848 - 0.383 = \mathbf{0.22}$ | $1.531 - 0.924 + 3.696 - 0.383 = \mathbf{3.92}$ |

Look at that contrast. For the smooth envelope, almost all variation sits in $c_1 = 3.15$ and $c_3$ is tiny ($0.22$). For the fast alternating ripple, $c_3$ jumps to $3.92$. When you keep the low coefficients and discard the high ones, you preserve the smooth vocal-tract shape and filter out rapid ripples.

(Note: $c_0$ is proportional to overall log loudness. In practice, systems either keep $c_0$ through $c_{12}$ for $13$ coefficients, or replace $c_0$ with the frame's raw log-energy $E = \ln \sum x[n]^2$ alongside $c_1$ through $c_{12}$, again giving $13$ numbers.)

:::check A flat log-mel vector is $y = [2, 2, 2, 2]$. What are $c_0, c_1, c_2, c_3$ from the DCT formula above?
$c_0 = 2 + 2 + 2 + 2 = 8.00$, and $c_1 = c_2 = c_3 = 0.00$ because each oscillating cosine row sums to zero. Only the overall loudness term survives.
:::

## MFCCs end to end, plus deltas

### All seven steps in one view

Putting every stage together transforms a raw speech waveform into one compact feature vector every $10\text{ ms}$. Trace the data shape for a $1\text{-second}$ recording at $16\text{ kHz}$ ($25\text{ ms}$ frame, $10\text{ ms}$ hop, $512$-point FFT, $26$ mel filters):

| Step | Operation | Shape after step | Main reason |
|---|---|---|---|
| 1 | **Pre-emphasis** ($x[n] - \alpha x[n-1]$) | $16{,}000$ samples | Boost attenuated high frequencies so higher formants stand out |
| 2 | **Framing** ($L = 400$, $H = 160$) | $98 \times 400$ | Speech is quasi-stationary over $20\text{ to }25\text{ ms}$ |
| 3 | **Windowing** (Hamming) | $98 \times 400$ | Taper frame edges to suppress spectral leakage |
| 4 | **FFT & power spectrum** ($\frac{1}{N}\lvert X[k]\rvert^2$) | $98 \times 257$ | Measure energy per frequency; drop phase |
| 5 | **Mel filterbank** ($26$ triangles) | $98 \times 26$ | Pool energy on a perceptual frequency scale |
| 6 | **Log compression** ($\ln E_i$) | $98 \times 26$ | Match logarithmic loudness; turn source $\times$ filter into a sum |
| 7 | **DCT** (keep first $13$) | $98 \times 13$ | Decorrelate features; keep smooth vocal-tract envelope |

<figure><svg viewBox="0 0 700 264" role="img" aria-label="End-to-end MFCC extraction pipeline showing all seven steps plus deltas and the data shape for a one-second 16 kHz clip">
<defs><marker id="features-parr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 1 1 L 9 5 L 1 9 z" fill="#9691a5"/></marker></defs>
<text x="350" y="18" fill="#bebaca" font-size="15" text-anchor="middle">Shapes for 1 second of 16 kHz audio (25 ms window, 10 ms hop, 512-pt FFT, 26 mel filters)</text>
<rect x="25" y="34" width="146" height="56" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/><text x="98.0" y="60" fill="#eeedf3" font-size="15" text-anchor="middle">1. Pre-emphasis</text><text x="98.0" y="80" fill="#bebaca" font-size="15" text-anchor="middle">16,000 samples</text><line x1="173" y1="62.0" x2="190" y2="62.0" stroke="#9691a5" stroke-width="1.8" marker-end="url(#features-parr)"/><rect x="193" y="34" width="146" height="56" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/><text x="266.0" y="60" fill="#eeedf3" font-size="15" text-anchor="middle">2. Framing</text><text x="266.0" y="80" fill="#bebaca" font-size="15" text-anchor="middle">98 x 400</text><line x1="341" y1="62.0" x2="358" y2="62.0" stroke="#9691a5" stroke-width="1.8" marker-end="url(#features-parr)"/><rect x="361" y="34" width="146" height="56" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/><text x="434.0" y="60" fill="#eeedf3" font-size="15" text-anchor="middle">3. Windowing</text><text x="434.0" y="80" fill="#bebaca" font-size="15" text-anchor="middle">98 x 400</text><line x1="509" y1="62.0" x2="526" y2="62.0" stroke="#9691a5" stroke-width="1.8" marker-end="url(#features-parr)"/><rect x="529" y="34" width="146" height="56" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/><text x="602.0" y="60" fill="#eeedf3" font-size="15" text-anchor="middle">4. FFT &amp; power</text><text x="602.0" y="80" fill="#bebaca" font-size="15" text-anchor="middle">98 x 257</text><path d="M 602.0 92 L 602.0 123.0 L 98.0 123.0 L 98.0 152" fill="none" stroke="#9691a5" stroke-width="1.8" marker-end="url(#features-parr)"/><rect x="25" y="156" width="146" height="56" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/><text x="98.0" y="182" fill="#eeedf3" font-size="15" text-anchor="middle">5. Mel filterbank</text><text x="98.0" y="202" fill="#bebaca" font-size="15" text-anchor="middle">98 x 26</text><line x1="173" y1="184.0" x2="190" y2="184.0" stroke="#9691a5" stroke-width="1.8" marker-end="url(#features-parr)"/><rect x="193" y="156" width="146" height="56" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="2.2"/><text x="266.0" y="182" fill="#eeedf3" font-size="15" text-anchor="middle">6. Log energy</text><text x="266.0" y="202" fill="#7fd6e0" font-size="15" text-anchor="middle">98 x 26</text><line x1="341" y1="184.0" x2="358" y2="184.0" stroke="#9691a5" stroke-width="1.8" marker-end="url(#features-parr)"/><rect x="361" y="156" width="146" height="56" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2.2"/><text x="434.0" y="182" fill="#eeedf3" font-size="15" text-anchor="middle">7. DCT (keep 13)</text><text x="434.0" y="202" fill="#c4b2ff" font-size="15" text-anchor="middle">98 x 13 MFCCs</text><line x1="509" y1="184.0" x2="526" y2="184.0" stroke="#9691a5" stroke-width="1.8" marker-end="url(#features-parr)"/><rect x="529" y="156" width="146" height="56" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/><text x="602.0" y="182" fill="#eeedf3" font-size="15" text-anchor="middle">8. + Delta, DD</text><text x="602.0" y="202" fill="#bebaca" font-size="15" text-anchor="middle">98 x 39</text><text x="266.0" y="236" fill="#7fd6e0" font-size="15" text-anchor="middle">Neural nets</text><text x="266.0" y="255" fill="#7fd6e0" font-size="15" text-anchor="middle">stop here</text><text x="434.0" y="236" fill="#c4b2ff" font-size="15" text-anchor="middle">12 MFCCs + E</text><text x="434.0" y="255" fill="#c4b2ff" font-size="15" text-anchor="middle">or c0..c12</text><text x="602.0" y="236" fill="#bebaca" font-size="15" text-anchor="middle">HMM-GMM</text><text x="602.0" y="255" fill="#bebaca" font-size="15" text-anchor="middle">standard</text>
</svg><figcaption>The full MFCC pipeline with tensor shapes at each stage. Classical HMM-GMM systems go all the way to 39 features (static + delta + delta-delta); modern neural models usually stop at step 6 (log-mel filterbank energies, often 40 to 80 bins).</figcaption></figure>

### Adding velocity and acceleration (deltas)

Each MFCC vector describes one frozen snapshot, as if a recogniser were looking at isolated photographs. Yet transitions carry huge clues: a diphthong glides from one vowel to another, and the rapid change right after a stop burst distinguishes `/b/` from `/d/` and `/g/`.

To capture frame-to-frame motion, classical systems append first and second time derivatives:

- **Delta** ($\Delta$) features measure velocity (how fast each MFCC is rising or falling around frame $t$).
- **Delta-delta** ($\Delta\Delta$) features measure acceleration (apply the exact same formula to the $\Delta$ sequence).

The standard linear-regression delta formula over a neighbourhood of $\pm N$ frames (commonly $N = 2$) is:

$$\Delta c_t = \frac{\sum_{n=1}^{N} n \left(c_{t+n} - c_{t-n}\right)}{2 \sum_{n=1}^{N} n^2}$$

Work an example at the centre frame ($t = 2$, value $2.5$) of a single coefficient across five frames: $c = [1.0,\; 1.5,\; 2.5,\; 3.5,\; 4.0]$.

- With $N = 1$ (just one neighbour on each side, denominator $2 \times 1^2 = 2$):
  $$\Delta c_2 = \frac{1(3.5 - 1.5)}{2} = \frac{2.0}{2} = +1.00$$
- With $N = 2$ (two neighbours on each side, denominator $2(1^2 + 2^2) = 10$):
  $$\Delta c_2 = \frac{1(3.5 - 1.5) + 2(4.0 - 1.0)}{10} = \frac{2.0 + 6.0}{10} = +0.80$$

The positive slope shows that this coefficient is climbing steadily as the tongue moves.

Stacking $13$ static features ($12$ MFCCs plus frame energy, or $c_0\dots c_{12}$), $13$ deltas, and $13$ delta-deltas gives the famous $39$-dimensional MFCC feature vector per frame ($98 \times 39$ for our $1\text{-second}$ clip).

:::extra Cepstral Mean and Variance Normalisation (CMVN)
Not asked in these papers, but common in real systems: different microphones and rooms multiply the signal by a fixed frequency filter, which adds a constant offset to every log-mel bin and every MFCC across an utterance. Subtracting the utterance mean from each MFCC dimension (and often dividing by its standard deviation) removes that constant microphone tilt so the features depend on the speaker's sounds rather than the recording channel.
:::

:::check A single MFCC coefficient across five frames is $[2, 4, 6, 8, 10]$. Compute $\Delta$ at the middle frame using $N = 2$.
With $N = 2$, the denominator is $2(1^2 + 2^2) = 10$. The numerator is $1(8 - 4) + 2(10 - 2) = 4 + 16 = 20$. So $\Delta = 20 / 10 = +2.00$, which matches the exact rise of $2$ per frame.
:::

{{pyq:M25Q1_4}}

{{pyq:M25Q2_7}}

## What modern neural systems use instead

If MFCCs were engineered so carefully, why do modern deep-learning speech recognisers (CNNs, Transformers, Conformers) almost never use them?

Go back to the two reasons the DCT existed:

1. **Diagonal-covariance HMM-GMMs needed uncorrelated features.** Neural networks have learned weight matrices in their very first layer that combine correlated inputs effortlessly. They do not need the DCT to decorrelate anything.
2. **Keeping only** $13$ **coefficients threw away detail.** The DCT compresses and discards higher-quefrency structure. With abundant data and GPU compute, neural models prefer to keep the full resolution and decide for themselves which cues matter.

Most modern speech models therefore stop right after **step 6** and take **log-mel filterbank energies** (commonly $40$ to $80$ mel bins per frame, often without deltas because CNNs and attention already see multiple neighbouring frames at once). Better still, adjacent mel bins sit in frequency order, which lets 2-D convolutions slide small detectors across both time and frequency just like on a photograph.

And newer **self-supervised** models (such as wav2vec 2.0 and HuBERT, ahead in later lessons) go one step further and skip hand-crafted filterbanks entirely, feeding the **raw waveform** into learned 1-D convolutional layers.

| Feature representation | Pipeline stop point | Typical size per frame | Main strength | Main drawback |
|---|---|---|---|---|
| **MFCC** + $\Delta, \Delta\Delta$ | Step 7 + derivatives | $39$ | Compact, roughly uncorrelated, ideal for HMM-GMM | Discards fine spectral detail; DCT scrambles local frequency order |
| **Log-mel filterbank** | Step 6 | $40\text{ to }80$ | Preserves time-frequency image structure; standard for neural ASR and TTS | Correlated adjacent bins (bad for diagonal GMMs) |
| **Raw waveform** | Before step 1 | $16{,}000$ samples/s | Learns task-specific filters end to end (phase kept) | Needs large datasets and heavy compute |

:::check Why does a 2-D CNN recogniser prefer 80-bin log-mel features over 13 MFCCs?
Adjacent log-mel bins correspond to neighbouring frequency bands, so local formant peaks and edges form smooth 2-D shapes that small convolution filters can detect anywhere in time or frequency. The DCT mixes all frequencies together into global cosine coefficients, destroying that local neighbourhood structure while also discarding fine detail.
:::

## What gets asked

This summary covers six end terms and seven quizzes. Features did not appear in the end terms directly: they carry $0$ of $50$ marks in the two recent end terms (May 2025 and January 2026) and $0$ of $160$ marks in the four older end terms (2022 and 2023), plus **11 marks** across the seven quizzes. That is a small sample, so treat these weights as past observations rather than a guarantee of what appears next.

| Question pattern | Where it appeared | Marks |
|---|---|---|
| Explain all steps to compute MFCCs | May 2025 Quiz 2 | 5 |
| Window length and frequency resolution trade-off (choice + reason) | January 2026 Quiz 1 | 2 |
| Role of MFCCs in speech processing | May 2025 Quiz 1, January 2026 Quiz 1 | 1 each |
| Why STFT is required for speech | May 2025 Quiz 1, January 2026 Quiz 1 | 1 each |

The question on why the STFT is needed offered both "quasi-stationary" and "non-stationary" as choices, and both can be defended. There is no official key. The course slides use "quasi-stationary", so choose that one, and this site accepts either.

## How to write the answer

### Skeleton 1: Explain all steps in computing MFCCs (5 marks)

1. **One-line goal:** State that MFCCs convert each short speech frame into a compact vector representing the vocal-tract spectral envelope on a perceptual frequency scale.
2. **Pre-emphasis:** Write $x'[n] = x[n] - \alpha x[n-1]$ ($\alpha \approx 0.95\text{ to }0.97$) and say it boosts high frequencies lost in voiced speech so higher formants stay visible.
3. **Framing:** Slice into overlapping $20\text{ to }25\text{ ms}$ frames with a $10\text{ ms}$ hop; mention **quasi-stationarity** over short frames.
4. **Windowing:** Multiply each frame by a tapered window (for example, **Hamming**) to suppress **spectral leakage** from sharp cut edges.
5. **DFT / FFT and power spectrum:** Compute $X[k]$ via FFT, then take $P[k] = \frac{1}{N}|X[k]|^2$ (phase is discarded because it matters less for phoneme identity).
6. **Mel filterbank:** Pass $P[k]$ through $20\text{ to }40$ overlapping triangular filters evenly spaced on the mel scale $m = 2595\log_{10}(1 + f/700)$ (narrow at low frequencies, wide at high).
7. **Log compression:** Take $\log$ of each filterbank energy to match human loudness perception and turn multiplicative source-filter effects into additive ones.
8. **DCT and truncation:** Apply DCT across log-mel energies to decorrelate them and separate the smooth envelope from pitch ripples; keep the first $12\text{ to }13$ coefficients (optionally adding energy, $\Delta$, and $\Delta\Delta$ for $39$ dimensions).

### Skeleton 2: Window-length trade-off (2 marks: option + explanation)

1. **Pick the option explicitly:** Longer window gives **good** frequency resolution; shorter window gives **poor** frequency resolution.
2. **Give the scaling rule:** Write $\Delta f \propto 1 / T_w$ and $\Delta t \propto T_w$.
3. **State the trade-off pair:** Long window (narrowband) captures more wave cycles and separates close pitch harmonics, at the cost of smearing rapid events in time. Short window (wideband) pins down sudden bursts and formants in time, at the cost of blurring close frequencies together.

## Do not lose marks here

- **Wrong:** "MFCCs capture pitch directly." **Right:** Keeping the first $12\text{ to }13$ MFCCs captures the smooth vocal-tract **spectral envelope** and intentionally discards fine pitch harmonics.
- **Wrong:** "MFCCs boost high frequencies." **Right:** **Pre-emphasis** boosts high frequencies before framing; MFCCs represent the short-term power spectrum on a perceptual scale.
- **Wrong:** "Longer windows give poor frequency resolution." **Right:** Longer windows give **good** frequency resolution ($\Delta f \propto 1/T_w$) and **poor** time resolution ($\Delta t \propto T_w$).
- **Wrong:** "Stopping at log-mel energies gives MFCCs." **Right:** You must apply the **DCT** to turn log-mel energies into *cepstral* coefficients.
- **Wrong:** "Zero-padding a short frame to a larger FFT improves true frequency resolution." **Right:** Zero-padding only interpolates closer bin spacing ($f_s/N$); true resolution depends on the actual window duration $T_w$.
- **Wrong:** "Computing frame count directly in milliseconds without flooring." **Right:** Always convert to **samples** first ($N, L, H$) and take $\lfloor (N - L)/H \rfloor + 1$ so fractional frames are dropped cleanly.
- **Wrong:** "Mentioning only 'stationary' for why STFT works." **Right:** Speech is **quasi-stationary** inside a short frame ($20\text{ to }30\text{ ms}$) and **non-stationary** across a whole sentence. Never call full speech stationary.
- **Wrong:** "Forgetting why we window." **Right:** Name **spectral leakage** explicitly: sharp rectangular cuts create fake high-frequency energy, and tapering with a Hamming window suppresses it.

## Quick recap

- One global DFT over a sentence mixes all sounds together and loses timing; speech is non-stationary globally but **quasi-stationary** inside $20\text{ to }25\text{ ms}$ frames.
- **Pre-emphasis** ($x[n] - \alpha x[n-1]$, $\alpha \approx 0.95\text{ to }0.97$) lifts high frequencies before framing; **overlap** ($L - H$) keeps edge samples from disappearing after **Hamming windowing** cuts spectral leakage.
- Frame count with no padding is $\lfloor (N - L)/H \rfloor + 1$ in samples ($98$ frames for $1\text{ s}$ at $16\text{ kHz}$, $25\text{ ms}$ window, $10\text{ ms}$ hop).
- STFT runs an FFT on each windowed frame and keeps the **power spectrum** $\frac{1}{N}|X[k]|^2$, discarding phase.
- **Window trade-off:** long window = narrowband = good frequency detail ($1/T_w$), poor time detail; short window = wideband = sharp bursts and clear formant bands, poor frequency detail.
- **Mel filterbank** pools power with overlapping triangles spaced linearly in $m = 2595\log_{10}(1 + f/700)$: narrow below $1\text{ kHz}$, wide above.
- **Log** matches human loudness and turns source $\times$ filter into source $+$ filter; **DCT** decorrelates features and separates smooth envelope (low coefficients) from fast ripple (high coefficients).
- Keeping $12\text{ MFCCs} + \text{energy}$ (or $c_0\dots c_{12}$) plus $\Delta$ and $\Delta\Delta$ yields **39 features/frame** for HMM-GMM; modern neural models usually stop earlier at **40 to 80 log-mel bins**.

## Key terms

- **Stationary signal**: A signal whose frequency content and statistics do not change over time.
- **Non-stationary signal**: A signal whose frequency content keeps changing over time, such as a whole sentence of speech.
- **Quasi-stationary**: Nearly stationary inside a short window of about 20 to 30 ms, which is why frame-level Fourier analysis works for speech.
- **Pre-emphasis**: A first-order high-pass filter applied before framing to boost high frequencies that voiced speech naturally attenuates.
- **Framing**: Slicing a long waveform into short overlapping chunks of length $L$ spaced by a hop size $H$.
- **Hop size**: The number of samples (or milliseconds) the analysis window shifts forward from one frame to the next.
- **Spectral leakage**: Fake energy spread across unrelated frequencies caused by cutting a frame abruptly with sharp edges.
- **Hamming window**: A smooth bell-shaped weighting function ($0.54 - 0.46\cos(\cdot)$) that tapers frame edges down to 0.08 to reduce leakage.
- **Short-Time Fourier Transform (STFT)**: Taking a separate DFT on every overlapping windowed frame to track how frequencies change over time.
- **Power spectrum**: Squared magnitude of the DFT bins divided by $N$, measuring energy per frequency while discarding phase.
- **Spectrogram**: A time-frequency image built by stacking short-term log power spectra side by side.
- **Wideband spectrogram**: A spectrogram made with a short window (about 3 to 5 ms) that gives sharp time detail and thick formant bands.
- **Narrowband spectrogram**: A spectrogram made with a long window (about 30 to 50 ms) that separates pitch harmonics sharply while blurring sudden events in time.
- **Mel scale**: A perceptual pitch scale ($2595\log_{10}(1 + f/700)$) that stretches low frequencies and compresses high frequencies to mimic human hearing.
- **Mel filterbank**: A set of overlapping triangular filters spaced evenly on the mel scale that pools linear power-spectrum energy into perceptual bands.
- **Discrete Cosine Transform (DCT)**: A cosine transform applied across log-mel energies to decorrelate them and isolate the smooth vocal-tract envelope.
- **Cepstrum**: The transform of a log-spectrum, separating slowly varying envelope features (low quefrency) from fast pitch ripples (high quefrency).
- **MFCC**: Mel-Frequency Cepstral Coefficients, the low-index outputs of the DCT over log-mel filterbank energies.
- **Delta features**: First- and second-order time derivatives appended to static frame features to capture velocity and acceleration across neighbouring frames.
- **Log-mel filterbank**: Log energies from the mel filterbank without the DCT, used directly as input to most modern neural speech systems.

After [sound waves and sampling](learn-signal.html), you know how to turn air pressure into a list of numbers and split a wave into its frequency components. Yet a raw waveform still does not tell you why the word "see" sounds different from "saw", why a whistle differs from a hiss, or why a phone ignores details your ear barely notices. Speech is not a random wave. It is shaped by a specific instrument, the human vocal tract, and received by a specific sensor, the human ear. This page explains how a body makes speech sounds, how an ear separates their frequencies, and how long those sounds last, so every later feature and model has physical meaning.

:::pre Before you start
- Frequency, period, sine waves, and a spectrum of frequencies: [sound waves and sampling](learn-signal.html).
- Convolution as a filter acting on a signal: [sound waves and sampling](learn-signal.html).
- Logarithms, especially $\log_{10}$, and turning ratios into differences: [foundations](learn-foundations.html).
:::

## The source and the filter

**The problem.** If you say the vowel "ah" loudly, then whisper "ah", then sing "ah" on a higher note, the raw pressure waveforms look completely different. A computer comparing raw waves sample by sample cannot easily see that all three are the same vowel. You need a model that separates *what makes the sound* from *what shapes the sound*.

**The idea in plain words.** Think of a brass trumpet. Your buzzing lips create a raw, buzzy sound wave. The curled metal tube does not create new energy; it boosts some frequencies and quiets others, turning the buzz into a trumpet note. Human speech works the same way. Air from your lungs drives a **source** (usually your vibrating vocal folds, or a tight hiss in your mouth). That raw sound then travels through a **filter** (your throat, mouth, and sometimes nose), which boosts certain frequencies and dampens others before the sound leaves your lips.

**The mechanism.** Speech production has three physical parts working from the bottom up:

1. **Power supply (lungs and windpipe).** Pushing air out of the lungs creates steady air pressure below the throat.
2. **Source (larynx and vocal folds, or a tight gap in the mouth).** Inside the **larynx** (voice box) sit two flexible folds of tissue called the **vocal folds**. The narrow gap between them is the **glottis**. When the folds vibrate, they chop the airflow into rapid puffs. When they stay open and air scrapes past a narrow gap higher up in the mouth, they produce turbulent noise.
3. **Filter (vocal tract).** Everything above the glottis forms the **vocal tract**: the throat (**pharynx**), the mouth (**oral cavity**), and the **nasal cavity**. Moving your jaw, tongue, lips, and the **velum** (the soft flap at the back of the roof of your mouth) changes the size and shape of these cavities.

In the **source-filter model**, we treat the source and the filter as independent stages. If the source wave in time is $e(t)$ and the vocal tract's impulse response (from [sound waves and sampling](learn-signal.html)) is $h(t)$, the speech wave $s(t)$ leaving your lips is their convolution:

$$s(t) = e(t) * h(t)$$

Here $*$ means convolution, not ordinary multiplication. Moving into the frequency domain turns convolution into plain multiplication at every frequency $f$:

$$|S(f)| = |E(f)| \cdot |H(f)|$$

Here $|E(f)|$ is the magnitude (strength, ignoring phase) of the source at frequency $f$, $|H(f)|$ is the filter gain (how much the vocal tract boosts or weakens frequency $f$), and $|S(f)|$ is the magnitude of the finished speech wave at frequency $f$. That single multiplication is why changing your pitch and changing your vowel can be treated almost separately.

**A worked example.** Suppose a voiced source produces energy only at multiples of $125\text{ Hz}$ (harmonics $k = 1, 2, \dots, 8$). As a rough model of real glottal pulses, let the source strength fall off with harmonic number as $|E(k)| = 1/k$. Suppose the vocal tract filter has a peak near $500\text{ Hz}$, giving the gains $|H(k)|$ shown below. Multiply column by column to get the output spectrum $|S(k)|$:

| Harmonic $k$ | Frequency (Hz) | Source $\vert E(k)\vert = 1/k$ | Filter gain $\vert H(k)\vert$ | Output $\vert S(k)\vert = \vert E(k)\vert\cdot\vert H(k)\vert$ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 125 | $1.000$ | $0.20$ | $0.200$ |
| 2 | 250 | $0.500$ | $0.35$ | $0.175$ |
| 3 | 375 | $1/3 \approx 0.333$ | $0.80$ | $0.267$ |
| 4 | 500 | $0.250$ | $0.90$ | $0.225$ |
| 5 | 625 | $0.200$ | $0.60$ | $0.120$ |
| 6 | 750 | $1/6 \approx 0.167$ | $0.25$ | $0.042$ |
| 7 | 875 | $1/7 \approx 0.143$ | $0.15$ | $0.021$ |
| 8 | 1000 | $1/8 = 0.125$ | $0.10$ | $0.013$ |

Look closely at rows 3 and 4. The filter peaks at $500\text{ Hz}$ ($0.90$), yet the strongest output bar lands slightly lower, at $375\text{ Hz}$ ($0.267$ vs $0.225$). Because the source loses strength as frequency rises, multiplying source and filter pulls the observed peak slightly toward the stronger lower harmonic. Even so, the broad hump around $375\text{ to }500\text{ Hz}$ comes directly from the vocal tract shape, while the $125\text{ Hz}$ spacing comes directly from the source.

:::check In the source-filter model, what happens if you take the logarithm of the spectrum magnitude $|S(f)| = |E(f)| \cdot |H(f)|$?
Taking $\log$ turns multiplication into addition: $\log|S(f)| = \log|E(f)| + \log|H(f)|$. Later feature extractors such as MFCCs rely on this exact trick so they can separate the slowly varying filter hump from the fast harmonic spikes.
:::

## Voiced and unvoiced sounds

**The problem.** Not every sound in speech has a musical pitch. Say "zzz" while gently touching the front of your throat, then switch to "sss" without moving your tongue. Your fingers feel a steady buzz on "zzz" and nothing on "sss". A recogniser needs a clear way to describe that difference.

**The idea in plain words.** Human speech uses two main kinds of source. A **voiced** sound is driven by the vocal folds opening and closing in a regular beat, like a buzzing reed. An **unvoiced** sound leaves the vocal folds open and silent, relying instead on chaotic airflow (a hiss or a brief pop), like wind through a cracked window.

**The mechanism.** During a voiced sound, each open-and-close cycle of the vocal folds releases one puff of air. Because these puffs repeat at regular intervals, the resulting waveform repeats its shape over time: it is **periodic** (more precisely, **quasi-periodic**, because real pitch and loudness drift slightly from cycle to cycle).

The time between two consecutive glottal puffs is the **pitch period** $T_0$. Its reciprocal is the **fundamental frequency** $F_0$:

$$F_0 = \frac{1}{T_0}$$

Here $T_0$ is measured in seconds and $F_0$ is measured in hertz (cycles per second). Typical adult speech has $F_0$ around $80\text{ to }160\text{ Hz}$ for lower voices and $160\text{ to }300\text{ Hz}$ for higher voices.

Because a glottal pulse is a sharp puff rather than a pure sine wave, its frequency spectrum contains energy at $F_0$ and at every integer multiple of $F_0$. These multiples are called **harmonics**:

$$f_k = k \cdot F_0, \qquad k = 1, 2, 3, \dots$$

During an unvoiced sound, the vocal folds do not vibrate. Air pushes steadily through a tight gap or releases abruptly behind a blockage, creating random fluctuations with no repeating cycle. The waveform is **aperiodic**, and its spectrum is smeared across a wide range of frequencies with no harmonic comb.

<figure><svg viewBox="0 0 700 310" role="img" aria-label="Source-filter model comparing a voiced vowel and an unvoiced fricative in frequency">
<defs>
<marker id="speech-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M0,1 L9,5 L0,9 z" fill="#9691a5"/>
</marker>
</defs>
<text x="14" y="24" fill="#c4b2ff" font-family="inherit" font-size="16" font-weight="600">Voiced vowel (e.g. /a/)</text>
<rect x="14" y="34" width="190" height="100" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="109" y="55" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Glottal pulses (source)</text>
<line x1="28" y1="108" x2="190" y2="108" stroke="#9691a5" stroke-width="1"/>
<line x1="40" y1="108" x2="40" y2="66" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="60" y1="108" x2="60" y2="75" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="80" y1="108" x2="80" y2="82" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="100" y1="108" x2="100" y2="88" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="120" y1="108" x2="120" y2="93" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="140" y1="108" x2="140" y2="97" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="160" y1="108" x2="160" y2="100" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="180" y1="108" x2="180" y2="102" stroke="#c4b2ff" stroke-width="2.5"/>
<text x="109" y="126" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">harmonics at k·F0</text>
<text x="228" y="90" fill="#eeedf3" font-family="inherit" font-size="22" text-anchor="middle">×</text>
<rect x="252" y="34" width="190" height="100" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="347" y="55" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Vocal tract (filter)</text>
<line x1="266" y1="108" x2="428" y2="108" stroke="#9691a5" stroke-width="1"/>
<path d="M266,102 C280,100 288,65 300,65 C312,65 318,96 334,96 C348,96 356,74 368,74 C380,74 388,99 402,99 C410,99 415,84 422,84 C425,84 427,96 428,100" fill="none" stroke="#7fd6e0" stroke-width="2.5"/>
<text x="300" y="126" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">F1</text>
<text x="368" y="126" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">F2</text>
<text x="418" y="126" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">F3</text>
<line x1="448" y1="84" x2="486" y2="84" stroke="#9691a5" stroke-width="2" marker-end="url(#speech-arr)"/>
<rect x="496" y="34" width="190" height="100" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.5"/>
<text x="591" y="55" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Speech spectrum</text>
<line x1="510" y1="108" x2="672" y2="108" stroke="#9691a5" stroke-width="1"/>
<path d="M510,102 C524,100 532,65 544,65 C556,65 562,96 578,96 C592,96 600,74 612,74 C624,74 632,99 646,99 C654,99 659,84 666,84 C669,84 671,96 672,100" fill="none" stroke="#7fd6e0" stroke-width="1.5" stroke-dasharray="4,3"/>
<line x1="522" y1="108" x2="522" y2="96" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="542" y1="108" x2="542" y2="66" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="562" y1="108" x2="562" y2="92" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="582" y1="108" x2="582" y2="97" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="602" y1="108" x2="602" y2="83" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="622" y1="108" x2="622" y2="88" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="642" y1="108" x2="642" y2="102" stroke="#c4b2ff" stroke-width="2.5"/>
<line x1="662" y1="108" x2="662" y2="95" stroke="#c4b2ff" stroke-width="2.5"/>
<text x="591" y="126" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">shaped harmonics</text>
<line x1="14" y1="154" x2="686" y2="154" stroke="#4b475c" stroke-width="1" stroke-dasharray="4,4"/>
<text x="14" y="182" fill="#7fd6e0" font-family="inherit" font-size="16" font-weight="600">Unvoiced fricative (e.g. /s/)</text>
<rect x="14" y="192" width="190" height="100" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="109" y="213" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Turbulent noise (source)</text>
<line x1="28" y1="266" x2="190" y2="266" stroke="#9691a5" stroke-width="1"/>
<path d="M32,244 L38,254 L44,238 L50,256 L56,241 L62,252 L68,236 L74,255 L80,240 L86,257 L92,242 L98,253 L104,237 L110,256 L116,244 L122,258 L128,239 L134,254 L140,241 L146,257 L152,238 L158,255 L164,242 L170,253 L176,240 L182,256 L188,245" fill="none" stroke="#c4b2ff" stroke-width="2"/>
<text x="109" y="284" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">broad flat energy</text>
<text x="228" y="248" fill="#eeedf3" font-family="inherit" font-size="22" text-anchor="middle">×</text>
<rect x="252" y="192" width="190" height="100" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="347" y="213" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Front gap (filter)</text>
<line x1="266" y1="266" x2="428" y2="266" stroke="#9691a5" stroke-width="1"/>
<path d="M266,262 C310,261 340,258 364,240 C382,225 398,222 412,226 C420,229 425,238 428,244" fill="none" stroke="#7fd6e0" stroke-width="2.5"/>
<text x="347" y="284" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">boosts high frequencies</text>
<line x1="448" y1="242" x2="486" y2="242" stroke="#9691a5" stroke-width="2" marker-end="url(#speech-arr)"/>
<rect x="496" y="192" width="190" height="100" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5"/>
<text x="591" y="213" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Speech spectrum</text>
<line x1="510" y1="266" x2="672" y2="266" stroke="#9691a5" stroke-width="1"/>
<path d="M512,262 L520,260 L528,263 L536,259 L544,261 L552,258 L560,261 L568,255 L576,258 L584,250 L592,254 L600,240 L608,246 L616,229 L624,240 L632,224 L640,237 L648,226 L656,241 L664,234 L670,246" fill="none" stroke="#7fd6e0" stroke-width="2"/>
<text x="591" y="284" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">high-frequency hiss</text>
</svg><figcaption>Source-filter model in frequency. For a voiced vowel, vocal-fold pulses form evenly spaced harmonic bars multiplied by the vocal tract's formant humps. For an unvoiced fricative, flat turbulent noise passes through a tight constriction that boosts high frequencies.</figcaption></figure>

Some consonants mix both sources at once. In `/z/` (as in *zoo*) and `/v/` (as in *van*), your vocal folds buzz *while* air scrapes through a tight front gap. Speech also pairs voiced and unvoiced consonants that share the exact same mouth shape:

| Unvoiced (no buzz) | Voiced (buzz) | Example pair |
| :--- | :--- | :--- |
| `/p/` | `/b/` | *pat* / *bat* |
| `/t/` | `/d/` | *tie* / *die* |
| `/k/` | `/g/` | *coat* / *goat* |
| `/f/` | `/v/` | *fan* / *van* |
| `/s/` | `/z/` | *sip* / *zip* |

**A worked example.** Suppose two speakers both say "ah". Speaker A's glottal pulses arrive every $T_0 = 8\text{ ms} = 0.008\text{ s}$. Speaker B's arrive every $T_0 = 4\text{ ms} = 0.004\text{ s}$.

- Speaker A: $F_0 = 1 / 0.008 = 125\text{ Hz}$. The first five harmonics sit at $125, 250, 375, 500, 625\text{ Hz}$.
- Speaker B: $F_0 = 1 / 0.004 = 250\text{ Hz}$. The first five harmonics sit at $250, 500, 750, 1000, 1250\text{ Hz}$.

Both speakers produce periodic waveforms, because the pulses repeat regularly. Speaker B's harmonics sit twice as far apart, which makes the voice sound one octave higher, even if both shape their mouths the same way.

:::check A voiced vowel has a pitch period of $T_0 = 6.67\text{ ms}$. What is $F_0$, and where does the 4th harmonic sit?
Convert milliseconds to seconds: $T_0 = 0.00667\text{ s}$. Then $F_0 = 1 / 0.00667 \approx 150\text{ Hz}$. The 4th harmonic sits at $4 \times 150 = 600\text{ Hz}$.
:::

{{pyq:M25Q1_2}}

## Pitch, formants, and how vowels differ

**The problem.** When a bass singer and a soprano sing the vowel "ee", their fundamental frequencies differ by more than a factor of two, yet you instantly hear the same vowel from both. Conversely, if one speaker says "ee", "ah", and "oo" on the exact same pitch note, you hear three totally different vowels. That means pitch is not what separates vowels.

**The idea in plain words.** Blow across the top of a half-full bottle, then pour out some water and blow again. Your breath has not changed, yet the resonant hum drops to a lower note because the air column inside got longer. Your vocal tract acts like a flexible air-filled tube. The peaks where that tube naturally resonates are called **formants**, and they are numbered from lowest frequency upward: $F_1, F_2, F_3$.

- **Pitch** ($F_0$) comes from the **source** (how fast the vocal folds vibrate). It controls melody, tone, and whether a voice sounds high or low.
- **Formants** ($F_1, F_2, F_3$) come from the **filter** (the shape of the vocal tract). They control which vowel you hear.

**The mechanism.** You can approximate a neutral vocal tract (the relaxed "uh" vowel) as a uniform tube closed at the vocal folds and open at the lips. A tube that is closed at one end and open at the other supports standing waves whose wavelengths are odd fractions of four times the tube length $L$. So its natural resonant frequencies are:

$$f_n = \frac{(2n - 1)\,c}{4L}, \qquad n = 1, 2, 3, \dots$$

Here $c$ is the speed of sound in air (about $340\text{ m/s}$), $L$ is the vocal tract length in metres, and $n$ indexes the formant ($n=1$ gives $F_1$, $n=2$ gives $F_2$, $n=3$ gives $F_3$).

**A worked example.** Take an adult vocal tract of length $L = 0.17\text{ m}$ ($17\text{ cm}$) and $c = 340\text{ m/s}$:

- $F_1 = \dfrac{1 \times 340}{4 \times 0.17} = \dfrac{340}{0.68} = 500\text{ Hz}$
- $F_2 = \dfrac{3 \times 340}{4 \times 0.17} = 3 \times 500 = 1500\text{ Hz}$
- $F_3 = \dfrac{5 \times 340}{4 \times 0.17} = 5 \times 500 = 2500\text{ Hz}$

A shorter vocal tract (smaller $L$, such as a child's) divides by a smaller number, so all formants shift higher. When you move your tongue, jaw, and lips away from that neutral tube shape, the resonances shift independently. Two rules capture most English vowels:

1. $F_1$ **tracks tongue height (mouth openness) in reverse.** A **high** tongue and nearly closed mouth (as in "see" or "too") gives a **low** $F_1$ (around $270\text{ to }300\text{ Hz}$). Dropping your jaw to a **low**, open mouth (as in "ah" or "cat") raises $F_1$ (around $660\text{ to }730\text{ Hz}$).
2. $F_2$ **tracks tongue frontness (and lip rounding).** Pushing your tongue **forward** (as in "see") shortens the front mouth cavity and gives a **high** $F_2$ (around $2290\text{ Hz}$). Pulling your tongue **back** and rounding your lips (as in "too") lowers $F_2$ sharply (around $870\text{ Hz}$).

$F_3$ and higher formants carry finer vowel colour (such as the American "r" sound, which drops $F_3$ sharply) and speaker individuality.

Compare typical formant values for four vowels:

| Vowel | Sound | $F_1$ (Hz) | $F_2$ (Hz) | $F_3$ (Hz) | Tongue shape |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `/i/` | "ee" in *see* | 270 | 2290 | 3010 | High, front, unrounded |
| `/æ/` | "a" in *cat* | 660 | 1720 | 2410 | Low, front, unrounded |
| `/a/` | "ah" in *father* | 730 | 1090 | 2440 | Low, back, unrounded |
| `/u/` | "oo" in *too* | 300 | 870 | 2240 | High, back, rounded |

To see how widely separated vowels sit in the $(F_1, F_2)$ plane, compute straight-line distance in hertz:

- Between `/i/` and `/a/`: $\sqrt{(270 - 730)^2 + (2290 - 1090)^2} = \sqrt{460^2 + 1200^2} = \sqrt{1{,}651{,}600} \approx 1285.1\text{ Hz}$.
- Between `/i/` and `/u/`: $\sqrt{(270 - 300)^2 + (2290 - 870)^2} = \sqrt{30^2 + 1420^2} = \sqrt{2{,}017{,}300} \approx 1420.3\text{ Hz}$.
- Between `/a/` and `/æ/`: $\sqrt{(730 - 660)^2 + (1090 - 1720)^2} = \sqrt{70^2 + 630^2} = \sqrt{401{,}800} \approx 633.9\text{ Hz}$.

When linguists plot vowels, they flip both axes so the chart matches a side view of the mouth: low $F_1$ (high tongue) sits at the top, and high $F_2$ (front tongue) sits on the left.

<figure><svg viewBox="0 0 700 320" role="img" aria-label="F1 and F2 vowel space chart showing four vowels positioned by tongue height and backness">
<rect x="120" y="58" width="510" height="210" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<line x1="148" y1="58" x2="148" y2="268" stroke="#4b475c" stroke-width="1" stroke-dasharray="3,4"/>
<line x1="262" y1="58" x2="262" y2="268" stroke="#4b475c" stroke-width="1" stroke-dasharray="3,4"/>
<line x1="375" y1="58" x2="375" y2="268" stroke="#4b475c" stroke-width="1" stroke-dasharray="3,4"/>
<line x1="488" y1="58" x2="488" y2="268" stroke="#4b475c" stroke-width="1" stroke-dasharray="3,4"/>
<line x1="602" y1="58" x2="602" y2="268" stroke="#4b475c" stroke-width="1" stroke-dasharray="3,4"/>
<line x1="120" y1="74" x2="630" y2="74" stroke="#4b475c" stroke-width="1" stroke-dasharray="3,4"/>
<line x1="120" y1="123" x2="630" y2="123" stroke="#4b475c" stroke-width="1" stroke-dasharray="3,4"/>
<line x1="120" y1="171" x2="630" y2="171" stroke="#4b475c" stroke-width="1" stroke-dasharray="3,4"/>
<line x1="120" y1="220" x2="630" y2="220" stroke="#4b475c" stroke-width="1" stroke-dasharray="3,4"/>
<polygon points="180,81 582,90 520,229 341,207" fill="#c4b2ff" fill-opacity="0.09" stroke="#7fd6e0" stroke-width="1.5" stroke-dasharray="6,4"/>
<text x="375" y="24" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600" text-anchor="middle">F2 (Hz): tongue frontness</text>
<text x="148" y="48" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">2400</text>
<text x="262" y="48" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">2000</text>
<text x="375" y="48" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">1600</text>
<text x="488" y="48" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">1200</text>
<text x="602" y="48" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">800</text>
<text x="120" y="294" fill="#7fd6e0" font-family="inherit" font-size="15">Front tongue (high F2)</text>
<text x="630" y="294" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="end">Back tongue (low F2)</text>
<text x="26" y="163" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600" text-anchor="middle" transform="rotate(-90 26 163)">F1 (Hz): mouth openness</text>
<text x="108" y="79" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">250</text>
<text x="108" y="128" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">400</text>
<text x="108" y="176" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">550</text>
<text x="108" y="225" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">700</text>
<text x="108" y="270" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">850</text>
<text x="642" y="84" fill="#7fd6e0" font-family="inherit" font-size="15">High</text>
<text x="642" y="102" fill="#bebaca" font-family="inherit" font-size="15">tongue</text>
<text x="642" y="242" fill="#7fd6e0" font-family="inherit" font-size="15">Low</text>
<text x="642" y="260" fill="#bebaca" font-family="inherit" font-size="15">tongue</text>
<circle cx="180" cy="81" r="8" fill="#c4b2ff" stroke="#14131a" stroke-width="2"/>
<text x="260" y="114" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">/i/ "see"</text>
<text x="260" y="133" fill="#bebaca" font-family="inherit" font-size="15">(270, 2290)</text>
<circle cx="582" cy="90" r="8" fill="#c4b2ff" stroke="#14131a" stroke-width="2"/>
<text x="550" y="114" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600" text-anchor="end">/u/ "too"</text>
<text x="550" y="133" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">(300, 870)</text>
<circle cx="341" cy="207" r="8" fill="#c4b2ff" stroke="#14131a" stroke-width="2"/>
<text x="326" y="228" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600" text-anchor="end">/ae/ "cat"</text>
<text x="326" y="247" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">(660, 1720)</text>
<circle cx="520" cy="229" r="8" fill="#c4b2ff" stroke="#14131a" stroke-width="2"/>
<text x="534" y="226" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">/a/ "ah"</text>
<text x="534" y="245" fill="#bebaca" font-family="inherit" font-size="15">(730, 1090)</text>
</svg><figcaption>Vowel space plotted with flipped axes so the corner positions match a side view of the tongue inside the mouth. Notice /i/ and /u/ share low $F_1$ (closed mouth) but sit far apart in $F_2$.</figcaption></figure>

Pick a vowel below, drag the Pitch slider from 80 to 300 Hz, and watch the purple harmonic bars move while the dashed blue formant humps stay fixed; then switch to `"s" as in see (no voice)` and confirm that the Pitch slider does nothing.

{{widget:vowel}}

:::check A child has a shorter vocal tract of length $L = 0.14\text{ m}$ ($14\text{ cm}$). Using $c = 340\text{ m/s}$, estimate the neutral $F_1$ and $F_2$ and compare them with the adult ($500\text{ Hz}$ and $1500\text{ Hz}$).
$F_1 = 340 / (4 \times 0.14) = 340 / 0.56 \approx 607.1\text{ Hz}$. $F_2 = 3 \times F_1 \approx 1821.4\text{ Hz}$. Both formants sit higher than the adult's because a shorter tube resonates at higher frequencies.
:::

## Consonants: manner, place, and voicing

**The problem.** Vowels are loud, open, and musical, but they carry less information than consonants in English. Try reading `th_ c_t s_t _n th_ m_t`: you can almost guess *the cat sat on the mat* from the consonants alone. Unlike vowels, consonants interrupt or narrow the airflow, so you cannot label them with just $F_1$ and $F_2$.

**The idea in plain words.** Every consonant is described by answering three questions about what your mouth is doing:

1. **Voicing:** Are your vocal folds vibrating (voiced) or open and quiet (unvoiced)?
2. **Place of articulation:** *Where* inside the vocal tract do two parts meet or come close?
3. **Manner of articulation:** *How* is the airflow blocked or shaped there?

**The mechanism.** Start with **manner**, because exams test it directly and each manner leaves a distinctive pattern in the sound wave:

| Manner | What the airflow does | Try holding it? | Examples |
| :--- | :--- | :--- | :--- |
| **Stop** (plosive) | Full closure traps air, then bursts open with a brief puff | No (it pops and ends) | `/p/`, `/b/`, `/t/`, `/d/`, `/k/`, `/g/` |
| **Fricative** | Air squeezes through a narrow gap, turning turbulent into steady hiss | Yes (smooth hiss) | `/f/`, `/v/`, `/θ/` (*thin*), `/ð/` (*this*), `/s/`, `/z/`, `/ʃ/` (*she*), `/ʒ/` (*measure*), `/h/` |
| **Affricate** | Starts like a stop (full closure) and releases straight into a fricative hiss | No (closure then hiss) | `/tʃ/` (*church*), `/dʒ/` (*judge*) |
| **Nasal** | Mouth is sealed shut; the velum drops so air hums out through the nose | Yes (steady hum) | `/m/`, `/n/`, `/ŋ/` (*sing*) |
| **Glide** (semivowel) | Smooth, open movement into or out of a vowel shape, no turbulence | Briefly (vowel-like) | `/w/` (*wet*), `/j/` (*yes*) |
| **Liquid** | Open flow with slight shaping by the tongue tip (around sides or curled) | Yes (vowel-like) | `/l/` (*let*), `/r/` (*red*) |

Glides and liquids are often grouped together as **approximants**, because the vocal tract narrows slightly without blocking airflow or creating hiss. Nasals, glides, and liquids are almost always voiced in English.

Now look at **place**, moving from the front of the mouth back to the throat:

| Place | Which parts meet or narrow | Examples |
| :--- | :--- | :--- |
| **Bilabial** | Upper lip and lower lip | `/p/`, `/b/`, `/m/`, `/w/` |
| **Labiodental** | Lower lip and upper front teeth | `/f/`, `/v/` |
| **Dental** | Tongue tip and upper front teeth | `/θ/` (*thin*), `/ð/` (*this*) |
| **Alveolar** | Tongue tip and bumpy ridge behind upper teeth | `/t/`, `/d/`, `/s/`, `/z/`, `/n/`, `/l/` |
| **Postalveolar** | Tongue blade just behind the alveolar ridge | `/ʃ/` (*she*), `/ʒ/` (*measure*), `/tʃ/` (*chin*), `/dʒ/` (*gin*) |
| **Palatal** | Middle of tongue and hard roof of mouth | `/j/` (*yes*) |
| **Velar** | Back of tongue and soft back palate (velum) | `/k/`, `/g/`, `/ŋ/` (*sing*) |
| **Glottal** | Vocal folds themselves | `/h/` (*hat*) |

<figure><svg viewBox="0 0 700 326" role="img" aria-label="Side-view schematic of the human vocal tract showing nasal cavity, oral cavity, velum, tongue, teeth, lips, vocal folds, and consonant places">
<defs>
<marker id="speech-vt-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M0,1 L9,5 L0,9 z" fill="#7fd6e0"/>
</marker>
</defs>
<text x="16" y="24" fill="#bebaca" font-family="inherit" font-size="15">Side view (facing left)</text>
<path d="M120,110 C120,62 175,50 250,56 C315,62 355,84 355,114 L290,118 L150,118 Z" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="256" y="84" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">Nasal cavity</text>
<line x1="292" y1="118" x2="348" y2="114" stroke="#7fd6e0" stroke-width="3"/>
<line x1="292" y1="118" x2="338" y2="150" stroke="#7fd6e0" stroke-width="2" stroke-dasharray="5,4"/>
<path d="M292,118 C230,118 180,124 158,138 L144,154 L142,168 L124,164 L112,172" fill="none" stroke="#eeedf3" stroke-width="2.5" stroke-linejoin="round"/>
<path d="M112,194 L128,200 L144,194 L152,208 C180,220 240,224 295,218" fill="none" stroke="#eeedf3" stroke-width="2.5" stroke-linejoin="round"/>
<path d="M168,204 C178,168 218,154 268,156 C306,158 332,180 334,224 L295,224 C295,218 210,220 168,204 Z" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
<text x="252" y="194" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600" text-anchor="middle">Tongue</text>
<path d="M355,114 L368,156 L368,261" fill="none" stroke="#eeedf3" stroke-width="2.5"/>
<path d="M334,224 L334,261" fill="none" stroke="#eeedf3" stroke-width="2.5"/>
<line x1="334" y1="248" x2="348" y2="248" stroke="#c4b2ff" stroke-width="4"/>
<line x1="354" y1="248" x2="368" y2="248" stroke="#c4b2ff" stroke-width="4"/>
<line x1="351" y1="304" x2="351" y2="261" stroke="#7fd6e0" stroke-width="2.5" marker-end="url(#speech-vt-arr)"/>
<text x="351" y="320" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">Air from lungs</text>
<circle cx="118" cy="182" r="5" fill="#c4b2ff"/>
<circle cx="136" cy="178" r="5" fill="#c4b2ff"/>
<circle cx="144" cy="162" r="5" fill="#c4b2ff"/>
<circle cx="164" cy="136" r="5" fill="#c4b2ff"/>
<circle cx="204" cy="124" r="5" fill="#c4b2ff"/>
<circle cx="288" cy="122" r="5" fill="#c4b2ff"/>
<circle cx="351" cy="242" r="5" fill="#c4b2ff"/>
<line x1="112" y1="182" x2="88" y2="182" stroke="#9691a5" stroke-width="1"/>
<text x="82" y="178" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="end">Lips</text>
<text x="82" y="196" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">p, b, m</text>
<line x1="136" y1="183" x2="108" y2="236" stroke="#9691a5" stroke-width="1"/>
<text x="102" y="238" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="end">Teeth + lip</text>
<text x="102" y="256" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">f, v</text>
<line x1="142" y1="158" x2="100" y2="118" stroke="#9691a5" stroke-width="1"/>
<text x="94" y="114" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="end">Teeth</text>
<text x="94" y="132" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">th (thin)</text>
<polyline points="164,130 164,42 404,42" fill="none" stroke="#9691a5" stroke-width="1" stroke-dasharray="2,3"/>
<text x="412" y="47" fill="#eeedf3" font-family="inherit" font-size="15">Alveolar ridge: <tspan fill="#bebaca">t, d, s, z, n, l</tspan></text>
<polyline points="204,118 204,104 374,104 374,88 404,88" fill="none" stroke="#9691a5" stroke-width="1" stroke-dasharray="2,3"/>
<text x="412" y="93" fill="#eeedf3" font-family="inherit" font-size="15">Palate region: <tspan fill="#bebaca">sh, ch, y (yes)</tspan></text>
<line x1="294" y1="124" x2="404" y2="138" stroke="#9691a5" stroke-width="1" stroke-dasharray="2,3"/>
<text x="412" y="143" fill="#eeedf3" font-family="inherit" font-size="15">Velum (soft palate): <tspan fill="#bebaca">k, g, ng</tspan></text>
<text x="412" y="163" fill="#7fd6e0" font-family="inherit" font-size="15">dashed = open for nasals</text>
<line x1="368" y1="194" x2="404" y2="198" stroke="#9691a5" stroke-width="1" stroke-dasharray="2,3"/>
<text x="412" y="203" fill="#eeedf3" font-family="inherit" font-size="15">Pharynx (throat wall)</text>
<line x1="370" y1="248" x2="404" y2="248" stroke="#9691a5" stroke-width="1" stroke-dasharray="2,3"/>
<text x="412" y="253" fill="#eeedf3" font-family="inherit" font-size="15">Vocal folds / glottis: <tspan fill="#bebaca">h, pitch F0</tspan></text>
</svg><figcaption>Side view of the vocal tract showing consonant places from the lips back to the glottis. The velum stays raised for oral sounds and lowers (dashed) so air can escape through the nose for nasals.</figcaption></figure>

**A worked example.** Label four consonants with all three features by feeling them in your own mouth:

- `/b/` as in *bat*: vocal folds vibrate (**voiced**), both lips seal completely (**bilabial**), airflow stops then pops open (**stop**).
- `/n/` as in *no*: vocal folds vibrate (**voiced**), tongue tip seals against the ridge behind your upper teeth (**alveolar**), velum drops so air exits through the nose (**nasal**). Pinch your nose while holding `/n/` and the sound dies.
- `/ʃ/` as in *she*: no throat buzz (**unvoiced**), tongue blade hovers close behind the alveolar ridge (**postalveolar**), air hisses steadily through the gap (**fricative**).
- `/tʃ/` as in *chin*: no throat buzz (**unvoiced**), same tongue zone (**postalveolar**), starts with a full stop seal and releases into a hiss (**affricate**).

:::check Describe `/v/` (as in *van*) using all three labels: voicing, place, and manner. Then explain how `/m/` differs from `/b/`.
`/v/` is a voiced labiodental fricative (throat buzzes, lower lip lightly touches upper teeth, steady turbulent hiss). Both `/m/` and `/b/` are voiced bilabials, but `/m/` lowers the velum so air flows continuously through the nose (nasal), whereas `/b/` closes the velum and releases a sudden puff through the lips (stop).
:::

{{pyq:J26Q1_2}}

## Letters, phonemes, phones, and coarticulation

**The problem.** English spelling is a terrible guide to pronunciation. Compare *cough*, *though*, and *through*: the same four letters `ough` produce completely different sounds in each word. Worse, even a single sound unit changes physically depending on its neighbours in a word. A recogniser needs sharp vocabulary to keep spelling, abstract sound units, and actual physical sounds apart.

**The idea in plain words.** Imagine a music score and a live violinist. A note written on the page is an abstract idea (say, "play a C"). Two performances of that note sound slightly different depending on how the player bows and which note came before it. Speech separates the spelling on the page (**letter** or **grapheme**), the abstract sound unit that changes word meaning (**phoneme**), and the actual sound wave that comes out of a mouth (**phone**).

**The mechanism.**

- **Grapheme (letter):** a written symbol such as `c`, `p`, or `h`. Written English has 26 letters, far fewer than its roughly 40 to 44 distinct sounds.
- **Phoneme:** the smallest sound unit that can change the meaning of a word in a language. Swapping `/p/` for `/b/` turns *pat* into *bat*, so `/p/` and `/b/` are separate phonemes. Convention writes phonemes between **slashes**, like `/f/` or `/k/`.
- **Phone:** a concrete, physical speech sound as actually spoken and recorded. Convention writes phones between **square brackets**, like `[pʰ]` or `[k]`.
- **Allophone:** two different physical phones that belong to the same phoneme in a language. Hold a strip of paper in front of your mouth and say *pin*, then *spin*. In *pin*, a noticeable puff of air follows the release (`[pʰ]`, aspirated). In *spin*, there is no puff (`[p]`, unaspirated). Swapping them in English sounds slightly odd, never like a different word, so `[pʰ]` and `[p]` are allophones of `/p/`.

Because your tongue, lips, and jaw are heavy physical objects, they cannot teleport instantaneously from one target shape to the next. Instead, they start moving toward the upcoming sound *before* the current sound finishes, and carry leftovers from the previous sound *into* the next one. This overlapping articulation is called **coarticulation**.

- **Anticipatory (backward) coarticulation:** an upcoming sound changes the current one. Say *key* and *cool* slowly and freeze right before the vowel. For *key* (front vowel `/i/`), your tongue touches further forward on the roof of your mouth; for *cool* (back rounded vowel `/u/`), your lips are already rounding during the `/k/`.
- **Perseveratory (forward) coarticulation:** a previous sound lingers into the next one. In *mat*, the lowered velum used for `/m/` often stays slightly open at the start of `/æ/`, giving the vowel a faint nasal colour.

**A worked example.** Count graphemes versus phonemes in three short words:

| Word | Letters (graphemes) | Letter count | Phonemes | Phoneme count |
| :--- | :--- | ---: | :--- | ---: |
| *cat* | `c`, `a`, `t` | 3 | `/k/`, `/æ/`, `/t/` | 3 |
| *ship* | `s`, `h`, `i`, `p` | 4 | `/ʃ/`, `/ɪ/`, `/p/` | 3 |
| *speech* | `s`, `p`, `e`, `e`, `c`, `h` | 6 | `/s/`, `/p/`, `/iː/`, `/tʃ/` | 4 |

Look at *speech*: six letters map to only four phonemes (`ee` is one vowel sound, `ch` is one affricate). And notice why coarticulation matters later in this course: classic recognisers in [putting the recogniser together](learn-asr.html) stop modelling isolated phonemes (monophones) and move to **triphones**, modelling a phoneme together with its left and right neighbours so coarticulation is built right into the acoustic model.

:::check Give one example from everyday English where two words have a different number of letters than phonemes, and explain why the `/n/` in *ten* sounds slightly different from the `/n/` in *ten pins*.
*Phone* has 5 letters (`p-h-o-n-e`) but only 3 phonemes (`/f/`, `/oʊ/`, `/n/`): `ph` makes one sound and `e` is silent. In *ten pins*, anticipatory coarticulation makes your lips close early for `/p/`, so `/n/` often shifts toward bilabial `/m/` (sounding closer to "tem pins").
:::

## How the ear takes sound apart

**The problem.** A single pressure wave hits your head at once, combining pitch, vowels, consonants, and background noise into one curve over time. Yet your brain effortlessly hears a voice *and* music *and* a door click at the same moment. The ear must perform a physical frequency analysis before any nerve signal reaches the brain.

**The idea in plain words.** Imagine a grand piano with its lid open, and someone sings a note into it. Only the strings tuned close to that note start vibrating; the rest stay quiet. Inside your inner ear sits a tapered ribbon of tissue whose mechanical stiffness varies from end to end, so each spot vibrates most strongly for its own frequency band. It acts like a biological bank of bandpass filters, or a living Fourier analyser.

**The mechanism.** Sound travels through three stages on its way to the brain:

1. **Outer ear.** The visible flap (**pinna**) gathers sound waves and funnels them down the **ear canal**. The shape of the pinna slightly alters high frequencies depending on angle, helping you locate whether a sound comes from above, behind, or beside you.
2. **Middle ear.** At the end of the canal sits the **eardrum** (**tympanic membrane**), which vibrates back and forth with the entire pressure wave at once. Three tiny bones (**ossicles**: hammer, anvil, and stirrup, or malleus, incus, and stapes) act as a mechanical lever. Their job is **impedance matching**: air outside is light and compressible, whereas fluid inside the inner ear is dense and hard to push. Without the ossicles concentrating force from the wide eardrum onto the tiny **oval window**, most sound energy would bounce right back off the fluid.
3. **Inner ear (cochlea).** Beyond the oval window lies the **cochlea**, a snail-shaped, fluid-filled spiral. Running down its length is the **basilar membrane**. Imagine unrolling that spiral into a straight tube:
   - Near the **base** (closest to the oval window), the basilar membrane is **narrow and stiff**, so it vibrates most strongly for **high frequencies** (roughly up to $20{,}000\text{ Hz}$ in young ears).
   - Near the **apex** (the far end), the membrane is **wide and flexible**, so it vibrates most strongly for **low frequencies** (down to about $20\text{ Hz}$).

Because each frequency peaks at a specific place along the membrane, this layout is called **tonotopic mapping** (place coding). Microscopic **hair cells** riding along the membrane bend where the wave peaks and fire electrical spikes down the **auditory nerve** to the brain.

<figure><svg viewBox="0 0 700 262" role="img" aria-label="Unrolled cochlea showing the basilar membrane narrow and stiff at the base for high frequencies and wide and flexible at the apex for low frequencies">
<defs>
<marker id="speech-ear-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M0,1 L9,5 L0,9 z" fill="#c4b2ff"/>
</marker>
</defs>
<text x="128" y="26" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Base (oval window)</text>
<text x="676" y="26" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600" text-anchor="end">Apex (far end)</text>
<text x="62" y="84" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">Sound from</text>
<text x="62" y="102" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">middle ear</text>
<line x1="18" y1="118" x2="114" y2="118" stroke="#c4b2ff" stroke-width="2.5" marker-end="url(#speech-ear-arr)"/>
<rect x="124" y="42" width="554" height="116" rx="18" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="401" y="68" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">Fluid-filled cochlea chamber</text>
<polygon points="136,104 660,84 660,132 136,112" fill="#7fd6e0" fill-opacity="0.22" stroke="#7fd6e0" stroke-width="2"/>
<circle cx="184" cy="108" r="6" fill="#c4b2ff"/>
<circle cx="330" cy="108" r="6" fill="#c4b2ff"/>
<circle cx="492" cy="108" r="6" fill="#c4b2ff"/>
<circle cx="620" cy="108" r="6" fill="#c4b2ff"/>
<text x="184" y="146" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">~8000 Hz</text>
<text x="330" y="146" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">~2000 Hz</text>
<text x="492" y="146" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">~500 Hz</text>
<text x="620" y="146" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">~100 Hz</text>
<text x="132" y="184" fill="#7fd6e0" font-family="inherit" font-size="15">Narrow and stiff</text>
<text x="132" y="204" fill="#bebaca" font-family="inherit" font-size="15">peaks for high pitches</text>
<text x="674" y="184" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="end">Wide and flexible</text>
<text x="674" y="204" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">peaks for low pitches</text>
<line x1="330" y1="158" x2="330" y2="218" stroke="#9691a5" stroke-width="1.5"/>
<line x1="492" y1="158" x2="492" y2="218" stroke="#9691a5" stroke-width="1.5"/>
<line x1="330" y1="218" x2="492" y2="218" stroke="#9691a5" stroke-width="1.5"/>
<text x="406" y="246" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">Hair cells send each band along the auditory nerve to the brain</text>
</svg><figcaption>Unrolled cochlea. Notice the counterintuitive taper: the basilar membrane is narrow and stiff near the entrance (high frequencies) and widens toward the far apex (low frequencies).</figcaption></figure>

**A worked contrast.** Think of what happens when a chord containing $500\text{ Hz}$ and $2000\text{ Hz}$ arrives at your ear simultaneously.

- The eardrum moves with the *sum* of both waves at once; it does not separate them.
- The ossicles transfer that combined motion to the oval window.
- Inside the cochlea, the $2000\text{ Hz}$ part peaks earlier (closer to the base), while the $500\text{ Hz}$ part travels further and peaks closer to the apex. Two separate groups of hair cells fire at the same time, telling your brain that both frequencies are present.

:::check Why is the eardrum (tympanic membrane) NOT the ear's frequency analyser?
The eardrum vibrates in response to the whole combined pressure wave at a single spot, so it does not separate low frequencies from high frequencies. The basilar membrane inside the cochlea splits the wave into frequency bands because its width and stiffness vary along its length.
:::

{{pyq:J26Q1_4}}

## From physical numbers to perception: pitch, loudness, and mels

**The problem.** If you double the power of a loudspeaker or add $200\text{ Hz}$ to a tone, your ear does not respond linearly. Adding $200\text{ Hz}$ to a low $200\text{ Hz}$ hum sounds like a huge musical leap (a full octave), while adding $200\text{ Hz}$ to a shrill $4000\text{ Hz}$ whistle barely sounds like a shift at all. Treating hertz as evenly spaced wastes resolution where humans cannot hear the difference.

**The idea in plain words.** **Psychophysics** studies the gap between what a physical instrument measures and what a human listener actually perceives. Three pairs matter most in speech technology:

| Physical quantity (measured by tools) | Psychophysical equivalent (perceived by ear) |
| :--- | :--- |
| Frequency (Hz) | **Pitch** |
| Intensity / amplitude (power, pressure) | **Loudness** |
| Spectral shape (harmonic balance, formants) | **Timbre** (tone quality) |

For loudness, human hearing spans a huge range of physical power, so engineers express ratios on a logarithmic **decibel (dB)** scale: $\text{dB} = 10 \log_{10}(P / P_{\text{ref}})$, where doubling power adds $10 \log_{10}(2) \approx 3.01\text{ dB}$ and multiplying power by $100$ adds $10 \log_{10}(100) = 20\text{ dB}$.

**The mechanism.** Pitch behaves similarly: roughly linear below $1000\text{ Hz}$ and increasingly logarithmic above it. Listening experiments produced the **mel scale** (named from *melody*), where equal steps in **mels** sound equally far apart to a human ear. One widely used formula converts frequency $f$ (in Hz) to mel $m$:

$$m = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right)$$

Here $2595$ scales the curve so that $1000\text{ Hz}$ lands right on $1000\text{ mels}$, and $700\text{ Hz}$ is the corner frequency where the curve transitions from nearly straight to strongly curved. Inverting the formula gives frequency back from mels:

$$f = 700 \left(10^{m / 2595} - 1\right)$$

Another perceptual scale you may see in older textbooks is the **Bark scale**, which groups frequencies into critical bands matching spacing along the basilar membrane. Keep the terminology straight: **pitch** is the perceptual equivalent of frequency; **mel** and **Bark** are specific numerical scales (units) built to measure pitch.

**A worked example.** Compare two frequency jumps that are both exactly $+200\text{ Hz}$ wide:

- Low pair ($200\text{ Hz}$ to $400\text{ Hz}$):
  - $m(200) = 2595 \log_{10}(1 + 200/700) = 2595 \log_{10}(1.28571) = 2595 \times 0.10914 \approx 283.23\text{ mels}$
  - $m(400) = 2595 \log_{10}(1 + 400/700) = 2595 \log_{10}(1.57143) = 2595 \times 0.19629 \approx 509.38\text{ mels}$
  - Difference: $509.38 - 283.23 = 226.15\text{ mels}$.

- High pair ($4000\text{ Hz}$ to $4200\text{ Hz}$):
  - $m(4000) = 2595 \log_{10}(1 + 4000/700) = 2595 \log_{10}(6.71429) = 2595 \times 0.82700 \approx 2146.06\text{ mels}$
  - $m(4200) = 2595 \log_{10}(1 + 4200/700) = 2595 \log_{10}(7.00000) = 2595 \times 0.84510 \approx 2193.03\text{ mels}$
  - Difference: $2193.03 - 2146.06 \approx 47.0\text{ mels}$ (more precisely $46.96\text{ mels}$ from unrounded values).

Even though both gaps are $200\text{ Hz}$ wide, the low pair feels $226.15 / 46.96 \approx 4.8$ times farther apart in perceived pitch. That is why the mel filterbank in [features and spectrograms](learn-features.html) places narrow, tightly packed filters at low frequencies and wide filters at high frequencies.

:::check Convert $500\text{ Hz}$ and $700\text{ Hz}$ to mels. Is the gap smaller or larger than the $200\text{ to }400\text{ Hz}$ gap ($226.2\text{ mels}$)?
$m(500) = 2595 \log_{10}(1 + 500/700) \approx 607.5\text{ mels}$ and $m(700) = 2595 \log_{10}(2) \approx 781.2\text{ mels}$. The gap is $781.2 - 607.5 = 173.7\text{ mels}$, smaller than $226.2\text{ mels}$ because the curve flattens as frequency rises.
:::

{{pyq:S22Q1_13}}

## How long speech sounds last

**The problem.** Speech models almost always slice audio into tiny fixed steps (often every $10\text{ ms}$ or $20\text{ ms}$). Yet human sounds do not last $10\text{ ms}$ each, and they do not all last the same length. Without knowing real sound durations, later ideas like HMM self-loops and token deduplication look completely arbitrary.

**The idea in plain words.** Reading speech in fixed $10\text{ ms}$ or $20\text{ ms}$ steps is like flipping through frames of a film strip. A quick snap of the fingers shows up in only one or two frames; someone holding a door open fills ten or twenty frames in a row. Spoken phonemes behave the exact same way.

**The mechanism.** Typical durations in conversational speech vary sharply by manner of articulation, stress, and speaking rate:

| Sound type | Typical duration (ms) | Notes |
| :--- | ---: | :--- |
| Stop burst / release (`/p/`, `/t/`, `/k/`) | $10\text{ to }40$ | Very short pop after a brief silence (closure lasts $40\text{ to }80\text{ ms}$) |
| Fricative (`/s/`, `/f/`, `/ʃ/`) | $80\text{ to }150$ | Steady turbulent noise you can hold out |
| Nasal (`/m/`, `/n/`) | $60\text{ to }120$ | Steady low-frequency hum |
| Unstressed vowel | $40\text{ to }80$ | Short and often reduced |
| Stressed vowel | $80\text{ to }180$ | Longer when emphasised or at the end of a phrase |

The exact same vowel `/a/` might last $60\text{ ms}$ in fast speech and $180\text{ ms}$ in slow, careful speech: a factor of three difference.

To see how many model frames a sound covers, divide its duration by the step size (**hop**) between consecutive frames:

$$\text{frames covered} = \frac{\text{duration (ms)}}{\text{hop (ms)}}$$

**A worked example.** Estimate the frame count for one utterance of the word "speech" lasting $430\text{ ms}$ total (`/s/` $120\text{ ms}$, `/p/` closure + burst $80\text{ ms}$, `/iː/` $130\text{ ms}$, `/tʃ/` $100\text{ ms}$). Run this short Python script:

```python
sounds = [("/s/", 120), ("/p/", 80), ("/i:/", 130), ("/tS/", 100)]
for phone, ms in sounds:
    print(f"{phone:4s}  {ms:3d} ms -> {ms / 10:4.1f} frames (10 ms hop), {ms / 20:4.1f} frames (20 ms hop)")
total = sum(ms for _, ms in sounds)
print(f"Total {total} ms -> {total / 10:.0f} frames (10 ms hop), {total / 20:.1f} frames (20 ms hop)")
```

Output:

```text
/s/   120 ms -> 12.0 frames (10 ms hop),  6.0 frames (20 ms hop)
/p/    80 ms ->  8.0 frames (10 ms hop),  4.0 frames (20 ms hop)
/i:/  130 ms -> 13.0 frames (10 ms hop),  6.5 frames (20 ms hop)
/tS/  100 ms -> 10.0 frames (10 ms hop),  5.0 frames (20 ms hop)
Total 430 ms -> 43 frames (10 ms hop), 21.5 frames (20 ms hop)
```

Keep those numbers in mind when you reach two later topics:

- In [hidden Markov models](learn-hmm.html), states need **self-loops** precisely because `/iː/` can span $6$ frames in fast speech or $18$ frames in slow speech.
- In [codecs and speech tokens](learn-codecs.html), self-supervised models emit one discrete token every $20\text{ ms}$, so a single $100\text{ ms}$ vowel emits about $5$ identical tokens in a row. Collapsing adjacent duplicates (**deduplication**) removes that frame-level repetition, though it throws away raw duration information.

:::check A speaker says a stressed vowel lasting $160\text{ ms}$. How many frames does it span with a $10\text{ ms}$ hop? Why does that create repeated symbols in a $50\text{ Hz}$ (20 ms) discrete token stream?
At a $10\text{ ms}$ hop it spans $160 / 10 = 16$ frames. At a $20\text{ ms}$ step ($50\text{ Hz}$) it spans $160 / 20 = 8$ frames, and because the mouth barely moves across the middle of the vowel, many adjacent frames map to the exact same cluster ID.
:::

## What gets asked

This table covers six end terms and seven quizzes. That is a small sample for this topic: 0 of 50 marks in the two recent end terms (May 2025, January 2026), 0 of 160 marks in the four older end terms (2022 and 2023), and 4 marks in seven quiz papers. All four questions are 1-mark recall or quick identification items, yet the ideas underneath unlock almost every higher-mark topic later on.

| Question pattern | Where it appeared | Marks |
| :--- | :--- | ---: |
| Identify a consonant's manner of articulation (such as `/f/`) | January 2026 Quiz 1 | 1 |
| Name the ear membrane that acts as a frequency analyser | January 2026 Quiz 1 | 1 |
| State whether voiced speech signals are periodic or aperiodic | May 2025 Quiz 1 | 1 |
| Name the psychophysical equivalent of frequency | September 2022 Quiz 1 | 1 |

Because every past question here is worth 1 mark, there is no long answer skeleton to memorise. Focus on keeping each pair of easily confused terms sharp, and be ready to add one crisp sentence explaining your choice on a quiz.

## Do not lose marks here

- **Voiced vs unvoiced waveform.** Wrong: "voiced sounds are aperiodic noise." Right: voiced sounds vibrate the vocal folds and produce **periodic** (more precisely, **quasi-periodic**) signals with clear harmonics; unvoiced sounds are **aperiodic**.
- **Fricative vs stop.** Wrong: "`/f/` is a stop because the lip touches the teeth." Right: `/f/` is a **fricative** because air keeps flowing through a narrow gap with steady hiss; a **stop** like `/p/` seals completely and pops briefly.
- **Basilar membrane vs eardrum.** Wrong: "the eardrum (tympanic membrane) acts as a frequency analyser." Right: the eardrum moves with the whole wave at once; the **basilar membrane** inside the cochlea splits it into frequency bands.
- **High vs low end of the cochlea.** Wrong: "the wide end of the basilar membrane hears high frequencies." Right: the **narrow, stiff base** peaks for **high** frequencies, and the **wide, flexible apex** peaks for **low** frequencies.
- **Pitch vs mel.** Wrong: "the psychophysical equivalent of frequency is mel." Right: the psychophysical equivalent of frequency is **pitch** (just as **loudness** is for intensity); **mel** is the unit of a perceptual pitch scale.
- **Pitch** ($F_0$) **vs formants** ($F_1, F_2, F_3$). Wrong: "vowels are identified by their fundamental frequency $F_0$." Right: $F_0$ comes from the vocal-fold source and sets pitch; **formants** come from the vocal-tract filter and identify the vowel.
- $F_1$ **axis direction.** Wrong: "high vowels like `/i/` have high $F_1$." Right: $F_1$ moves opposite to tongue height; high/close vowels (`/i/`, `/u/`) have **low** $F_1$, and low/open vowels (`/a/`, `/æ/`) have **high** $F_1$.
- **Grapheme vs phoneme vs phone.** Wrong: "every letter corresponds to one phoneme." Right: written letters (graphemes) map inconsistently to abstract meaning-changing units (phonemes, in `/ /`), which are spoken as concrete physical sounds (phones, in `[ ]`).

## Quick recap

- The source-filter model splits speech into a raw source (vocal-fold pulses or turbulent noise) multiplied in frequency by the vocal-tract filter.
- Voiced sounds vibrate the vocal folds to give quasi-periodic waves with harmonics at $k \cdot F_0$ where $F_0 = 1 / T_0$; unvoiced sounds are aperiodic noise.
- Formants ($F_1, F_2, F_3$) are vocal-tract resonances that distinguish vowels; $F_1$ falls as the tongue rises, and $F_2$ rises as the tongue moves forward.
- Consonants are labelled by voicing, place (lips back to glottis), and manner (stop, fricative, affricate, nasal, glide, liquid).
- Graphemes are letters, phonemes (`/ /`) are abstract meaning-changing units, and phones (`[ ]`) are actual spoken sounds shifted by coarticulation.
- The outer ear collects sound, the middle-ear ossicles match air to fluid impedance, and the basilar membrane in the cochlea separates frequencies from high (narrow stiff base) to low (wide flexible apex).
- Psychophysically, frequency maps to pitch, intensity to loudness, and spectral shape to timbre; the mel scale stretches low frequencies and compresses high ones.
- Real speech sounds last from about $20\text{ ms}$ (stop burst) to over $150\text{ ms}$ (stressed vowel), spanning multiple $10\text{ or }20\text{ ms}$ analysis frames.

## Key terms

- **Source-filter model**: A description of speech as a sound source (vocal-fold buzz or turbulent noise) shaped by a vocal-tract filter.
- **Vocal folds**: Two flexible folds of tissue in the larynx that vibrate to produce voiced sound.
- **Glottis**: The narrow opening between the vocal folds where air passes from the lungs.
- **Voiced sound**: A speech sound made with vibrating vocal folds, producing a quasi-periodic waveform with harmonics.
- **Unvoiced sound**: A speech sound made without vocal-fold vibration, producing an aperiodic noise or burst.
- **Fundamental frequency**: The vibration rate of the vocal folds, written $F_0 = 1 / T_0$, setting perceived pitch.
- **Harmonics**: Energy peaks at integer multiples of $F_0$ produced by repeating glottal pulses.
- **Formant**: A resonant frequency peak of the vocal tract ($F_1, F_2, F_3$) that shapes vowel identity.
- **Fricative**: A consonant made by forcing air through a tight gap to create steady turbulent noise, such as `/f/` or `/s/`.
- **Stop**: A consonant made by fully sealing airflow and releasing it in a brief burst, such as `/p/` or `/t/`.
- **Nasal**: A consonant made with the velum lowered so air hums out through the nose, such as `/m/` or `/n/`.
- **Velum**: The soft palate flap at the back of the mouth roof that opens or closes the nasal cavity.
- **Phoneme**: The smallest abstract sound unit in a language that can distinguish word meanings, written between slashes.
- **Phone**: A concrete physical speech sound as actually produced, written between square brackets.
- **Coarticulation**: The overlap of neighbouring speech movements because tongue, lips, and jaw cannot jump instantaneously.
- **Basilar membrane**: The tapered membrane inside the cochlea that vibrates at different places for different frequencies, acting as a frequency analyser.
- **Tonotopic mapping**: The layout along the basilar membrane where high frequencies peak near the base and low frequencies peak near the apex.
- **Pitch**: The psychophysical equivalent of physical frequency, perceived roughly logarithmically at high frequencies.
- **Mel scale**: A perceptual pitch scale in which equal numerical gaps sound equally far apart to human listeners.

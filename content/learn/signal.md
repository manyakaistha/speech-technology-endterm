With the maths tools from [Maths you need first](learn-foundations.html) in hand, the next question is how a second of someone saying "speech" enters a computer at all. A microphone feels tiny changes in air pressure over time, which is a smooth physical curve, not something Python can store in a list. To analyse or recognise speech, you need to describe waves by their height, speed, and starting offset, turn them into finite lists of numbers without distorting them, and test what basic operations do to those lists. This page gives you that complete signal toolbox, from sine waves and a four-point Fourier transform through sampling, quantisation, system properties, and convolution.

:::pre Before you start
- Powers, natural logs, sigma notation, dot products as similarity, and complex numbers described as a size and an angle: [Maths you need first](learn-foundations.html).
- Basic Python syntax (enough to read a five-line NumPy snippet).
:::

## Sound as a waveform

**The problem.** When a person speaks across a room, the air pressure at your ear rises and falls thousands of times per second. You cannot type a smooth, unbroken curve into a program or compare two recordings directly unless you have exact numbers that describe how big the swing is, how fast it repeats, and where it starts.

**The idea in plain words.** A **waveform** is a graph of air pressure (or microphone voltage) plotted against time. Think of watching one float bob up and down on a steady ripple. Three numbers capture that ripple completely: how high it rises above rest, how many full cycles happen each second, and where in the cycle it sits when you start your stopwatch.

**The mechanism.** The simplest repeating wave is a pure **sine wave**, written as a function of continuous time $t$ in seconds:

$$x(t) = A \sin(2\pi f t + \phi)$$

Every symbol plays one distinct job:
- **Amplitude** $A$: the peak height measured from zero (the resting pressure line). A larger $A$ means a louder sound. Note that $x(t)$ swings between $-A$ and $+A$.
- **Frequency** $f$: the number of full cycles per second, measured in **hertz (Hz)**. Higher $f$ sounds higher in pitch. The factor $2\pi$ converts cycles into radians because $\sin(\cdot)$ repeats every $2\pi$ radians.
- **Period** $T$: the duration of one full cycle, in seconds. Period and frequency are reciprocals:

$$T = \frac{1}{f} \qquad \text{and} \qquad f = \frac{1}{T}$$

- **Phase** $\phi$: the starting angle at $t = 0$, measured in radians. Shifting $\phi$ moves the whole wave left or right in time without changing its height or speed. Because one full cycle spans $2\pi$ radians, a phase shift of $\phi$ shifts the wave earlier by $\Delta t = \frac{\phi}{2\pi f} = \frac{\phi}{2\pi} T$ seconds.

<figure><svg viewBox="0 0 700 282" role="img" aria-label="Sine wave showing amplitude, period, and a quarter-cycle phase shift">
  <defs>
    <marker id="signal-arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1 L9 5 L1 9 Z" fill="#bebaca"/>
    </marker>
    <marker id="signal-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1 L9 5 L1 9 Z" fill="#c4b2ff"/>
    </marker>
    <marker id="signal-arr-acc2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1 L9 5 L1 9 Z" fill="#7fd6e0"/>
    </marker>
  </defs>
  <line x1="68" y1="148" x2="678" y2="148" stroke="#9691a5" stroke-width="1.5"/>
  <line x1="68" y1="48" x2="68" y2="236" stroke="#9691a5" stroke-width="1.5"/>
  <text x="688" y="153" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">t</text>
  <text x="58" y="153" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">0</text>
  <text x="58" y="77" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">+A</text>
  <text x="58" y="229" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">-A</text>
  <line x1="68" y1="72" x2="668" y2="72" stroke="#4b475c" stroke-width="1" stroke-dasharray="4 5"/>
  <line x1="68" y1="224" x2="668" y2="224" stroke="#4b475c" stroke-width="1" stroke-dasharray="4 5"/>
  <path d="M68.0,72.0 L70.5,72.1 L73.0,72.2 L75.5,72.5 L78.0,72.9 L80.5,73.5 L83.0,74.1 L85.5,74.9 L88.0,75.7 L90.5,76.7 L93.0,77.8 L95.5,79.0 L98.0,80.3 L100.5,81.7 L103.0,83.2 L105.5,84.8 L108.0,86.5 L110.5,88.3 L113.0,90.2 L115.5,92.2 L118.0,94.3 L120.5,96.4 L123.0,98.6 L125.5,100.9 L128.0,103.3 L130.5,105.8 L133.0,108.3 L135.5,110.9 L138.0,113.5 L140.5,116.2 L143.0,118.9 L145.5,121.7 L148.0,124.5 L150.5,127.4 L153.0,130.3 L155.5,133.2 L158.0,136.1 L160.5,139.1 L163.0,142.0 L165.5,145.0 L168.0,148.0 L170.5,151.0 L173.0,154.0 L175.5,156.9 L178.0,159.9 L180.5,162.8 L183.0,165.7 L185.5,168.6 L188.0,171.5 L190.5,174.3 L193.0,177.1 L195.5,179.8 L198.0,182.5 L200.5,185.1 L203.0,187.7 L205.5,190.2 L208.0,192.7 L210.5,195.1 L213.0,197.4 L215.5,199.6 L218.0,201.7 L220.5,203.8 L223.0,205.8 L225.5,207.7 L228.0,209.5 L230.5,211.2 L233.0,212.8 L235.5,214.3 L238.0,215.7 L240.5,217.0 L243.0,218.2 L245.5,219.3 L248.0,220.3 L250.5,221.1 L253.0,221.9 L255.5,222.5 L258.0,223.1 L260.5,223.5 L263.0,223.8 L265.5,223.9 L268.0,224.0 L270.5,223.9 L273.0,223.8 L275.5,223.5 L278.0,223.1 L280.5,222.5 L283.0,221.9 L285.5,221.1 L288.0,220.3 L290.5,219.3 L293.0,218.2 L295.5,217.0 L298.0,215.7 L300.5,214.3 L303.0,212.8 L305.5,211.2 L308.0,209.5 L310.5,207.7 L313.0,205.8 L315.5,203.8 L318.0,201.7 L320.5,199.6 L323.0,197.4 L325.5,195.1 L328.0,192.7 L330.5,190.2 L333.0,187.7 L335.5,185.1 L338.0,182.5 L340.5,179.8 L343.0,177.1 L345.5,174.3 L348.0,171.5 L350.5,168.6 L353.0,165.7 L355.5,162.8 L358.0,159.9 L360.5,156.9 L363.0,154.0 L365.5,151.0 L368.0,148.0 L370.5,145.0 L373.0,142.0 L375.5,139.1 L378.0,136.1 L380.5,133.2 L383.0,130.3 L385.5,127.4 L388.0,124.5 L390.5,121.7 L393.0,118.9 L395.5,116.2 L398.0,113.5 L400.5,110.9 L403.0,108.3 L405.5,105.8 L408.0,103.3 L410.5,100.9 L413.0,98.6 L415.5,96.4 L418.0,94.3 L420.5,92.2 L423.0,90.2 L425.5,88.3 L428.0,86.5 L430.5,84.8 L433.0,83.2 L435.5,81.7 L438.0,80.3 L440.5,79.0 L443.0,77.8 L445.5,76.7 L448.0,75.7 L450.5,74.9 L453.0,74.1 L455.5,73.5 L458.0,72.9 L460.5,72.5 L463.0,72.2 L465.5,72.1 L468.0,72.0 L470.5,72.1 L473.0,72.2 L475.5,72.5 L478.0,72.9 L480.5,73.5 L483.0,74.1 L485.5,74.9 L488.0,75.7 L490.5,76.7 L493.0,77.8 L495.5,79.0 L498.0,80.3 L500.5,81.7 L503.0,83.2 L505.5,84.8 L508.0,86.5 L510.5,88.3 L513.0,90.2 L515.5,92.2 L518.0,94.3 L520.5,96.4 L523.0,98.6 L525.5,100.9 L528.0,103.3 L530.5,105.8 L533.0,108.3 L535.5,110.9 L538.0,113.5 L540.5,116.2 L543.0,118.9 L545.5,121.7 L548.0,124.5 L550.5,127.4 L553.0,130.3 L555.5,133.2 L558.0,136.1 L560.5,139.1 L563.0,142.0 L565.5,145.0 L568.0,148.0 L570.5,151.0 L573.0,154.0 L575.5,156.9 L578.0,159.9 L580.5,162.8 L583.0,165.7 L585.5,168.6 L588.0,171.5 L590.5,174.3 L593.0,177.1 L595.5,179.8 L598.0,182.5 L600.5,185.1 L603.0,187.7 L605.5,190.2 L608.0,192.7 L610.5,195.1 L613.0,197.4 L615.5,199.6 L618.0,201.7 L620.5,203.8 L623.0,205.8 L625.5,207.7 L628.0,209.5 L630.5,211.2 L633.0,212.8 L635.5,214.3 L638.0,215.7 L640.5,217.0 L643.0,218.2 L645.5,219.3 L648.0,220.3 L650.5,221.1 L653.0,221.9 L655.5,222.5 L658.0,223.1 L660.5,223.5 L663.0,223.8 L665.5,223.9 L668.0,224.0" fill="none" stroke="#7fd6e0" stroke-width="2" stroke-dasharray="7 5"/>
  <path d="M68.0,148.0 L70.5,145.0 L73.0,142.0 L75.5,139.1 L78.0,136.1 L80.5,133.2 L83.0,130.3 L85.5,127.4 L88.0,124.5 L90.5,121.7 L93.0,118.9 L95.5,116.2 L98.0,113.5 L100.5,110.9 L103.0,108.3 L105.5,105.8 L108.0,103.3 L110.5,100.9 L113.0,98.6 L115.5,96.4 L118.0,94.3 L120.5,92.2 L123.0,90.2 L125.5,88.3 L128.0,86.5 L130.5,84.8 L133.0,83.2 L135.5,81.7 L138.0,80.3 L140.5,79.0 L143.0,77.8 L145.5,76.7 L148.0,75.7 L150.5,74.9 L153.0,74.1 L155.5,73.5 L158.0,72.9 L160.5,72.5 L163.0,72.2 L165.5,72.1 L168.0,72.0 L170.5,72.1 L173.0,72.2 L175.5,72.5 L178.0,72.9 L180.5,73.5 L183.0,74.1 L185.5,74.9 L188.0,75.7 L190.5,76.7 L193.0,77.8 L195.5,79.0 L198.0,80.3 L200.5,81.7 L203.0,83.2 L205.5,84.8 L208.0,86.5 L210.5,88.3 L213.0,90.2 L215.5,92.2 L218.0,94.3 L220.5,96.4 L223.0,98.6 L225.5,100.9 L228.0,103.3 L230.5,105.8 L233.0,108.3 L235.5,110.9 L238.0,113.5 L240.5,116.2 L243.0,118.9 L245.5,121.7 L248.0,124.5 L250.5,127.4 L253.0,130.3 L255.5,133.2 L258.0,136.1 L260.5,139.1 L263.0,142.0 L265.5,145.0 L268.0,148.0 L270.5,151.0 L273.0,154.0 L275.5,156.9 L278.0,159.9 L280.5,162.8 L283.0,165.7 L285.5,168.6 L288.0,171.5 L290.5,174.3 L293.0,177.1 L295.5,179.8 L298.0,182.5 L300.5,185.1 L303.0,187.7 L305.5,190.2 L308.0,192.7 L310.5,195.1 L313.0,197.4 L315.5,199.6 L318.0,201.7 L320.5,203.8 L323.0,205.8 L325.5,207.7 L328.0,209.5 L330.5,211.2 L333.0,212.8 L335.5,214.3 L338.0,215.7 L340.5,217.0 L343.0,218.2 L345.5,219.3 L348.0,220.3 L350.5,221.1 L353.0,221.9 L355.5,222.5 L358.0,223.1 L360.5,223.5 L363.0,223.8 L365.5,223.9 L368.0,224.0 L370.5,223.9 L373.0,223.8 L375.5,223.5 L378.0,223.1 L380.5,222.5 L383.0,221.9 L385.5,221.1 L388.0,220.3 L390.5,219.3 L393.0,218.2 L395.5,217.0 L398.0,215.7 L400.5,214.3 L403.0,212.8 L405.5,211.2 L408.0,209.5 L410.5,207.7 L413.0,205.8 L415.5,203.8 L418.0,201.7 L420.5,199.6 L423.0,197.4 L425.5,195.1 L428.0,192.7 L430.5,190.2 L433.0,187.7 L435.5,185.1 L438.0,182.5 L440.5,179.8 L443.0,177.1 L445.5,174.3 L448.0,171.5 L450.5,168.6 L453.0,165.7 L455.5,162.8 L458.0,159.9 L460.5,156.9 L463.0,154.0 L465.5,151.0 L468.0,148.0 L470.5,145.0 L473.0,142.0 L475.5,139.1 L478.0,136.1 L480.5,133.2 L483.0,130.3 L485.5,127.4 L488.0,124.5 L490.5,121.7 L493.0,118.9 L495.5,116.2 L498.0,113.5 L500.5,110.9 L503.0,108.3 L505.5,105.8 L508.0,103.3 L510.5,100.9 L513.0,98.6 L515.5,96.4 L518.0,94.3 L520.5,92.2 L523.0,90.2 L525.5,88.3 L528.0,86.5 L530.5,84.8 L533.0,83.2 L535.5,81.7 L538.0,80.3 L540.5,79.0 L543.0,77.8 L545.5,76.7 L548.0,75.7 L550.5,74.9 L553.0,74.1 L555.5,73.5 L558.0,72.9 L560.5,72.5 L563.0,72.2 L565.5,72.1 L568.0,72.0 L570.5,72.1 L573.0,72.2 L575.5,72.5 L578.0,72.9 L580.5,73.5 L583.0,74.1 L585.5,74.9 L588.0,75.7 L590.5,76.7 L593.0,77.8 L595.5,79.0 L598.0,80.3 L600.5,81.7 L603.0,83.2 L605.5,84.8 L608.0,86.5 L610.5,88.3 L613.0,90.2 L615.5,92.2 L618.0,94.3 L620.5,96.4 L623.0,98.6 L625.5,100.9 L628.0,103.3 L630.5,105.8 L633.0,108.3 L635.5,110.9 L638.0,113.5 L640.5,116.2 L643.0,118.9 L645.5,121.7 L648.0,124.5 L650.5,127.4 L653.0,130.3 L655.5,133.2 L658.0,136.1 L660.5,139.1 L663.0,142.0 L665.5,145.0 L668.0,148.0" fill="none" stroke="#c4b2ff" stroke-width="3"/>
  <line x1="168.0" y1="148" x2="168.0" y2="75.0" stroke="#c4b2ff" stroke-width="1.8" marker-start="url(#signal-arr-acc)" marker-end="url(#signal-arr-acc)"/>
  <text x="176.0" y="118" fill="#eeedf3" font-family="inherit" font-size="15">Amplitude A</text>
  <line x1="68.0" y1="54.0" x2="168.0" y2="54.0" stroke="#7fd6e0" stroke-width="1.8" marker-start="url(#signal-arr-acc2)" marker-end="url(#signal-arr-acc2)"/>
  <text x="118.0" y="44.0" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">shift &#966; = &#960;/2</text>
  <line x1="168.0" y1="244" x2="568.0" y2="244" stroke="#bebaca" stroke-width="1.8" marker-start="url(#signal-arr1)" marker-end="url(#signal-arr1)"/>
  <line x1="168.0" y1="72" x2="168.0" y2="250" stroke="#4b475c" stroke-width="1" stroke-dasharray="3 4"/>
  <line x1="568.0" y1="72" x2="568.0" y2="250" stroke="#4b475c" stroke-width="1" stroke-dasharray="3 4"/>
  <text x="368.0" y="270" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Period T = 4 ms (f = 1/T = 250 Hz)</text>
  <line x1="470" y1="28" x2="500" y2="28" stroke="#c4b2ff" stroke-width="3"/>
  <text x="508" y="33" fill="#eeedf3" font-family="inherit" font-size="15">&#966; = 0</text>
  <line x1="564" y1="28" x2="594" y2="28" stroke="#7fd6e0" stroke-width="2" stroke-dasharray="7 5"/>
  <text x="602" y="33" fill="#7fd6e0" font-family="inherit" font-size="15">&#966; = &#960;/2</text>
</svg><figcaption>A 250 Hz sine wave (solid) repeats every 4 ms with peak height $A$. Adding a phase shift of $\pi/2$ (dashed) moves the same wave earlier by 1 ms, one quarter of a period.</figcaption></figure>

**A worked example.** Take $x(t) = 0.8 \sin(2\pi \cdot 250\, t)$. Here $A = 0.8$ and $f = 250\text{ Hz}$. One cycle lasts:

$$T = \frac{1}{250} = 0.004\text{ s} = 4\text{ ms}.$$

Evaluate the wave at every millisecond across one cycle:
- At $t = 0\text{ ms}$: $0.8 \sin(0) = 0$.
- At $t = 1\text{ ms}$: $0.8 \sin(\pi/2) = +0.8$.
- At $t = 2\text{ ms}$: $0.8 \sin(\pi) = 0$.
- At $t = 3\text{ ms}$: $0.8 \sin(3\pi/2) = -0.8$.
- At $t = 4\text{ ms}$: $0.8 \sin(2\pi) = 0$.

Now add a phase shift of $\phi = \pi/2$ radians (a quarter cycle): $x_{\text{shift}}(t) = 0.8 \sin(2\pi \cdot 250\, t + \pi/2)$. At $t = 0\text{ ms}$ it is already at $+0.8$, matching where the original wave stood at $t = 1\text{ ms}$. The time shift is $\frac{\pi/2}{2\pi} \times 4\text{ ms} = 1\text{ ms}$ earlier. That is also why $\sin(\theta + \pi/2) = \cos(\theta)$.

As a second phase check, suppose a $200\text{ Hz}$ wave ($T = 5\text{ ms}$) has phase $\phi = \pi/3$. Since $\frac{\pi/3}{2\pi} = \frac{1}{6}$, the wave is shifted earlier by $\frac{5}{6} \approx 0.8333\text{ ms}$.

:::check A pure sine wave has frequency 400 Hz. What is its period in milliseconds, and how many milliseconds does a phase shift of $\pi$ radians move it?
Its period is $T = 1/400 = 0.0025\text{ s} = 2.5\text{ ms}$. A shift of $\pi$ radians is half a cycle ($\pi / 2\pi = 1/2$), so it moves the wave by $1.25\text{ ms}$ (turning every peak into a trough).
:::

## Adding sines and finding what is inside

**The problem.** Real speech never looks like a single clean sine wave. Even a steady vowel is a jagged, repeating shape. You need a way to build complex shapes out of simple parts, and a way to describe any such recipe in clean mathematical terms.

**The idea in plain words.** You can mix pure sine waves just like mixing paint colours or adding musical notes in a chord: scale each sine by a chosen strength and add them together. In linear algebra terms, the pure sines act like coordinate axes (**basis functions**), and adding scaled copies of them produces a **linear combination**.

**The mechanism.** Take a set of **basis** vectors or functions $\{\mathbf{b}_1, \mathbf{b}_2, \dots, \mathbf{b}_d\}$. They are linearly independent and span the whole space, meaning no basis element can be built out of the others, and every point in the space can be reached using them. Any vector $\mathbf{v}$ in that space is written uniquely as a **linear combination**:

$$\mathbf{v} = c_1 \mathbf{b}_1 + c_2 \mathbf{b}_2 + \dots + c_d \mathbf{b}_d$$

Notice what a linear combination allows and forbids: you may multiply each basis function by a scalar constant $c_k$ and add the results together. You do **not** square the basis functions, multiply two of them together, or pass them through a logarithm.

**A worked example.** In ordinary 3-D space, the standard basis is $\mathbf{i} = (1,0,0)$, $\mathbf{j} = (0,1,0)$, and $\mathbf{k} = (0,0,1)$. The point $(2, -3, 5)$ is the linear combination $2\mathbf{i} + (-3)\mathbf{j} + 5\mathbf{k}$.

Audio works the exact same way. Add a $200\text{ Hz}$ sine of amplitude $1.0$ and a $600\text{ Hz}$ sine of amplitude $0.5$:

$$x(t) = 1.0 \sin(2\pi \cdot 200\, t) + 0.5 \sin(2\pi \cdot 600\, t).$$

That is a linear combination of two sinusoidal basis functions with weights $1.0$ and $0.5$. The time-domain curve looks wavy and bumpy because the two tones reinforce at some moments and cancel at others. Yet in the **frequency domain**, the entire sound is just two bars: height $1.0$ at $200\text{ Hz}$, and height $0.5$ at $600\text{ Hz}$.

Try changing the frequencies and sizes in the interactive mixer below, and press Play on tone 1, tone 2, and the sum. Look at how the top waveform twists into a complex shape while the bottom spectrum stays cleanly as two separate bars.

{{widget:waves}}

:::check Is the expression $y(t) = 3\sin(2\pi \cdot 100\,t) + [\sin(2\pi \cdot 200\,t)]^2$ a linear combination of the two basis sines $\sin(2\pi \cdot 100\,t)$ and $\sin(2\pi \cdot 200\,t)$? Give a reason.
No. A linear combination only multiplies each basis function by a scalar and sums the terms. Squaring the second sine breaks that rule (in fact, $\sin^2(\theta) = \tfrac{1}{2} - \tfrac{1}{2}\cos(2\theta)$, which introduces a constant offset and a $400\text{ Hz}$ cosine).
:::

{{pyq:S22Q1_10}}

## Reading frequencies with a four-point DFT

**The problem.** Mixing two known sines goes in one direction. Speech hands you the reverse task: you hold the mixed waveform $x[n]$ and want to recover which frequencies are inside it, how strong each one is, and what phase each one starts with.

**The idea in plain words.** To test whether a mystery signal contains a frequency $k$, slide a matching reference wave along it, multiply point by point, and add up the products (a dot product, as in [Maths you need first](learn-foundations.html)). If that frequency is really present and lined up, positives meet positives and negatives meet negatives, so the sum grows large. If it is absent, positive and negative products cancel out toward zero.

### Quick reminder: complex numbers as a size and an angle

A pure sine alone can miss a wave that is shifted by $\pi/2$ (a cosine), because multiplying $\sin$ and $\cos$ over a full cycle sums to zero. The clean fix is to test against **both** a cosine and a sine at the same time using one complex number. Euler's formula packages them together:

$$e^{-j\theta} = \cos\theta - j\sin\theta$$

Here $j = \sqrt{-1}$ (electrical engineers and speech courses use $j$ instead of $i$ to avoid clashing with electric current). Think of a complex number $z = a + jb$ as a point $(a, b)$ on a 2-D plane:
- Its **magnitude** (size) is $\lvert z \rvert = \sqrt{a^2 + b^2}$, measuring how strong that frequency is.
- Its **angle** (phase) is $\arg(z) = \text{atan2}(b, a)$, measuring how shifted that wave is.

Four angles show up in a 4-point transform, and you can read them straight off the unit circle:
- $e^{0} = 1$
- $e^{-j\pi/2} = -j$
- $e^{-j\pi} = -1$
- $e^{-j 3\pi/2} = +j$

**The mechanism.** Given $N$ evenly spaced samples $x[0], x[1], \dots, x[N-1]$, the **Discrete Fourier Transform (DFT)** computes $N$ complex numbers $X[0], X[1], \dots, X[N-1]$:

$$X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-j\, 2\pi k n / N}, \qquad k = 0, 1, \dots, N-1.$$

Every piece has a clear role:
- $n$ steps through time samples $0, \dots, N-1$.
- $k$ picks which test frequency (**bin**) to check: bin $k$ completes exactly $k$ full cycles across the $N$ samples. Bin $k = 0$ tests a flat constant wave (the average level, called **DC**).
- The dot product $\sum_n x[n] e^{-j 2\pi k n / N}$ measures how strongly $x$ aligns with cosine (real part) and negative sine (imaginary part) at frequency bin $k$.
- If the signal was recorded at $f_s$ samples per second, bin $k$ corresponds to physical frequency $f_k = k \cdot \frac{f_s}{N}\text{ Hz}$.

The transform is completely reversible. The **Inverse DFT (IDFT)** rebuilds the exact samples as a linear combination of the complex sinusoid basis:

$$x[n] = \frac{1}{N} \sum_{k=0}^{N-1} X[k]\, e^{+j\, 2\pi k n / N}.$$

**A worked example.** Compute the 4-point DFT ($N = 4$) of $x = [1, 2, 0, -1]$ by hand. Here $2\pi / N = \pi/2$, so the angle is $-j \frac{\pi}{2} k n$.

- **Bin** $k = 0$ (weights $1, 1, 1, 1$):
  $$X[0] = 1(1) + 2(1) + 0(1) + (-1)(1) = 2.$$
  Magnitude $\lvert X[0] \rvert = 2$, angle $0^\circ$. Notice $X[0]$ is just the sum of all samples (4 times the average $0.5$).

- **Bin** $k = 1$ (angles $0, -\pi/2, -\pi, -3\pi/2$, so weights $1, -j, -1, +j$):
  $$X[1] = 1(1) + 2(-j) + 0(-1) + (-1)(j) = 1 - 3j.$$
  Magnitude $\lvert X[1] \rvert = \sqrt{1^2 + (-3)^2} = \sqrt{10} \approx 3.162$. Angle $\text{atan2}(-3, 1) \approx -71.57^\circ$.

- **Bin** $k = 2$ (weights $1, -1, 1, -1$):
  $$X[2] = 1(1) + 2(-1) + 0(1) + (-1)(-1) = 1 - 2 + 0 + 1 = 0.$$
  Magnitude $0$. This signal has zero energy at the alternating $+1, -1, +1, -1$ frequency.

- **Bin** $k = 3$ (angles $0, -3\pi/2, -3\pi, -9\pi/2$, which wrap to weights $1, +j, -1, -j$):
  $$X[3] = 1(1) + 2(j) + 0(-1) + (-1)(-j) = 1 + 3j.$$
  Magnitude $\sqrt{10} \approx 3.162$, angle $+71.57^\circ$.

Notice that $X[3] = 1 + 3j$ is the exact complex conjugate of $X[1] = 1 - 3j$. That always happens for real-valued audio signals: bins above $N/2$ mirror the bins below $N/2$, so they carry no new frequency information.

Quick reconstruction check at $n = 1$ (IDFT weights $e^{+j\frac{\pi}{2} k}$ are $1, +j, -1, -j$):

$$x[1] = \frac{1}{4}\bigl[2(1) + (1-3j)(j) + 0(-1) + (1+3j)(-j)\bigr] = \frac{1}{4}\bigl[2 + (j + 3) + (-j + 3)\bigr] = \frac{8}{4} = 2.$$

The imaginary parts $+j$ and $-j$ cancel perfectly, returning the original sample $x[1] = 2$.

If those four samples were captured at $f_s = 800\text{ Hz}$, the bin spacing is $f_s / N = 800 / 4 = 200\text{ Hz}$. So $k = 0$ is $0\text{ Hz}$, $k = 1$ is $200\text{ Hz}$, $k = 2$ is $400\text{ Hz}$, and $k = 3$ mirrors $-200\text{ Hz}$.

You can verify the arithmetic in Python (NumPy computes the same sum quickly using the Fast Fourier Transform, **FFT**):

```python
import numpy as np

x = np.array([1, 2, 0, -1])
X = np.fft.fft(x)
print("X =", X)
print("magnitude =", np.round(np.abs(X), 3))
print("reconstructed =", np.round(np.fft.ifft(X).real, 3))
```

Output:

```text
X = [2.+0.j 1.-3.j 0.+0.j 1.+3.j]
magnitude = [2.    3.162 0.    3.162]
reconstructed = [ 1.  2.  0. -1.]
```

:::check Compute the 4-point DFT of $x = [1, 0, -1, 0]$ by hand. Which frequency bin holds the energy?
- $X[0] = 1 + 0 - 1 + 0 = 0$
- $X[1] = 1(1) + 0(-j) + (-1)(-1) + 0(j) = 2$
- $X[2] = 1(1) + 0(-1) + (-1)(1) + 0(-1) = 0$
- $X[3] = 1(1) + 0(j) + (-1)(-1) + 0(-j) = 2$

All the energy sits in bin $k = 1$ (and its mirror $k = 3$), which makes sense because $[1, 0, -1, 0]$ is exactly one cycle of $\cos(2\pi \cdot 1 \cdot n / 4)$.
:::

## Sampling and counting samples per frame

**The problem.** A computer cannot store infinitely many values of $x(t)$ between $t = 0$ and $t = 1$ second. It has to take snapshots at regular moments and throw away the gaps between them.

**The idea in plain words.** **Sampling** is like filming a moving object with a camera that clicks at a steady shutter speed. Each snapshot measures the waveform height at one instant and puts that number into an array. Later, speech systems slice that long array into short overlapping chunks called **frames**.

**The mechanism.** Measure the continuous signal $x(t)$ once every $T_s$ seconds (the **sampling period**):

$$x[n] = x(n T_s) = x\!\left(\frac{n}{f_s}\right), \qquad n = 0, 1, 2, \dots$$

Here:
- $x(t)$ with round parentheses is a **continuous-time** signal (defined at every real time $t$).
- $x[n]$ with square brackets is a **discrete-time** sequence (indexed by integers $n$).
- **Sampling rate** (or **sampling frequency**) $f_s = \frac{1}{T_s}$ is how many samples are recorded per second, written in Hz or samples/s.

A frame lasting $T$ seconds contains $N$ samples:

$$N = f_s \times T.$$

Watch the units. Frame lengths in speech are almost always written in **milliseconds (ms)**, where $1\text{ s} = 1{,}000\text{ ms}$. Always divide milliseconds by $1{,}000$ before multiplying by $f_s$.

**A worked example.** Speech recognition commonly uses $f_s = 16{,}000\text{ Hz}$ and a $25\text{ ms}$ frame length:
- Sampling period: $T_s = \frac{1}{16{,}000} = 0.0000625\text{ s} = 0.0625\text{ ms}$ between adjacent samples.
- Frame length in seconds: $T = \frac{25}{1{,}000} = 0.025\text{ s}$.
- Samples in one frame: $N = 16{,}000 \times 0.025 = 400\text{ samples}$.

At telephone quality ($f_s = 8{,}000\text{ Hz}$), a $20\text{ ms}$ frame holds $8{,}000 \times 0.020 = 160\text{ samples}$. At CD quality ($f_s = 44{,}100\text{ Hz}$), a $20\text{ ms}$ frame holds $44{,}100 \times 0.020 = 882\text{ samples}$.

:::key Keep sampling rate and signal frequency apart
Both are measured in hertz, which invites confusion. The **signal frequency** $f$ describes the sound itself (how fast the air pressure vibrates, e.g. a $250\text{ Hz}$ vowel pitch or a $4{,}000\text{ Hz}$ hiss). The **sampling rate** $f_s$ describes your recorder (how many times per second you measure the pressure, e.g. $16{,}000$ samples/s). A single recording at $f_s = 16{,}000\text{ Hz}$ captures thousands of different signal frequencies at once.
:::

:::check How many samples are in a 20 ms frame of audio sampled at 48,000 Hz? How many in a 25 ms frame sampled at 8,000 Hz?
- At $48{,}000\text{ Hz}$: $T = 20/1{,}000 = 0.020\text{ s}$, so $N = 48{,}000 \times 0.020 = 960\text{ samples}$.
- At $8{,}000\text{ Hz}$: $T = 25/1{,}000 = 0.025\text{ s}$, so $N = 8{,}000 \times 0.025 = 200\text{ samples}$.
:::

{{pyq:J26_3}}

## Aliasing and the Nyquist limit

**The problem.** If you take snapshots too slowly, a fast wave can look identical to a completely different slow wave. Once those snapshots are saved, no algorithm in the world can tell which wave produced them.

**The idea in plain words.** You have seen this in video when a fast car wheel or helicopter blade appears to stand still or spin backwards. Each frame catches the spoke slightly behind where it was a moment ago. In audio, a high-pitched tone sampled too slowly disguises itself as a false low-pitched tone. That disguise is called **aliasing**.

**The mechanism.** Sampling a continuous signal at rate $f_s$ creates identical shifted copies of the signal's spectrum centred at $0, \pm f_s, \pm 2f_s, \dots$ If the original signal is **bandlimited** to a highest frequency $f_{\max}$ (meaning it has zero energy above $f_{\max}$), its original spectrum stretches from $-f_{\max}$ to $+f_{\max}$, a width of $2f_{\max}$.

The nearest shifted copy is centred at $+f_s$, so its left edge starts at $f_s - f_{\max}$. To keep that copy from crashing into $+f_{\max}$, you need:

$$f_s - f_{\max} \ge f_{\max} \implies f_s \ge 2 f_{\max}.$$

<figure><svg viewBox="0 0 700 374" role="img" aria-label="Spectral copies stay separated when sampling rate exceeds twice f_max, and overlap when sampling is too slow">
  <defs>
    <marker id="signal-arr3-err" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M1 1 L9 5 L1 9 Z" fill="#f39a89"/>
    </marker>
  </defs>
  <text x="32" y="28" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Safe sampling: f_s &gt; 2 f_max</text>
  <text x="350" y="58" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">low-pass filter keeps [-f_s/2, +f_s/2]</text>
  <rect x="243.0" y="68" width="214" height="80" fill="#c4b2ff" fill-opacity="0.08" stroke="#bebaca" stroke-width="1.5" stroke-dasharray="6 5"/>
  <line x1="32" y1="148" x2="668" y2="148" stroke="#9691a5" stroke-width="1.5"/>
  <path d="M58.0,148 L136.0,80 L214.0,148 Z" fill="#7fd6e0" fill-opacity="0.22" stroke="#7fd6e0" stroke-width="2" stroke-dasharray="5 4"/>
  <path d="M486.0,148 L564.0,80 L642.0,148 Z" fill="#7fd6e0" fill-opacity="0.22" stroke="#7fd6e0" stroke-width="2" stroke-dasharray="5 4"/>
  <path d="M272.0,148 L350.0,80 L428.0,148 Z" fill="#c4b2ff" fill-opacity="0.3" stroke="#c4b2ff" stroke-width="2"/>
  <text x="136" y="170" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">-f_s</text>
  <text x="272" y="170" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">-f_max</text>
  <text x="350" y="170" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0</text>
  <text x="428" y="170" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">+f_max</text>
  <text x="564" y="170" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">+f_s</text>
  <text x="32" y="210" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Aliasing: f_s &lt; 2 f_max (copies overlap)</text>
  <line x1="32" y1="310" x2="668" y2="310" stroke="#9691a5" stroke-width="1.5"/>
  <path d="M150.0,310 L228.0,242 L306.0,310 Z" fill="#7fd6e0" fill-opacity="0.22" stroke="#7fd6e0" stroke-width="2" stroke-dasharray="5 4"/>
  <path d="M394.0,310 L472.0,242 L550.0,310 Z" fill="#7fd6e0" fill-opacity="0.22" stroke="#7fd6e0" stroke-width="2" stroke-dasharray="5 4"/>
  <path d="M272.0,310 L350.0,242 L428.0,310 Z" fill="#c4b2ff" fill-opacity="0.28" stroke="#c4b2ff" stroke-width="2"/>
  <polygon points="394.0,310 411.0,295.2 428.0,310" fill="#f39a89" fill-opacity="0.7" stroke="#f39a89" stroke-width="1.5"/>
  <polygon points="272.0,310 289.0,295.2 306.0,310" fill="#f39a89" fill-opacity="0.7" stroke="#f39a89" stroke-width="1.5"/>
  <line x1="564" y1="240" x2="414.0" y2="289.2" stroke="#f39a89" stroke-width="1.8" marker-end="url(#signal-arr3-err)"/>
  <text x="572" y="236" fill="#f39a89" font-family="inherit" font-size="15" text-anchor="start">overlap</text>
  <text x="572" y="254" fill="#f39a89" font-family="inherit" font-size="15" text-anchor="start">(aliasing)</text>
  <text x="228" y="332" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">-f_s</text>
  <text x="350" y="332" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0</text>
  <text x="472" y="332" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">+f_s</text>
  <text x="350" y="362" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">frequency axis (original spectrum in purple, shifted copies in teal)</text>
</svg><figcaption>Sampling copies the original spectrum every $f_s\text{ Hz}$. When $f_s$ exceeds $2 f_{\max}$, an ideal low-pass filter recovers the centre copy cleanly. When $f_s$ falls below $2 f_{\max}$, the copies collide and cannot be pulled apart again.</figcaption></figure>

Two names sound nearly identical, so keep them locked apart:
- **Nyquist rate** $= 2 f_{\max}$: a property of the **signal**. It is the minimum sampling rate you need to capture a signal whose highest frequency is $f_{\max}$.
- **Nyquist frequency** $= f_s / 2$: a property of the **recorder**. It is the highest frequency a fixed sampling rate $f_s$ can represent cleanly.

:::note The strict inequality edge case
Strictly, the Nyquist-Shannon sampling theorem requires $f_s > 2 f_{\max}$. Test a pure sine right at $f = f_s / 2$ (say $500\text{ Hz}$ sampled at $f_s = 1{,}000\text{ Hz}$): the samples hit $\sin(\pi n) = 0, 0, 0, 0, \dots$, erasing the wave completely. In contrast, $\cos(\pi n) = +1, -1, +1, -1$ survives. Because of that zero-crossing edge case, strict textbooks write $f_s > 2 f_{\max}$ and real recorders add a margin above $2 f_{\max}$. In introductory exam MCQs, however, the option "greater than or equal to twice the maximum frequency" ($f_s \ge 2 f_{\max}$) is the intended standard answer.
:::

An aliased tone pretends to sit at a lower frequency. When a tone at frequency $f_0 > f_s / 2$ is sampled at $f_s$, its samples match a folded frequency:

$$f_{\text{alias}} = \lvert f_0 - k f_s \rvert$$

where $k$ is the integer nearest to $f_0 / f_s$ (so $f_{\text{alias}}$ lands inside $[0, f_s / 2]$).

**A worked example.** Suppose you sample at $f_s = 1{,}000\text{ Hz}$ (Nyquist frequency $f_s / 2 = 500\text{ Hz}$), and a tone at $f_0 = 700\text{ Hz}$ slips in without being filtered out first.
- Nearest multiple of $f_s$: $700 / 1{,}000 = 0.7$, which rounds to $k = 1$.
- Folded frequency: $f_{\text{alias}} = \lvert 700 - 1 \times 1{,}000 \rvert = 300\text{ Hz}$.

Check the sample values directly at $n = 0, 1, 2, 3, 4$:
- $\sin(2\pi \cdot 700 \cdot 1/1000) = \sin(1.4\pi) \approx -0.9511$
- $-\sin(2\pi \cdot 300 \cdot 1/1000) = -\sin(0.6\pi) \approx -0.9511$
- $\sin(2\pi \cdot 700 \cdot 2/1000) = \sin(2.8\pi) \approx +0.5878$
- $-\sin(2\pi \cdot 300 \cdot 2/1000) = -\sin(1.2\pi) \approx +0.5878$

Every single sample matches to the last digit. A $700\text{ Hz}$ tone is permanently masquerading as a $300\text{ Hz}$ tone (flipped upside down). To prevent this in real microphones, an **anti-aliasing low-pass filter** removes all frequencies above $f_s / 2$ *before* sampling.

In the other direction, for a signal already low-pass filtered at $f_{\max} = 4\text{ kHz}$ (classic telephony speech), the Nyquist rate is $2 \times 4\text{ kHz} = 8\text{ kHz}$. For human hearing up to $20\text{ kHz}$, the Nyquist rate is $40\text{ kHz}$; CD audio samples at $44.1\text{ kHz}$ to leave extra room for the practical filter transition band.

The interactive sampler below starts at exactly this $700\text{ Hz}$ tone sampled at $1{,}000\text{ Hz}$. Press both Play buttons to hear the true tone versus the false $300\text{ Hz}$ tone rebuilt from the dots, then raise the sampling rate above $1{,}400\text{ Hz}$ and watch the dashed curve lock onto the true wave.

{{widget:sampling}}

:::check You sample a recording at 800 Hz without an anti-aliasing filter, and a 650 Hz whistle is present. What alias frequency appears in your samples?
The Nyquist frequency is $800 / 2 = 400\text{ Hz}$, so $650\text{ Hz}$ aliases. Rounding $650/800 = 0.8125$ gives $k = 1$, so $f_{\text{alias}} = \lvert 650 - 800 \rvert = 150\text{ Hz}$.
:::

{{pyq:J26Q1_6}}

## Quantisation and bits

**The problem.** Sampling makes time discrete, yet each measurement $x[n]$ is still a real number like $0.1837492\dots$ A computer stores numbers using a finite number of bits, so it must round every sample height to a nearby preset value.

**The idea in plain words.** Picture drawing a smooth wave on graph paper. Vertical grid lines represent sampling moments. Horizontal grid lines represent allowed heights. **Quantisation** snaps every sample dot vertically onto the nearest horizontal line and saves that line's binary code.

<figure><svg viewBox="0 0 700 318" role="img" aria-label="Sampling in time and quantising amplitude into 8 discrete 3-bit levels">
  <defs>
    <marker id="signal-arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1 L9 5 L1 9 Z" fill="#bebaca"/>
    </marker>
  </defs>
  <text x="12" y="26" fill="#eeedf3" font-family="inherit" font-size="15">3-bit code</text>
  <circle cx="290" cy="21" r="4.5" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
  <text x="302" y="26" fill="#7fd6e0" font-family="inherit" font-size="15">true sample</text>
  <circle cx="430" cy="21" r="5.5" fill="#c4b2ff"/>
  <text x="442" y="26" fill="#eeedf3" font-family="inherit" font-size="15">quantised value</text>
  <line x1="96" y1="230.0" x2="650" y2="230.0" stroke="#4b475c" stroke-width="1"/><text x="86" y="235.0" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">000</text><line x1="96" y1="206.0" x2="650" y2="206.0" stroke="#4b475c" stroke-width="1"/><text x="86" y="211.0" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">001</text><line x1="96" y1="182.0" x2="650" y2="182.0" stroke="#4b475c" stroke-width="1"/><text x="86" y="187.0" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">010</text><line x1="96" y1="158.0" x2="650" y2="158.0" stroke="#4b475c" stroke-width="1"/><text x="86" y="163.0" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">011</text><line x1="96" y1="134.0" x2="650" y2="134.0" stroke="#4b475c" stroke-width="1"/><text x="86" y="139.0" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">100</text><line x1="96" y1="110.0" x2="650" y2="110.0" stroke="#4b475c" stroke-width="1"/><text x="86" y="115.0" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">101</text><line x1="96" y1="86.0" x2="650" y2="86.0" stroke="#4b475c" stroke-width="1"/><text x="86" y="91.0" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">110</text><line x1="96" y1="62.0" x2="650" y2="62.0" stroke="#4b475c" stroke-width="1"/><text x="86" y="67.0" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">111</text>
  <line x1="96" y1="146.0" x2="650" y2="146.0" stroke="#9691a5" stroke-width="1.2"/>
  <path d="M96.0,140.8 L98.8,137.0 L101.5,133.3 L104.3,129.5 L107.1,125.7 L109.8,121.8 L112.6,118.0 L115.4,114.2 L118.2,110.4 L120.9,106.7 L123.7,103.0 L126.5,99.4 L129.2,95.9 L132.0,92.5 L134.8,89.2 L137.6,86.1 L140.3,83.0 L143.1,80.2 L145.9,77.4 L148.6,74.9 L151.4,72.5 L154.2,70.3 L156.9,68.4 L159.7,66.6 L162.5,65.0 L165.2,63.7 L168.0,62.5 L170.8,61.6 L173.6,60.9 L176.3,60.5 L179.1,60.3 L181.9,60.3 L184.6,60.5 L187.4,61.0 L190.2,61.6 L192.9,62.5 L195.7,63.7 L198.5,65.0 L201.3,66.5 L204.0,68.2 L206.8,70.1 L209.6,72.2 L212.3,74.5 L215.1,76.9 L217.9,79.4 L220.7,82.1 L223.4,84.9 L226.2,87.8 L229.0,90.9 L231.7,94.0 L234.5,97.2 L237.3,100.4 L240.0,103.7 L242.8,107.0 L245.6,110.4 L248.4,113.7 L251.1,117.1 L253.9,120.4 L256.7,123.7 L259.4,127.0 L262.2,130.2 L265.0,133.3 L267.7,136.4 L270.5,139.4 L273.3,142.3 L276.1,145.1 L278.8,147.8 L281.6,150.4 L284.4,152.9 L287.1,155.2 L289.9,157.4 L292.7,159.5 L295.4,161.4 L298.2,163.2 L301.0,164.9 L303.8,166.4 L306.5,167.8 L309.3,169.1 L312.1,170.2 L314.8,171.2 L317.6,172.1 L320.4,172.8 L323.1,173.5 L325.9,174.0 L328.7,174.4 L331.4,174.7 L334.2,174.9 L337.0,175.0 L339.8,175.1 L342.5,175.1 L345.3,175.0 L348.1,174.9 L350.8,174.8 L353.6,174.6 L356.4,174.4 L359.1,174.2 L361.9,173.9 L364.7,173.7 L367.5,173.5 L370.2,173.3 L373.0,173.2 L375.8,173.0 L378.5,173.0 L381.3,172.9 L384.1,173.0 L386.9,173.1 L389.6,173.2 L392.4,173.4 L395.2,173.7 L397.9,174.1 L400.7,174.6 L403.5,175.1 L406.2,175.7 L409.0,176.4 L411.8,177.1 L414.5,178.0 L417.3,178.9 L420.1,179.9 L422.9,180.9 L425.6,182.1 L428.4,183.2 L431.2,184.4 L433.9,185.7 L436.7,187.0 L439.5,188.3 L442.2,189.6 L445.0,191.0 L447.8,192.3 L450.6,193.7 L453.3,195.0 L456.1,196.3 L458.9,197.5 L461.6,198.7 L464.4,199.9 L467.2,200.9 L470.0,201.9 L472.7,202.8 L475.5,203.6 L478.3,204.3 L481.0,204.9 L483.8,205.3 L486.6,205.6 L489.3,205.8 L492.1,205.8 L494.9,205.6 L497.6,205.3 L500.4,204.8 L503.2,204.1 L506.0,203.3 L508.7,202.3 L511.5,201.0 L514.3,199.7 L517.0,198.1 L519.8,196.3 L522.6,194.4 L525.4,192.2 L528.1,189.9 L530.9,187.5 L533.7,184.8 L536.4,182.0 L539.2,179.0 L542.0,175.9 L544.7,172.7 L547.5,169.3 L550.3,165.8 L553.0,162.2 L555.8,158.5 L558.6,154.7 L561.4,150.8 L564.1,146.8 L566.9,142.9 L569.7,138.8 L572.4,134.8 L575.2,130.7 L578.0,126.7 L580.8,122.7 L583.5,118.7 L586.3,114.7 L589.1,110.8 L591.8,107.0 L594.6,103.3 L597.4,99.7 L600.1,96.2 L602.9,92.8 L605.7,89.5 L608.5,86.5 L611.2,83.5 L614.0,80.8 L616.8,78.2 L619.5,75.8 L622.3,73.6 L625.1,71.6 L627.8,69.8 L630.6,68.3 L633.4,66.9 L636.1,65.8 L638.9,64.9 L641.7,64.2 L644.5,63.7 L647.2,63.5 L650.0,63.5" fill="none" stroke="#7fd6e0" stroke-width="2"/>
  <line x1="96.0" y1="50" x2="96.0" y2="242" stroke="#4b475c" stroke-width="1" stroke-dasharray="3 5"/><line x1="96.0" y1="146.0" x2="96.0" y2="134.0" stroke="#c4b2ff" stroke-width="2"/><circle cx="96.0" cy="140.8" r="4.5" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/><circle cx="96.0" cy="134.0" r="5.5" fill="#c4b2ff"/><text x="96.0" y="266" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">n=0</text><line x1="175.1" y1="50" x2="175.1" y2="242" stroke="#4b475c" stroke-width="1" stroke-dasharray="3 5"/><line x1="175.1" y1="146.0" x2="175.1" y2="62.0" stroke="#c4b2ff" stroke-width="2"/><circle cx="175.1" cy="60.7" r="4.5" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/><circle cx="175.1" cy="62.0" r="5.5" fill="#c4b2ff"/><text x="175.1" y="266" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">n=1</text><line x1="254.3" y1="50" x2="254.3" y2="242" stroke="#4b475c" stroke-width="1" stroke-dasharray="3 5"/><line x1="254.3" y1="146.0" x2="254.3" y2="110.0" stroke="#c4b2ff" stroke-width="2"/><circle cx="254.3" cy="120.9" r="4.5" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/><circle cx="254.3" cy="110.0" r="5.5" fill="#c4b2ff"/><text x="254.3" y="266" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">n=2</text><line x1="333.4" y1="50" x2="333.4" y2="242" stroke="#4b475c" stroke-width="1" stroke-dasharray="3 5"/><line x1="333.4" y1="146.0" x2="333.4" y2="182.0" stroke="#c4b2ff" stroke-width="2"/><circle cx="333.4" cy="174.9" r="4.5" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/><circle cx="333.4" cy="182.0" r="5.5" fill="#c4b2ff"/><text x="333.4" y="266" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">n=3</text><line x1="412.6" y1="50" x2="412.6" y2="242" stroke="#4b475c" stroke-width="1" stroke-dasharray="3 5"/><line x1="412.6" y1="146.0" x2="412.6" y2="182.0" stroke="#c4b2ff" stroke-width="2"/><circle cx="412.6" cy="177.4" r="4.5" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/><circle cx="412.6" cy="182.0" r="5.5" fill="#c4b2ff"/><text x="412.6" y="266" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">n=4</text><line x1="491.7" y1="50" x2="491.7" y2="242" stroke="#4b475c" stroke-width="1" stroke-dasharray="3 5"/><line x1="491.7" y1="146.0" x2="491.7" y2="206.0" stroke="#c4b2ff" stroke-width="2"/><circle cx="491.7" cy="205.8" r="4.5" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/><circle cx="491.7" cy="206.0" r="5.5" fill="#c4b2ff"/><text x="491.7" y="266" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">n=5</text><line x1="570.9" y1="50" x2="570.9" y2="242" stroke="#4b475c" stroke-width="1" stroke-dasharray="3 5"/><line x1="570.9" y1="146.0" x2="570.9" y2="134.0" stroke="#c4b2ff" stroke-width="2"/><circle cx="570.9" cy="137.1" r="4.5" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/><circle cx="570.9" cy="134.0" r="5.5" fill="#c4b2ff"/><text x="570.9" y="266" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">n=6</text><line x1="650.0" y1="50" x2="650.0" y2="242" stroke="#4b475c" stroke-width="1" stroke-dasharray="3 5"/><line x1="650.0" y1="146.0" x2="650.0" y2="62.0" stroke="#c4b2ff" stroke-width="2"/><circle cx="650.0" cy="63.5" r="4.5" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/><circle cx="650.0" cy="62.0" r="5.5" fill="#c4b2ff"/><text x="650.0" y="266" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">n=7</text>
  <line x1="266.3" y1="120.9" x2="266.3" y2="110.0" stroke="#f39a89" stroke-width="2.5"/><text x="274.3" y="120.4" fill="#f39a89" font-family="inherit" font-size="15">rounding error</text>
  <line x1="412.6" y1="286" x2="491.7" y2="286" stroke="#bebaca" stroke-width="1.8" marker-start="url(#signal-arr2)" marker-end="url(#signal-arr2)"/>
  <text x="452.1" y="308" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">T_s = 1 / f_s</text>
  <line x1="664" y1="134.0" x2="664" y2="158.0" stroke="#bebaca" stroke-width="1.8"/>
  <line x1="659" y1="134.0" x2="669" y2="134.0" stroke="#bebaca" stroke-width="1.5"/>
  <line x1="659" y1="158.0" x2="669" y2="158.0" stroke="#bebaca" stroke-width="1.5"/>
  <text x="675" y="151.0" fill="#eeedf3" font-family="inherit" font-size="15">&#916;</text>
</svg><figcaption>Turning a continuous wave into digital numbers rounds on two axes at once. Sampling picks measurements every $T_s$ seconds, and 3-bit quantisation snaps each height to the nearest of 8 levels spaced by $\Delta$. The gap between a hollow dot and its filled dot is the quantisation error.</figcaption></figure>

**The mechanism.** A uniform **quantiser** with **bit depth** $B$ bits per sample has:

$$L = 2^B \text{ levels.}$$

If the input voltage spans from $x_{\min}$ to $x_{\max}$, the spacing between neighbouring levels (**step size**) is:

$$\Delta = \frac{x_{\max} - x_{\min}}{L} = \frac{x_{\max} - x_{\min}}{2^B}.$$

When each true sample is rounded to the nearest level, the **quantisation error** $e[n] = x[n] - \hat{x}[n]$ is always bounded by half a step: $\lvert e[n] \rvert \le \Delta / 2$. That tiny rounding mismatch sounds like faint background hiss (**quantisation noise**). Adding just $1$ extra bit doubles the number of levels, halves $\Delta$, and improves the signal-to-noise ratio (**SNR**) by roughly $6\text{ dB}$:

$$\text{SNR}_{\text{dB}} \approx 6.02\, B + 1.76.$$

(This assumes a full-scale sine wave and uniform rounding.) Finally, the raw **bitrate** (bits sent or stored every second, for mono audio) is:

$$\text{bitrate} = f_s \times B \text{ bits/s}.$$

**A worked example.** Build a 3-bit uniform quantiser ($B = 3$) over $[-1, +1]$:
- Number of levels: $L = 2^3 = 8$.
- Step size: $\Delta = \frac{1 - (-1)}{8} = \frac{2}{8} = 0.25$.
- Placing each level at the centre of its bin (a mid-rise quantiser) gives $-0.875, -0.625, -0.375, -0.125, +0.125, +0.375, +0.625, +0.875$, coded `000` through `111`.
- Maximum rounding error: $\Delta / 2 = 0.125$.

Quantise three sample values:
- $x = +0.18$ snaps to $+0.125$ (`100`), error $= +0.18 - 0.125 = +0.055$.
- $x = -0.62$ snaps to $-0.625$ (`001`), error $= -0.62 - (-0.625) = +0.005$.
- $x = +0.79$ snaps to $+0.875$ (`111`), error $= +0.79 - 0.875 = -0.085$.

Every error sits inside $[-0.125, +0.125]$. With $3$ bits, $\text{SNR} \approx 6.02(3) + 1.76 \approx 19.8\text{ dB}$, which sounds noticeably grainy. Now compare real formats:
- Telephone speech ($8\text{ kHz}$, $8$-bit): $2^8 = 256$ levels, $\text{SNR} \approx 49.9\text{ dB}$, bitrate $8{,}000 \times 8 = 64\text{ kbit/s}$ ($480\text{ kB}$ per minute).
- Standard ASR speech ($16\text{ kHz}$, $16$-bit): $2^{16} = 65{,}536$ levels, $\text{SNR} \approx 98.1\text{ dB}$, bitrate $16{,}000 \times 16 = 256\text{ kbit/s}$ ($1.92\text{ MB}$, or $1.83\text{ MiB}$, per minute).

:::check A uniform quantiser uses 4 bits over the range [-1, +1]. How many levels does it have, what is the step size, what is the worst-case rounding error, and roughly what SNR does it achieve?
Levels: $L = 2^4 = 16$. Step size: $\Delta = 2 / 16 = 0.125$. Worst-case rounding error: $\Delta / 2 = 0.0625$. Approximate SNR: $6.02(4) + 1.76 \approx 25.8\text{ dB}$.
:::

## Testing discrete-time systems

**The problem.** Once audio is a sequence $x[n]$, you run it through operations: amplify it, smooth out noise, delay it, square it to measure energy, or speed it up. Later lessons need to know which operations behave cleanly enough to use Fourier analysis and filters on them.

**The idea in plain words.** A **discrete-time system** $T$ is a box that takes an input sequence $x[n]$ and produces an output sequence $y[n] = T\{x[n]\}$. Three simple tests tell you whether that box plays by clean rules:
- **Linearity:** mixing two inputs before the box gives the same result as running them separately and mixing the outputs.
- **Time-invariance:** running the same recording tomorrow gives the exact same result, just shifted to tomorrow.
- **Causality:** the box never peeks into the future.

**The mechanism.** Run each test formally, using arbitrary constants $a, b$, arbitrary inputs $x_1[n], x_2[n]$, and an arbitrary integer shift $n_0$:

1. **Linear (satisfies superposition):**
   $$T\{a x_1[n] + b x_2[n]\} = a T\{x_1[n]\} + b T\{x_2[n]\}.$$
   A quick shortcut to *disprove* linearity: plug in zero input $x[n] = 0$. Every linear system must output $y[n] = 0$ (because $a = b = 0$ forces the right-hand side to $0$). If zero input gives a non-zero output, the system is immediately **non-linear**. (Passing zero-in-zero-out does *not* prove linearity by itself; you still have to check scaling and addition.)

2. **Time-invariant (TI):**
   Compare two branches:
   - **Branch 1 (delay input first):** define $x_d[n] = x[n - n_0]$ and pass it into $T$ to get $y_1[n] = T\{x[n - n_0]\}$. Replace only $x[k]$ with $x[k - n_0]$ wherever $x$ appears. Leave any standalone $n$ alone.
   - **Branch 2 (delay output second):** take the formula for $y[n]$ and replace **every** $n$ in the whole equation with $n - n_0$, giving $y[n - n_0]$.
   If $y_1[n] = y[n - n_0]$ for all $n$ and all $n_0$, the system is **time-invariant**. Otherwise it is **time-variant (TV)**.

<figure><svg viewBox="0 0 700 250" role="img" aria-label="Two-branch diagram showing the time-invariance test">
  <defs>
    <marker id="signal-arr4" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M1 1 L9 5 L1 9 Z" fill="#9691a5"/>
    </marker>
    <marker id="signal-arr4-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M1 1 L9 5 L1 9 Z" fill="#c4b2ff"/>
    </marker>
    <marker id="signal-arr4-acc2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M1 1 L9 5 L1 9 Z" fill="#7fd6e0"/>
    </marker>
  </defs>
  <text x="26" y="130" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">x[n]</text>
  <path d="M68,125 L94,125 L94,64 L128,64" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#signal-arr4)"/>
  <path d="M68,125 L94,125 L94,186 L128,186" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#signal-arr4)"/>
  <text x="200" y="28" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">Path 1: delay input first</text>
  <rect x="132" y="40" width="136" height="48" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
  <text x="200" y="69" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Delay by n&#8320;</text>
  <line x1="268" y1="64" x2="344" y2="64" stroke="#9691a5" stroke-width="2" marker-end="url(#signal-arr4)"/>
  <text x="307" y="54" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">x[n-n&#8320;]</text>
  <rect x="348" y="40" width="124" height="48" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
  <text x="410" y="69" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">System T</text>
  <path d="M472,64 L548,64 L548,99" fill="none" stroke="#c4b2ff" stroke-width="2" marker-end="url(#signal-arr4-acc)"/>
  <text x="534" y="52" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">T&#123;x[n-n&#8320;]&#125;</text>
  <text x="200" y="234" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">Path 2: delay output second</text>
  <rect x="132" y="162" width="136" height="48" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
  <text x="200" y="191" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">System T</text>
  <line x1="268" y1="186" x2="344" y2="186" stroke="#9691a5" stroke-width="2" marker-end="url(#signal-arr4)"/>
  <text x="307" y="176" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">y[n]</text>
  <rect x="348" y="162" width="124" height="48" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
  <text x="410" y="191" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">Delay by n&#8320;</text>
  <path d="M472,186 L548,186 L548,151" fill="none" stroke="#7fd6e0" stroke-width="2" marker-end="url(#signal-arr4-acc2)"/>
  <text x="534" y="210" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">y[n-n&#8320;]</text>
  <circle cx="548" cy="125" r="22" fill="#24222e" stroke="#eeedf3" stroke-width="2"/>
  <text x="548" y="131" fill="#eeedf3" font-family="inherit" font-size="18" text-anchor="middle">=</text>
  <text x="582" y="114" fill="#eeedf3" font-family="inherit" font-size="15">Match: TI</text>
  <text x="582" y="140" fill="#f39a89" font-family="inherit" font-size="15">Differ: TV</text>
</svg><figcaption>To test time-invariance, compare delaying the input before the system (top) with delaying the output after the system (bottom). They match for every input and shift $n_0$ only when the system is time-invariant (TI).</figcaption></figure>

3. **Causal:**
   The output $y[n]$ at index $n$ depends only on present and past inputs ($x[k]$ for $k \le n$), never on future inputs ($k > n$).
   - **Causal:** uses only $k \le n$ (for example, $x[n]$ and $x[n-1]$).
   - **Memoryless** (a special case of causal): uses *only* the current sample $x[n]$.
   - **Non-causal:** uses at least one future sample $k > n$ (often mixed with present or past samples).
   - **Anti-causal:** depends *only* on strictly future samples ($k > n$), or in looser course phrasing, fails causality because it needs future samples. State clearly whether it also uses past or present samples so your answer is watertight.

**Six worked examples (testing every common trap):**

1. $y[n] = 3x[n] - 2x[n-1]$
   - *Linear:* $T\{ax_1 + bx_2\} = 3(ax_1[n]+bx_2[n]) - 2(ax_1[n-1]+bx_2[n-1]) = a(3x_1[n]-2x_1[n-1]) + b(3x_2[n]-2x_2[n-1]) = ay_1[n] + by_2[n]$. **Linear.**
   - *Time-invariance:* Branch 1 gives $3x[n-n_0] - 2x[n-n_0-1]$. Branch 2 replaces every $n$ in $y[n]$ with $n-n_0$, giving $3x[n-n_0] - 2x[(n-n_0)-1] = 3x[n-n_0] - 2x[n-n_0-1]$. Identical. **Time-invariant.**
   - *Causality:* Uses $x[n]$ (present) and $x[n-1]$ (past). No future input. **Causal.**

2. $y[n] = x[n] + 5$
   - *Linear:* Zero input gives $y[n] = 0 + 5 = 5 \ne 0$. (Formally, $T\{ax_1+bx_2\} = ax_1[n]+bx_2[n]+5$, while $ay_1[n]+by_2[n] = ax_1[n]+bx_2[n]+5(a+b)$; these differ whenever $a + b \ne 1$.) **Non-linear** (it is *affine*, not linear).
   - *Time-invariance:* Branch 1 gives $x[n-n_0] + 5$. Branch 2 gives $x[n-n_0] + 5$. Identical. **Time-invariant.**
   - *Causality:* Uses only $x[n]$. **Causal** (memoryless).

3. $y[n] = \lvert x[n] \rvert$
   - *Linear:* Zero input gives $0$, so the zero test does not catch it. Check scaling with $a = -2$ and $x[n] = 1$: $T\{-2 \cdot 1\} = \lvert -2 \rvert = 2$, whereas $-2 T\{1\} = -2 \lvert 1 \rvert = -2$. Since $2 \ne -2$, it is **non-linear**.
   - *Time-invariance:* Branch 1 gives $\lvert x[n-n_0] \rvert$. Branch 2 gives $\lvert x[n-n_0] \rvert$. **Time-invariant.**
   - *Causality:* Uses only $x[n]$. **Causal** (memoryless).

4. $y[n] = \cos(n)\, x[n]$
   - *Linear:* $T\{ax_1+bx_2\} = \cos(n)(ax_1[n]+bx_2[n]) = a\cos(n)x_1[n] + b\cos(n)x_2[n] = ay_1[n] + by_2[n]$. **Linear.**
   - *Time-invariance:* Branch 1 replaces $x$ with shifted $x_d[n] = x[n-n_0]$, leaving the multiplier $\cos(n)$ untouched: $y_1[n] = \cos(n)\, x[n-n_0]$. Branch 2 replaces **every** $n$ in $y[n]$ with $n-n_0$: $y[n-n_0] = \cos(n-n_0)\, x[n-n_0]$. Since $\cos(n) \ne \cos(n-n_0)$ in general, it is **time-variant**.
   - *Causality:* Uses only the current sample $x[n]$ multiplied by a known time weight. **Causal** (memoryless).

5. $y[n] = \tfrac{1}{2}(x[n] + x[n+1])$
   - *Linear:* $\tfrac{1}{2}(ax_1[n]+bx_2[n]+ax_1[n+1]+bx_2[n+1]) = ay_1[n] + by_2[n]$. **Linear.**
   - *Time-invariance:* Both branches give $\tfrac{1}{2}(x[n-n_0] + x[n-n_0+1])$. **Time-invariant.**
   - *Causality:* To compute $y[n]$ right now, you need $x[n+1]$ (one step in the future). **Non-causal**.

6. $y[n] = x[3n]$ (keeping every third sample, called downsampling)
   - *Linear:* $T\{ax_1+bx_2\} = ax_1[3n] + bx_2[3n] = ay_1[n] + by_2[n]$. **Linear.**
   - *Time-invariance:* Branch 1 forms $x_d[n] = x[n-n_0]$ first, then evaluates at index $3n$: $y_1[n] = x_d[3n] = x[3n - n_0]$. Branch 2 takes $y[n] = x[3n]$ and replaces $n$ with $n - n_0$: $y[n-n_0] = x[3(n-n_0)] = x[3n - 3n_0]$. Since $3n - n_0 \ne 3n - 3n_0$ for $n_0 \ne 0$, it is **time-variant**.
   - *Causality:* At $n = 1$, $y[1] = x[3]$, which needs a future sample ($3 > 1$). At $n = -1$, $y[-1] = x[-3]$, which needs a past sample ($-3 < -1$). **Non-causal**.

:::trap Replace the right variable in time-invariance checks
For $y[n] = x[3n]$, students often substitute $n - n_0$ for $3n$ in both branches and falsely conclude it is time-invariant. Use a temporary name $x_d[n] = x[n - n_0]$ for Branch 1 so you never lose track: $T\{x_d[n]\} = x_d[3n] = x[3n - n_0]$. Then for Branch 2, wrap $n - n_0$ in parentheses inside $y[n]$: $y[n - n_0] = x[3(n - n_0)] = x[3n - 3n_0]$.
:::

:::check Test $y[n] = x[n]\, x[n-1]$ for linearity, time-invariance, and causality.
- **Non-linear:** scaling $x[n]$ by $a$ multiplies the output by $a^2$, not $a$ (for $a = 2$ and constant $x[n] = 1$, $T\{2x\} = 4$ while $2T\{x\} = 2$).
- **Time-invariant:** Branch 1 gives $x[n-n_0]\, x[n-n_0-1]$, which equals Branch 2, $y[n-n_0] = x[n-n_0]\, x[n-n_0-1]$.
- **Causal:** depends only on the present sample $x[n]$ and past sample $x[n-1]$.
:::

{{pyq:M25Q1_5}}

## Impulse response and convolution

**The problem.** Knowing a system is both **linear and time-invariant (LTI)** gives you a major shortcut: you do not need to test it on every possible sound in the world. One tiny test pulse tells you everything it will ever do.

**The idea in plain words.** Clap your hands once in an empty hall and record the echo that dies out. That single echo is the hall's acoustic fingerprint. Any song or sentence played in that hall is just a stream of quiet and loud "claps" arriving one after another, so the output is the sum of delayed, scaled copies of that single echo.

**The mechanism.** The discrete-time "clap" is the **unit impulse** $\delta[n]$: equal to $1$ at $n = 0$, and $0$ everywhere else. Feed $\delta[n]$ into an LTI system, and whatever comes out is called its **impulse response**, $h[n]$:

$$h[n] = T\{\delta[n]\}.$$

Because any input sequence $x[n]$ is a linear combination of shifted impulses, $x[n] = \sum_k x[k]\, \delta[n - k]$, linearity and time-invariance immediately give the **convolution sum**:

$$y[n] = (x * h)[n] = \sum_{k=-\infty}^{\infty} x[k]\, h[n - k].$$

Every term multiplies the input sample at time $k$ by the filter weight $h[n - k]$ (how much an input from $n - k$ steps ago still contributes at time $n$). If $x$ has length $M$ and $h$ has length $K$, the full convolution $y$ has length $M + K - 1$.

**A worked example.** Take a tiny 3-tap smoothing filter $h = [0.25, 0.5, 0.25]$ (meaning $y[n] = 0.25\,x[n] + 0.5\,x[n-1] + 0.25\,x[n-2]$) and input $x = [1, 3, 2, 0]$.
- Expected output length: $M + K - 1 = 4 + 3 - 1 = 6$ samples ($n = 0$ through $5$).
- Compute each output sample (treating out-of-range indices as $0$):
  - $y[0] = x[0]h[0] = 1(0.25) = 0.25$
  - $y[1] = x[0]h[1] + x[1]h[0] = 1(0.5) + 3(0.25) = 1.25$
  - $y[2] = x[0]h[2] + x[1]h[1] + x[2]h[0] = 1(0.25) + 3(0.5) + 2(0.25) = 2.25$
  - $y[3] = x[1]h[2] + x[2]h[1] + x[3]h[0] = 3(0.25) + 2(0.5) + 0(0.25) = 1.75$
  - $y[4] = x[2]h[2] + x[3]h[1] = 2(0.25) + 0(0.5) = 0.5$
  - $y[5] = x[3]h[2] = 0(0.25) = 0.0$

Notice how the sharp jump $1 \to 3 \to 2 \to 0$ becomes the smoother hump $0.25 \to 1.25 \to 2.25 \to 1.75 \to 0.5 \to 0$. In [How people make and hear speech](learn-speech.html), your vocal tract acts as a filter like this on the buzz from your vocal folds. Later, in [CNNs for speech](learn-cnn.html), neural networks learn the numbers inside $h$ directly from data.

Verify in Python:

```python
import numpy as np

x = np.array([1, 3, 2, 0])
h = np.array([0.25, 0.5, 0.25])
print("y =", np.convolve(x, h))
```

Output:

```text
y = [0.25 1.25 2.25 1.75 0.5  0.  ]
```

:::check Compute the full convolution of $x = [2, 0, 1]$ with the difference filter $h = [1, -1]$.
Length is $3 + 2 - 1 = 4$:
- $y[0] = 2(1) = 2$
- $y[1] = 2(-1) + 0(1) = -2$
- $y[2] = 0(-1) + 1(1) = 1$
- $y[3] = 1(-1) = -1$

So $y = [2, -2, 1, -1]$. Notice $h = [1, -1]$ computes $x[n] - x[n-1]$, highlighting sudden jumps (the basis of pre-emphasis filtering in speech).
:::

## What gets asked

This summary covers six end-term papers and seven quiz papers. Only 1 of 50 marks in the two recent end terms (May 2025 and January 2026) and 0 of 160 marks in the four older end terms (2022 and 2023) come from this topic, alongside 15 marks across the seven quizzes. That is a small sample, so treat the table as a record of what appeared rather than a prediction.

| Question pattern | Where it appeared | Marks |
| --- | --- | --- |
| Testing linearity, time-invariance, and causality | January 2026 Quiz 1; May 2025 Quiz 1; September 2022 Quiz 1 | 3 each |
| Nyquist rate and avoiding aliasing | January 2026 Quiz 1 (1 mark and 2 marks); May 2025 Quiz 1; September 2022 Quiz 1 | 1 or 2 |
| Counting samples per frame | January 2026 end term | 1 |
| Basis functions and linear combination | September 2022 Quiz 1 | 1 |

## How to write the answer

**Testing discrete-time system properties (3 marks)**

1. **Name each property and state the test rule once** at the top if there are multiple sub-parts (superposition for linearity; $T\{x[n-n_0]\} \stackrel{?}{=} y[n-n_0]$ for time-invariance; no future index $k > n$ for causality).
2. **Test linearity explicitly:** write out $T\{ax_1[n] + bx_2[n]\}$ and compare it line by line with $aT\{x_1[n]\} + bT\{x_2[n]\}$. If it fails, add a one-line counterexample (such as zero input giving a non-zero output, or $a = 2, x = 1$).
3. **Test time-invariance in two labelled lines:** define $x_d[n] = x[n-n_0]$, write $y_1[n] = T\{x_d[n]\}$, then write $y[n-n_0]$ by replacing **every** $n$ with $(n-n_0)$. State whether the two expressions match.
4. **Test causality if asked:** list every time index of $x[\cdot]$ used to compute $y[n]$, note whether any index exceeds $n$, and conclude **causal** (also noting memoryless if it uses only $x[n]$) or **non-causal** / **anti-causal**.
5. **Box or bold the final verdict** for each sub-part so the grader sees it immediately.

**Nyquist minimum sampling rate (2 marks)**

1. **State the Nyquist-Shannon condition in symbols and words:** to avoid aliasing of a bandlimited signal with highest frequency $f_{\max}$, you must sample at $f_s \ge 2 f_{\max}$ (add one line explaining that spectral copies spaced by $f_s$ then stay separate and do not overlap).
2. **Identify** $f_{\max}$ from the question (for example, the low-pass filter cut-off frequency).
3. **Substitute and compute** $f_{s,\min} = 2 f_{\max}$ with the correct units (Hz or kHz).
4. **Optional one-line bonus precision:** mention that strict texts write $f_s > 2 f_{\max}$ to avoid sampling a sine at $f_{\max}$ purely on its zero crossings, and practical systems sample slightly faster for filter roll-off.

## Do not lose marks here

- **Forgetting ms-to-seconds conversion:** Wrong: $16{,}000 \times 25 = 400{,}000$ samples. Right: $25\text{ ms} = 0.025\text{ s}$, so $16{,}000 \times 0.025 = 400$ samples.
- **Swapping Nyquist rate and Nyquist frequency:** Wrong: "the Nyquist frequency is $2f_{\max}$." Right: the **Nyquist rate** is $2f_{\max}$ (minimum safe $f_s$ for a signal), while the **Nyquist frequency** is $f_s / 2$ (highest safe frequency for a given recorder).
- **Calling** $y[n] = mx[n] + c$ **linear when** $c \ne 0$: Wrong: "it is a straight line, so it is linear." Right: in signal processing it is **affine** and **non-linear**, because $x[n] = 0$ outputs $c \ne 0$.
- **Forgetting to shift standalone** $n$ **in time-invariance tests:** Wrong: for $y[n] = \cos(n)\,x[n]$, writing $y[n-n_0] = \cos(n)\,x[n-n_0]$. Right: replace every $n$, giving $y[n-n_0] = \cos(n-n_0)\,x[n-n_0] \ne \cos(n)\,x[n-n_0]$ (time-variant).
- **Confusing** $x[kn - n_0]$ **with** $x[k(n - n_0)]$: Wrong: saying $y[n] = x[3n]$ is time-invariant. Right: shifting input first gives $x[3n - n_0]$; shifting output second gives $x[3n - 3n_0]$ (time-variant).
- **Confusing sampling rate** $f_s$ **with signal frequency** $f$: Wrong: saying a $16\text{ kHz}$ recording contains a single $16\text{ kHz}$ tone. Right: $16\text{ kHz}$ means $16{,}000$ measurements per second, capturing signal frequencies below $8\text{ kHz}$.
- **Writing "non-linear" or "quadratic" for basis combinations:** Wrong: "any point is a quadratic combination of its basis functions." Right: always a **linear** combination $\sum c_i \mathbf{b}_i$.
- **Treating memoryless systems as non-causal:** Wrong: calling $y[n] = \lvert x[n] \rvert$ anti-causal because it uses no past inputs. Right: it uses no future inputs, so it is **causal** (and memoryless).

## Quick recap

- A pure sine wave is $x(t) = A\sin(2\pi f t + \phi)$ with amplitude $A$, frequency $f$, period $T = 1/f$, and phase $\phi$ (shifting time by $\frac{\phi}{2\pi}T$).
- Any vector in a space is a unique **linear combination** (scaled sum) of its basis vectors or functions.
- The DFT checks how strongly a signal correlates with complex sinusoids at bins $k = 0, \dots, N-1$, spaced by $f_s / N\text{ Hz}$; for real audio, $X[N-k]$ is the conjugate of $X[k]$.
- Sampling turns $x(t)$ into $x[n] = x(n/f_s)$; a frame lasting $T$ seconds holds $N = f_s T$ samples (convert ms to s first).
- To avoid **aliasing**, sample a bandlimited signal at $f_s \ge 2f_{\max}$ (strictly $> 2f_{\max}$ to avoid zero-crossing loss at $f_{\max}$); above $f_s/2$, frequency $f_0$ folds to $\lvert f_0 - k f_s \rvert$.
- Uniform $B$-bit quantisation gives $2^B$ levels, step size $\Delta = (x_{\max}-x_{\min})/2^B$, max rounding error $\Delta/2$, rough SNR $6.02B + 1.76\text{ dB}$, and bitrate $f_s B$ bits/s.
- Test systems by checking superposition (linearity), comparing $T\{x[n-n_0]\}$ with $y[n-n_0]$ (time-invariance), and verifying no future index $k > n$ appears (causality).
- An LTI system is fully described by its impulse response $h[n] = T\{\delta[n]\}$, and its output is the convolution $y[n] = \sum_k x[k]h[n-k]$ of length $M + K - 1$.

## Key terms

- **Waveform**: A graph or function showing how air pressure or signal voltage changes over time.
- **Amplitude**: The maximum height of a wave measured from zero to its peak.
- **Period**: The time taken for a repeating wave to complete one full cycle, equal to $1/f$.
- **Frequency**: The number of full wave cycles completed per second, measured in hertz (Hz).
- **Phase**: The starting angle offset of a wave at $t = 0$, measured in radians.
- **Basis**: A minimal set of linearly independent vectors or functions whose linear combinations reach every point in a space.
- **Linear combination**: A sum formed by multiplying each basis vector or function by a scalar constant and adding the results.
- **Discrete Fourier Transform (DFT)**: A sum that measures the magnitude and phase of $N$ equally spaced frequency bins inside an $N$-sample signal.
- **Sampling rate**: The number of discrete measurements taken per second from a continuous signal, written $f_s$.
- **Frame**: A short time slice of a discrete audio signal containing $N = f_s T$ samples.
- **Aliasing**: Distortion where frequencies above $f_s/2$ masquerade as lower frequencies after sampling because spectral copies overlap.
- **Nyquist rate**: Twice the highest frequency in a bandlimited signal ($2f_{\max}$), giving the minimum sampling rate to avoid aliasing.
- **Nyquist frequency**: Half the sampling rate ($f_s/2$), giving the highest frequency a fixed recorder can represent without aliasing.
- **Quantisation**: Rounding each sampled amplitude to the nearest value from a finite set of $2^B$ discrete levels.
- **Time-invariant system**: A system whose output shifts by the exact same amount whenever its input is shifted in time.
- **Causal system**: A system whose output at time $n$ depends only on present and past input samples, never future ones.
- **Impulse response**: The output produced by an LTI system when fed a single unit impulse $\delta[n]$.
- **Convolution**: Combining an input signal and a filter's impulse response by multiplying and summing shifted copies to produce the system output.

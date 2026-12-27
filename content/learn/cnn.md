After [neural networks](learn-nets.html), you can train a dense layer with ReLU and backpropagation to separate classes from a fixed vector of features. That breaks down on real speech: one second of $16\text{ kHz}$ audio holds $16{,}000$ numbers, and a plosive burst or formant glide can arrive at any moment inside an utterance. A dense layer wastes millions of weights trying to learn the exact same pattern separately at every timestamp. A **convolutional neural network (CNN)** solves this by sliding the same small detector across time, or across time and frequency together. Here you learn 1-D and 2-D convolution by hand, channels and weight sharing, padding, stride, and dilation, the output-length formula, receptive field growth, downsampling raw audio (including the wav2vec 2.0 front end), pooling, and equivariance.

:::pre Before you start
- Dot products and matrix-vector shapes: [Maths you need first](learn-foundations.html).
- Waveforms, sampling rate ($16\text{ kHz}$), and discrete convolution: [Sound as numbers](learn-signal.html).
- Spectrograms and mel filterbanks as 2-D grids of time and frequency: [Spectrograms and MFCCs](learn-features.html).
- Dense layers, ReLU, cross-entropy, and backpropagation: [Neural network basics](learn-nets.html).
:::

## Why dense layers fail on speech, and how 1-D convolution works

Imagine listening for a sharp click, like the burst of a `t` sound, inside a one-second recording at $16{,}000$ samples per second. If you wire all $16{,}000$ samples into a dense hidden layer of even $100$ neurons, that single layer needs $1{,}600{,}000$ weights. Worse, it has no notion that sample $500$ sits next to sample $501$, and a click detector learned at $t = 0.2\text{ s}$ cannot fire at $t = 0.7\text{ s}$ unless the network sees enough clicks at $0.7\text{ s}$ too.

A **1-D convolution** fixes both problems with one idea: build a tiny detector and slide it along the signal from left to right. Think of holding a small transparent ruler with numbers printed on it over a row of audio samples. At each position you multiply each sample under the ruler by the matching number on the ruler, add the products up, and write down one output number. Then you shift the ruler along and repeat.

The sliding list of learnable weights is called a **kernel** (or **filter**), written as $w = [w_0, w_1, \dots, w_{K-1}]$ with **kernel size** $K$. The input sequence is $x = [x_0, x_1, \dots, x_{I-1}]$ of length $I$, and $b$ is a single learnable **bias**. At output index $i$ (starting from $0$), the layer computes:

$$y[i] = b + \sum_{k=0}^{K-1} w_k \, x[i + k].$$

Each term $w_k \, x[i + k]$ checks how well the input sample at offset $k$ matches the pattern weight $w_k$. Summing them gives a single dot product measuring pattern similarity at position $i$, and adding $b$ lets the neuron shift its firing threshold up or down. Collecting $y[0], y[1], \dots$ produces a **feature map**, a new sequence showing where the kernel fired strongly.

:::note Convolution versus cross-correlation
In [Sound as numbers](learn-signal.html), mathematical convolution flips the kernel left-to-right before sliding: $x[i - k]$ instead of $x[i + k]$. Most deep learning libraries skip the flip and actually compute **cross-correlation** as written above. Because the weights $w_k$ are learned from data rather than fixed in advance, flipping the kernel would only reorder the learned weights into the reverse order. Both operations represent the exact same family of functions.
:::

Work one 1-D example by hand. Let the signal be $x = [2, 1, 0, 3, 5, 4, 2]$ ($I = 7$), the kernel be $w = [1, 0, -1]$ ($K = 3$), and the bias be $b = 0$. This kernel subtracts the right sample from the left sample, so it gives a large negative number when the signal jumps upward and a large positive number when it drops downward. Moving one sample at a time with no extra border values gives $7 - 3 + 1 = 5$ outputs:

- $y[0]$ covers $[2, 1, 0]$: $(1)(2) + (0)(1) + (-1)(0) = 2 + 0 + 0 = 2$.
- $y[1]$ covers $[1, 0, 3]$: $(1)(1) + (0)(0) + (-1)(3) = 1 + 0 - 3 = -2$.
- $y[2]$ covers $[0, 3, 5]$: $(1)(0) + (0)(3) + (-1)(5) = 0 + 0 - 5 = -5$.
- $y[3]$ covers $[3, 5, 4]$: $(1)(3) + (0)(5) + (-1)(4) = 3 + 0 - 4 = -1$.
- $y[4]$ covers $[5, 4, 2]$: $(1)(5) + (0)(4) + (-1)(2) = 5 + 0 - 2 = 3$.

So $y = [2, -2, -5, -1, 3]$. The strongest magnitude ($-5$) sits at $i = 2$, right over the sharp rise from $0$ to $5$. In Python, the same calculation takes four lines:

```python
x = [2, 1, 0, 3, 5, 4, 2]
w = [1, 0, -1]
y = [sum(x[i + k] * w[k] for k in range(len(w))) for i in range(len(x) - len(w) + 1)]
print(y)
```

Output:

```text
[2, -2, -5, -1, 3]
```

:::check Using $x = [1, 4, 4, 1, 0]$ and $w = [-1, 1]$ with $b = 0$, what is the output sequence $y$?
There are $5 - 2 + 1 = 4$ positions: $y[0] = (-1)(1) + (1)(4) = 3$, $y[1] = (-1)(4) + (1)(4) = 0$, $y[2] = (-1)(4) + (1)(1) = -3$, and $y[3] = (-1)(1) + (1)(0) = -1$. So $y = [3, 0, -3, -1]$. It peaks positively on the jump up and negatively on the drop down.
:::

## Moving to 2-D convolution on spectrograms

Raw waveforms are 1-D, but many speech systems first turn sound into a **spectrogram** (see [Spectrograms and MFCCs](learn-features.html)), a 2-D grid with frequency bins along rows and time frames along columns. A stop-consonant burst appears as a sharp vertical stripe across frequencies. A steady harmonic or formant sits as a horizontal band. A 1-D detector running only along time cannot spot whether energy rises at a specific frequency edge or slopes upward like a glide.

A **2-D convolution** slides a small rectangular stencil across both rows (height) and columns (width). Like a tiny stamp that checks every overlapping window of a grid, it multiplies the covered patch by the kernel entry by entry, sums all the products, and adds a single bias.

Let the 2-D input be $X$ of shape $(H \times W)$, the 2-D kernel be $W$ of shape $(K_h \times K_w)$, and the bias be $b$. At output row $r$ and column $c$:

$$Y[r, c] = b + \sum_{u=0}^{K_h - 1} \sum_{v=0}^{K_w - 1} W[u, v] \, X[r + u, c + v].$$

The inner sum walks across the $K_w$ columns of the patch; the outer sum walks down the $K_h$ rows. Together they flatten the local patch and the kernel into one dot product.

Take a tiny $4 \times 4$ spectrogram $X$ where energy jumps suddenly in the third column (like the onset of a sound):

$$X = \begin{bmatrix} 1 & 2 & 6 & 5 \\ 1 & 1 & 7 & 6 \\ 2 & 1 & 6 & 7 \\ 0 & 1 & 5 & 4 \end{bmatrix}, \qquad W = \begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}, \qquad b = 0.$$

Because $W$ puts $-1$ on the left column and $+1$ on the right column, it behaves as a **vertical-edge detector** (an onset detector on a time-by-frequency spectrogram). With $X$ of size $4 \times 4$ and $W$ of size $3 \times 3$, there are $4 - 3 + 1 = 2$ valid row starts and $2$ valid column starts, giving a $2 \times 2$ output map:

- $Y[0, 0]$ (rows $0..2$, cols $0..2$): $(-1)(1) + (1)(6) + (-1)(1) + (1)(7) + (-1)(2) + (1)(6) = (-1 - 1 - 2) + (6 + 7 + 6) = -4 + 19 = 15$.
- $Y[0, 1]$ (rows $0..2$, cols $1..3$): $(-1)(2) + (1)(5) + (-1)(1) + (1)(6) + (-1)(1) + (1)(7) = (-2 - 1 - 1) + (5 + 6 + 7) = -4 + 18 = 14$.
- $Y[1, 0]$ (rows $1..3$, cols $0..2$): $(-1)(1) + (1)(7) + (-1)(2) + (1)(6) + (-1)(0) + (1)(5) = (-1 - 2 - 0) + (7 + 6 + 5) = -3 + 18 = 15$.
- $Y[1, 1]$ (rows $1..3$, cols $1..3$): $(-1)(1) + (1)(6) + (-1)(1) + (1)(7) + (-1)(1) + (1)(4) = (-1 - 1 - 1) + (6 + 7 + 4) = -3 + 17 = 14$.

The output map is $\begin{bmatrix} 15 & 14 \\ 15 & 14 \end{bmatrix}$. Every window spans the jump from low energy (columns $0$ and $1$) to high energy (columns $2$ and $3$), so all four outputs light up strongly. The middle column of $W$ is all zeros, which drops out of the sum.

<figure><svg viewBox="0 0 700 285" role="img" aria-label="A 3 by 3 vertical-edge kernel multiplied element-wise with the top-left patch of a 4 by 4 spectrogram to give 15 in the 2 by 2 output map" font-family="inherit" font-size="16"><defs>  <marker id="cnn-arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">    <path d="M0 1 L10 5 L0 9 z" fill="#9691a5"/>  </marker></defs><text x="116" y="28" fill="#eeedf3" text-anchor="middle" font-weight="600">Input spectrogram (4 × 4)</text><text x="352" y="28" fill="#eeedf3" text-anchor="middle" font-weight="600">Kernel (3 × 3)</text><text x="580" y="28" fill="#eeedf3" text-anchor="middle" font-weight="600">Output map (2 × 2)</text><rect x="24" y="46" width="46" height="46" fill="#312b47" stroke="#c4b2ff" stroke-width="1.5"/><text x="47.0" y="75.0" fill="#eeedf3" text-anchor="middle">1</text><rect x="70" y="46" width="46" height="46" fill="#312b47" stroke="#c4b2ff" stroke-width="1.5"/><text x="93.0" y="75.0" fill="#eeedf3" text-anchor="middle">2</text><rect x="116" y="46" width="46" height="46" fill="#312b47" stroke="#c4b2ff" stroke-width="1.5"/><text x="139.0" y="75.0" fill="#eeedf3" text-anchor="middle">6</text><rect x="162" y="46" width="46" height="46" fill="#24222e" stroke="#4b475c" stroke-width="1"/><text x="185.0" y="75.0" fill="#bebaca" text-anchor="middle">5</text><rect x="24" y="92" width="46" height="46" fill="#312b47" stroke="#c4b2ff" stroke-width="1.5"/><text x="47.0" y="121.0" fill="#eeedf3" text-anchor="middle">1</text><rect x="70" y="92" width="46" height="46" fill="#312b47" stroke="#c4b2ff" stroke-width="1.5"/><text x="93.0" y="121.0" fill="#eeedf3" text-anchor="middle">1</text><rect x="116" y="92" width="46" height="46" fill="#312b47" stroke="#c4b2ff" stroke-width="1.5"/><text x="139.0" y="121.0" fill="#eeedf3" text-anchor="middle">7</text><rect x="162" y="92" width="46" height="46" fill="#24222e" stroke="#4b475c" stroke-width="1"/><text x="185.0" y="121.0" fill="#bebaca" text-anchor="middle">6</text><rect x="24" y="138" width="46" height="46" fill="#312b47" stroke="#c4b2ff" stroke-width="1.5"/><text x="47.0" y="167.0" fill="#eeedf3" text-anchor="middle">2</text><rect x="70" y="138" width="46" height="46" fill="#312b47" stroke="#c4b2ff" stroke-width="1.5"/><text x="93.0" y="167.0" fill="#eeedf3" text-anchor="middle">1</text><rect x="116" y="138" width="46" height="46" fill="#312b47" stroke="#c4b2ff" stroke-width="1.5"/><text x="139.0" y="167.0" fill="#eeedf3" text-anchor="middle">6</text><rect x="162" y="138" width="46" height="46" fill="#24222e" stroke="#4b475c" stroke-width="1"/><text x="185.0" y="167.0" fill="#bebaca" text-anchor="middle">7</text><rect x="24" y="184" width="46" height="46" fill="#24222e" stroke="#4b475c" stroke-width="1"/><text x="47.0" y="213.0" fill="#bebaca" text-anchor="middle">0</text><rect x="70" y="184" width="46" height="46" fill="#24222e" stroke="#4b475c" stroke-width="1"/><text x="93.0" y="213.0" fill="#bebaca" text-anchor="middle">1</text><rect x="116" y="184" width="46" height="46" fill="#24222e" stroke="#4b475c" stroke-width="1"/><text x="139.0" y="213.0" fill="#bebaca" text-anchor="middle">5</text><rect x="162" y="184" width="46" height="46" fill="#24222e" stroke="#4b475c" stroke-width="1"/><text x="185.0" y="213.0" fill="#bebaca" text-anchor="middle">4</text><rect x="24" y="46" width="138" height="138" fill="none" stroke="#c4b2ff" stroke-width="2.5" rx="2"/><text x="246" y="144" fill="#bebaca" text-anchor="middle" font-size="22">×</text><rect x="283" y="69" width="46" height="46" fill="#1f343b" stroke="#7fd6e0" stroke-width="1.5"/><text x="306.0" y="98.0" fill="#eeedf3" text-anchor="middle">-1</text><rect x="329" y="69" width="46" height="46" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5"/><text x="352.0" y="98.0" fill="#bebaca" text-anchor="middle">0</text><rect x="375" y="69" width="46" height="46" fill="#1f343b" stroke="#7fd6e0" stroke-width="1.5"/><text x="398.0" y="98.0" fill="#eeedf3" text-anchor="middle">+1</text><rect x="283" y="115" width="46" height="46" fill="#1f343b" stroke="#7fd6e0" stroke-width="1.5"/><text x="306.0" y="144.0" fill="#eeedf3" text-anchor="middle">-1</text><rect x="329" y="115" width="46" height="46" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5"/><text x="352.0" y="144.0" fill="#bebaca" text-anchor="middle">0</text><rect x="375" y="115" width="46" height="46" fill="#1f343b" stroke="#7fd6e0" stroke-width="1.5"/><text x="398.0" y="144.0" fill="#eeedf3" text-anchor="middle">+1</text><rect x="283" y="161" width="46" height="46" fill="#1f343b" stroke="#7fd6e0" stroke-width="1.5"/><text x="306.0" y="190.0" fill="#eeedf3" text-anchor="middle">-1</text><rect x="329" y="161" width="46" height="46" fill="#24222e" stroke="#7fd6e0" stroke-width="1.5"/><text x="352.0" y="190.0" fill="#bebaca" text-anchor="middle">0</text><rect x="375" y="161" width="46" height="46" fill="#1f343b" stroke="#7fd6e0" stroke-width="1.5"/><text x="398.0" y="190.0" fill="#eeedf3" text-anchor="middle">+1</text><rect x="283" y="69" width="138" height="138" fill="none" stroke="#7fd6e0" stroke-width="2" rx="2"/><line x1="442" y1="138" x2="508" y2="138" stroke="#9691a5" stroke-width="2" marker-end="url(#cnn-arr1)"/><text x="474" y="126" fill="#bebaca" text-anchor="middle" font-size="15">sum</text><rect x="530" y="88" width="50" height="50" fill="#312b47" stroke="#c4b2ff" stroke-width="2.5"/><text x="555.0" y="119.0" fill="#c4b2ff" text-anchor="middle" font-weight="700">15</text><rect x="580" y="88" width="50" height="50" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="605.0" y="119.0" fill="#bebaca" text-anchor="middle" font-weight="400">14</text><rect x="530" y="138" width="50" height="50" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="555.0" y="169.0" fill="#bebaca" text-anchor="middle" font-weight="400">15</text><rect x="580" y="138" width="50" height="50" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="605.0" y="169.0" fill="#bebaca" text-anchor="middle" font-weight="400">14</text><text x="350" y="264" fill="#bebaca" text-anchor="middle" font-size="15">(-1)(1) + (1)(6) + (-1)(1) + (1)(7) + (-1)(2) + (1)(6) = -4 + 19 = 15</text></svg><figcaption>One 2-D convolution step on a $4 \times 4$ spectrogram patch using a $3 \times 3$ vertical-edge kernel. Sliding one cell right and one cell down fills the remaining three entries of the $2 \times 2$ output map.</figcaption></figure>

:::check If the same $4 \times 4$ spectrogram $X$ is tested with a horizontal-edge kernel $W = \begin{bmatrix} 1 & 1 & 1 \\ 0 & 0 & 0 \\ -1 & -1 & -1 \end{bmatrix}$ and $b = 0$, what is the top-left output $Y[0, 0]$?
Row $0$ inside the patch is $[1, 2, 6]$ (sum $9$), row $1$ is multiplied by $0$, and row $2$ is $[2, 1, 6]$ (sum $9$). Subtracting gives $Y[0, 0] = 9 - 9 = 0$, because there is no vertical energy drop across the top three rows.
:::

## Channels, weight sharing, and parameter counts

One kernel only looks for one pattern, such as a rising onset. Real speech contains dozens of simultaneous clues: bursts, fricative hiss, formant slopes, and harmonic ridges. In addition, an input often arrives with multiple parallel tracks, called **channels**: for example, $3$ colour channels in an image (RGB), or log-mel energy stacked with its delta and delta-delta features in speech (see [Spectrograms and MFCCs](learn-features.html)). Inside a deeper network, every feature map produced by layer $l$ becomes one input channel for layer $l + 1$.

Think of input channels like a stack of aligned transparencies. Each output filter is a matching stack of tiny stencils, one per input channel, with a **single** scalar bias added after summing across all input channels and spatial positions. Running $C_{\text{out}}$ different filters in parallel yields $C_{\text{out}}$ output feature maps.

Let $C_{\text{in}}$ be the number of input channels and $C_{\text{out}}$ be the number of output channels (filters). Because every filter reuses the exact same weights at every position (**weight sharing**), the parameter count does **not** depend on the input length $I$ or height $H$ and width $W$:

- **1-D convolution** (kernel width $K$):
  $$\text{Parameters}_{1\text{D}} = C_{\text{out}} \cdot (C_{\text{in}} \cdot K + 1).$$
- **2-D convolution** (kernel shape $K_h \times K_w$):
  $$\text{Parameters}_{2\text{D}} = C_{\text{out}} \cdot (C_{\text{in}} \cdot K_h \cdot K_w + 1).$$

If biases are omitted, drop the $+1$ inside the parentheses. Weight sharing gives two huge benefits over a dense layer: dramatically fewer weights (less overfitting and memory) and **local connectivity** (each output neuron reads only a small neighbourhood).

Work both parameter-count comparisons by hand:

1. **1-D conv versus dense on a sequence.** Suppose an input has $100$ time frames and $C_{\text{in}} = 4$ channels ($400$ numbers total), and you want an output of $100$ frames and $C_{\text{out}} = 16$ channels ($1{,}600$ numbers total).
   - A 1-D conv layer with $K = 5$ (and padding $P = 2$ to keep length $100$) needs:
     $$16 \times (4 \times 5 + 1) = 16 \times 21 = 336 \text{ parameters.}$$
   - A dense layer mapping $400$ flattened inputs to $1{,}600$ flattened outputs needs:
     $$400 \times 1{,}600 + 1{,}600 = 641{,}600 \text{ parameters.}$$
   The dense layer uses over $1{,}900$ times more parameters to produce the same output shape.

2. **2-D conv on a 3-channel input.** Take $C_{\text{in}} = 3$ (say log-mel, delta, delta-delta), $C_{\text{out}} = 8$ filters, and $3 \times 3$ kernels:
   - Without biases: $8 \times (3 \times 3 \times 3) = 8 \times 27 = 216$ weights.
   - With one bias per output filter: $8 \times (27 + 1) = 8 \times 28 = 224$ parameters.

Notice that in 2-D convolution, each filter has $3 \times 3 \times 3 = 27$ weights spanning all $3$ input channels, **not** $3 \times 3 = 9$.

:::check A 1-D CNN layer takes $C_{\text{in}} = 8$ channels, uses kernel size $K = 3$, and outputs $C_{\text{out}} = 12$ channels with biases enabled. How many trainable parameters does it have?
Each of the $12$ filters reads all $8$ input channels over width $3$, plus $1$ bias: $8 \times 3 + 1 = 25$ parameters per filter. Total parameters: $12 \times 25 = 300$.
:::

## Padding, stride, and dilation

With a bare sliding kernel, three practical problems appear quickly. First, the output shrinks at every layer: a $3$-wide kernel turns length $9$ into $7$, then $5$, then $3$, and soon disappears. Edge samples also get read only once while middle samples get read three times. Second, sliding one sample at a time is too slow when you want to compress $16{,}000$ audio samples per second. Third, a small kernel only looks at immediately adjacent samples, so seeing across a longer vowel or pitch cycle requires either a huge kernel or many layers.

Three hyperparameters solve these three problems without adding extra weights:

- **Padding ($P$):** Extra border values (usually zeros) added to **each** side of an input axis. Adding $P = 1$ puts one zero on the left and one zero on the right, increasing a 1-D input's length by $2P = 2$. In 2-D, padding wraps all four borders (adding $2P$ to height and $2P$ to width). **Valid padding** means $P = 0$ (no zeros added). **Same padding** chooses $P$ so that, when stride is $1$ and dilation is $1$, the output keeps the same length as the input (for odd $K$, $P = (K - 1) / 2$).
- **Stride ($S$):** The step size the kernel jumps between consecutive placements. At $S = 1$, it slides by one cell; at $S = 2$, it skips every other starting position, cutting the output length roughly in half and downsampling the signal.
- **Dilation ($D$):** The spacing factor between adjacent kernel weights. At $D = 1$, kernel weights read neighbouring cells. At $D = 2$, the kernel inserts a gap of $D - 1 = 1$ skipped cell between every pair of weights. More generally, a kernel of size $K$ with dilation $D$ skips $D - 1$ cells between consecutive taps, giving an **effective kernel span** of:
  $$K_{\text{eff}} = D(K - 1) + 1.$$
  Notice why there is $(K - 1)$ instead of $K$: a kernel with $K$ weights has $K - 1$ gaps between them. Each gap stretches from length $1$ to length $D$, and adding $+1$ counts the final weight at the end. Dilation widens what the kernel sees **without** adding a single learnable parameter.

<figure><svg viewBox="0 0 700 426" role="img" aria-label="Four 1-D input rows comparing baseline, zero padding of 1, stride of 2, and dilation of 2 with kernel size 3" font-family="inherit" font-size="15"><defs>  <marker id="cnn-arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">    <path d="M0 1 L10 5 L0 9 z" fill="#c4b2ff"/>  </marker>  <marker id="cnn-arr2b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">    <path d="M0 1 L10 5 L0 9 z" fill="#7fd6e0"/>  </marker></defs><text x="14" y="46" fill="#eeedf3" font-weight="600" font-size="16">Baseline</text><text x="14" y="66" fill="#bebaca" font-size="15">P=0, S=1, D=1</text><rect x="614" y="34" width="72" height="32" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="650" y="55" fill="#7fd6e0" text-anchor="middle" font-weight="600">O = 7</text><rect x="186" y="32" width="38" height="34" rx="4" fill="#332c4d" stroke="#c4b2ff" stroke-width="2.2"/><text x="205.0" y="54" fill="#eeedf3" text-anchor="middle">0</text><rect x="228" y="32" width="38" height="34" rx="4" fill="#2d3545" stroke="#c4b2ff" stroke-width="2"/><text x="247.0" y="54" fill="#eeedf3" text-anchor="middle">1</text><rect x="270" y="32" width="38" height="34" rx="4" fill="#2d3545" stroke="#c4b2ff" stroke-width="2"/><text x="289.0" y="54" fill="#eeedf3" text-anchor="middle">2</text><rect x="312" y="32" width="38" height="34" rx="4" fill="#1f343b" stroke="#7fd6e0" stroke-width="2"/><text x="331.0" y="54" fill="#eeedf3" text-anchor="middle">3</text><rect x="354" y="32" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="373.0" y="54" fill="#bebaca" text-anchor="middle">4</text><rect x="396" y="32" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="415.0" y="54" fill="#bebaca" text-anchor="middle">5</text><rect x="438" y="32" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="457.0" y="54" fill="#bebaca" text-anchor="middle">6</text><rect x="480" y="32" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="499.0" y="54" fill="#bebaca" text-anchor="middle">7</text><rect x="522" y="32" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="541.0" y="54" fill="#bebaca" text-anchor="middle">8</text><path d="M190 28 v-6 H304 v6" fill="none" stroke="#c4b2ff" stroke-width="2"/><text x="247.0" y="17" fill="#c4b2ff" text-anchor="middle" font-size="15">pos 0</text><path d="M232 70 v6 H346 v-6" fill="none" stroke="#7fd6e0" stroke-width="2"/><text x="289.0" y="92" fill="#7fd6e0" text-anchor="middle" font-size="15">pos 1 (+1)</text><text x="14" y="146" fill="#eeedf3" font-weight="600" font-size="16">Padding</text><text x="14" y="166" fill="#bebaca" font-size="15">P=1, S=1, D=1</text><rect x="614" y="134" width="72" height="32" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="650" y="155" fill="#7fd6e0" text-anchor="middle" font-weight="600">O = 9</text><rect x="144" y="132" width="38" height="34" rx="4" fill="#332c4d" stroke="#c4b2ff" stroke-width="2.2" stroke-dasharray="4 3"/><text x="163.0" y="154" fill="#bebaca" text-anchor="middle">0</text><rect x="186" y="132" width="38" height="34" rx="4" fill="#2d3545" stroke="#c4b2ff" stroke-width="2"/><text x="205.0" y="154" fill="#eeedf3" text-anchor="middle">0</text><rect x="228" y="132" width="38" height="34" rx="4" fill="#2d3545" stroke="#c4b2ff" stroke-width="2"/><text x="247.0" y="154" fill="#eeedf3" text-anchor="middle">1</text><rect x="270" y="132" width="38" height="34" rx="4" fill="#1f343b" stroke="#7fd6e0" stroke-width="2"/><text x="289.0" y="154" fill="#eeedf3" text-anchor="middle">2</text><rect x="312" y="132" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="331.0" y="154" fill="#bebaca" text-anchor="middle">3</text><rect x="354" y="132" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="373.0" y="154" fill="#bebaca" text-anchor="middle">4</text><rect x="396" y="132" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="415.0" y="154" fill="#bebaca" text-anchor="middle">5</text><rect x="438" y="132" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="457.0" y="154" fill="#bebaca" text-anchor="middle">6</text><rect x="480" y="132" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="499.0" y="154" fill="#bebaca" text-anchor="middle">7</text><rect x="522" y="132" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="541.0" y="154" fill="#bebaca" text-anchor="middle">8</text><rect x="564" y="132" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2" stroke-dasharray="4 3"/><text x="583.0" y="154" fill="#bebaca" text-anchor="middle">0</text><path d="M148 128 v-6 H262 v6" fill="none" stroke="#c4b2ff" stroke-width="2"/><text x="205.0" y="117" fill="#c4b2ff" text-anchor="middle" font-size="15">pos 0</text><path d="M190 170 v6 H304 v-6" fill="none" stroke="#7fd6e0" stroke-width="2"/><text x="247.0" y="192" fill="#7fd6e0" text-anchor="middle" font-size="15">pos 1 (edge kept)</text><text x="14" y="246" fill="#eeedf3" font-weight="600" font-size="16">Stride</text><text x="14" y="266" fill="#bebaca" font-size="15">P=0, S=2, D=1</text><rect x="614" y="234" width="72" height="32" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="650" y="255" fill="#7fd6e0" text-anchor="middle" font-weight="600">O = 4</text><rect x="186" y="232" width="38" height="34" rx="4" fill="#332c4d" stroke="#c4b2ff" stroke-width="2.2"/><text x="205.0" y="254" fill="#eeedf3" text-anchor="middle">0</text><rect x="228" y="232" width="38" height="34" rx="4" fill="#332c4d" stroke="#c4b2ff" stroke-width="2.2"/><text x="247.0" y="254" fill="#eeedf3" text-anchor="middle">1</text><rect x="270" y="232" width="38" height="34" rx="4" fill="#2d3545" stroke="#c4b2ff" stroke-width="2"/><text x="289.0" y="254" fill="#eeedf3" text-anchor="middle">2</text><rect x="312" y="232" width="38" height="34" rx="4" fill="#1f343b" stroke="#7fd6e0" stroke-width="2"/><text x="331.0" y="254" fill="#eeedf3" text-anchor="middle">3</text><rect x="354" y="232" width="38" height="34" rx="4" fill="#1f343b" stroke="#7fd6e0" stroke-width="2"/><text x="373.0" y="254" fill="#eeedf3" text-anchor="middle">4</text><rect x="396" y="232" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="415.0" y="254" fill="#bebaca" text-anchor="middle">5</text><rect x="438" y="232" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="457.0" y="254" fill="#bebaca" text-anchor="middle">6</text><rect x="480" y="232" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="499.0" y="254" fill="#bebaca" text-anchor="middle">7</text><rect x="522" y="232" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="541.0" y="254" fill="#bebaca" text-anchor="middle">8</text><path d="M190 228 v-6 H304 v6" fill="none" stroke="#c4b2ff" stroke-width="2"/><text x="247.0" y="217" fill="#c4b2ff" text-anchor="middle" font-size="15">pos 0</text><path d="M274 270 v6 H388 v-6" fill="none" stroke="#7fd6e0" stroke-width="2"/><text x="331.0" y="292" fill="#7fd6e0" text-anchor="middle" font-size="15">pos 1 (jump 2)</text><text x="14" y="346" fill="#eeedf3" font-weight="600" font-size="16">Dilation</text><text x="14" y="366" fill="#bebaca" font-size="15">P=0, S=1, D=2</text><rect x="614" y="334" width="72" height="32" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="650" y="355" fill="#7fd6e0" text-anchor="middle" font-weight="600">O = 5</text><rect x="186" y="332" width="38" height="34" rx="4" fill="#332c4d" stroke="#c4b2ff" stroke-width="2.2"/><text x="205.0" y="354" fill="#eeedf3" text-anchor="middle">0</text><rect x="228" y="332" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="247.0" y="354" fill="#bebaca" text-anchor="middle">1</text><rect x="270" y="332" width="38" height="34" rx="4" fill="#332c4d" stroke="#c4b2ff" stroke-width="2.2"/><text x="289.0" y="354" fill="#eeedf3" text-anchor="middle">2</text><rect x="312" y="332" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="331.0" y="354" fill="#bebaca" text-anchor="middle">3</text><rect x="354" y="332" width="38" height="34" rx="4" fill="#332c4d" stroke="#c4b2ff" stroke-width="2.2"/><text x="373.0" y="354" fill="#eeedf3" text-anchor="middle">4</text><rect x="396" y="332" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="415.0" y="354" fill="#bebaca" text-anchor="middle">5</text><rect x="438" y="332" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="457.0" y="354" fill="#bebaca" text-anchor="middle">6</text><rect x="480" y="332" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="499.0" y="354" fill="#bebaca" text-anchor="middle">7</text><rect x="522" y="332" width="38" height="34" rx="4" fill="#24222e" stroke="#4b475c" stroke-width="1.2"/><text x="541.0" y="354" fill="#bebaca" text-anchor="middle">8</text><line x1="289.0" y1="390" x2="205.0" y2="368" stroke="#c4b2ff" stroke-width="2"/><line x1="289.0" y1="390" x2="289.0" y2="368" stroke="#c4b2ff" stroke-width="2"/><line x1="289.0" y1="390" x2="373.0" y2="368" stroke="#c4b2ff" stroke-width="2"/><circle cx="289.0" cy="390" r="5" fill="#c4b2ff"/><text x="301.0" y="412" fill="#c4b2ff" text-anchor="middle" font-size="15">pos 0 samples 0, 2, 4 (skips 1 &amp; 3)</text><path d="M190 328 v-6 H388 v6" fill="none" stroke="#7fd6e0" stroke-width="2"/><text x="289.0" y="317" fill="#7fd6e0" text-anchor="middle" font-size="15">effective span = 5</text></svg><figcaption>Four ways a 1-D kernel of size $K = 3$ reads a length-9 input (indices $0$ through $8$). Dashed boxes show zero padding added at both borders. With dilation $D = 2$, the 3 weights keep the same parameter count yet span 5 positions by skipping indices $1$ and $3$.</figcaption></figure>

To see dilation numerically, take $x = [1, 3, 2, 0, 4, 2, 1, 5, 3]$ ($I = 9$) and kernel $w = [1, 0, -1]$ ($K = 3$) with $D = 2$, $S = 1$, $P = 0$:

- Output $i = 0$ samples indices $[0, 2, 4]$: values $[1, 2, 4] \implies (1)(1) + (0)(2) + (-1)(4) = -3$.
- Output $i = 1$ samples indices $[1, 3, 5]$: values $[3, 0, 2] \implies (1)(3) + (0)(0) + (-1)(2) = 1$.
- Output $i = 4$ (the last valid position) samples indices $[4, 6, 8]$: values $[4, 1, 3] \implies (1)(4) + (0)(1) + (-1)(3) = 1$.

Notice index $i = 4$ lands its rightmost tap at $4 + 2(2) = 8$, the very end of the array, leaving $5$ outputs in total.

| Setting | $P$ | $S$ | $D$ | Effective span $K_{\text{eff}}$ | Output length $O$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline | $0$ | $1$ | $1$ | $3$ | $7$ |
| Same padding | $1$ | $1$ | $1$ | $3$ | $9$ |
| Stride $2$ | $0$ | $2$ | $1$ | $3$ | $4$ |
| Dilation $2$ | $0$ | $1$ | $2$ | $5$ | $5$ |

:::check A 1-D kernel has size $K = 4$ and dilation $D = 2$. How many cells are skipped between adjacent weights, and what is the effective span $K_{\text{eff}}$?
Between adjacent weights, $D - 1 = 1$ cell is skipped. There are $K - 1 = 3$ gaps, so $K_{\text{eff}} = 2(4 - 1) + 1 = 7$. On an input of length $I = 10$ with $P = 0, S = 1$, it produces $10 - 7 + 1 = 4$ outputs (covering starting indices $0, 1, 2, 3$).
:::

{{pyq:D23F_6}}

## Computing output length without guessing

When you stack convolutional layers on paper or in code, guessing the output size as $I / S$ causes off-by-one bugs and crashed tensor shapes. A filter never hangs past the edge of the padded input: any partial window at the right end is dropped.

Derive the exact formula in four short steps:

1. Start with an input of length $I$ and add padding $P$ on **both** ends. Total padded length is $I + 2P$.
2. Measure how wide the kernel reaches from its leftmost weight to its rightmost weight. That effective span is $K_{\text{eff}} = D(K - 1) + 1$.
3. Subtract to find how much slack remains for the kernel's left edge to slide without spilling off the right end:
   $$(I + 2P) - K_{\text{eff}} = I + 2P - D(K - 1) - 1.$$
4. Count how many **full** jumps of size $S$ fit inside that slack (taking the floor $\lfloor \cdot \rfloor$ because partial jumps are discarded), then add $+1$ to count the very first placement at index $0$:

$$O = \left\lfloor \frac{I + 2P - D(K - 1) - 1}{S} \right\rfloor + 1.$$

When dilation is $D = 1$, the term $D(K - 1) + 1$ collapses straight back to $K$, giving the standard formula:

$$O = \left\lfloor \frac{I + 2P - K}{S} \right\rfloor + 1.$$

For a 2-D image or spectrogram, apply the exact same formula independently to height ($H_{\text{in}} \to H_{\text{out}}$) and width ($W_{\text{in}} \to W_{\text{out}}$).

Work two examples by hand:

1. **Two successive 2-D layers.** Take an $11 \times 11$ input and apply two $3 \times 3$ convolutions with $P = 1$, $S = 2$, $D = 1$:
   - **Layer 1:** $O_1 = \left\lfloor \frac{11 + 2(1) - 3}{2} \right\rfloor + 1 = \left\lfloor \frac{10}{2} \right\rfloor + 1 = 5 + 1 = 6$, so the map is $6 \times 6$.
   - **Layer 2:** $O_2 = \left\lfloor \frac{6 + 2(1) - 3}{2} \right\rfloor + 1 = \left\lfloor \frac{5}{2} \right\rfloor + 1 = \lfloor 2.5 \rfloor + 1 = 2 + 1 = 3$, giving $3 \times 3$.
   Do not round $2.5$ up to $3$ inside the floor; $\lfloor 2.5 \rfloor = 2$, so the final side length is $3$, not $4$.

2. **One dilated strided 1-D layer.** Take $I = 14$, $K = 3$, $P = 1$, $S = 2$, $D = 2$:
   - Effective span: $K_{\text{eff}} = 2(3 - 1) + 1 = 5$.
   - Padded length: $14 + 2(1) = 16$.
   - Output length: $O = \left\lfloor \frac{16 - 5}{2} \right\rfloor + 1 = \lfloor 5.5 \rfloor + 1 = 5 + 1 = 6$.

Check the formula against actually counting valid start positions in Python:

```python
def conv_out(I, K, S=1, P=0, D=1):
    keff = D * (K - 1) + 1
    return (I + 2 * P - keff) // S + 1

def check_starts(I, K, S=1, P=0, D=1):
    keff = D * (K - 1) + 1
    return len([i for i in range(0, I + 2 * P - keff + 1, S)])

for cfg in [(14, 3, 2, 1, 2), (15, 3, 2, 1, 2), (320, 8, 4, 0, 1)]:
    print(cfg, conv_out(*cfg), check_starts(*cfg))
```

Output:

```text
(14, 3, 2, 1, 2) 6 6
(15, 3, 2, 1, 2) 7 7
(320, 8, 4, 0, 1) 79 79
```

:::check You feed a length-15 signal into a 1-D convolution with $K = 3$, $P = 1$, $S = 2$, and $D = 2$. What is the output length $O$, and which padded indices does the last output sample?
Padded length is $15 + 2(1) = 17$ (indices $0$ through $16$), and $K_{\text{eff}} = 2(3 - 1) + 1 = 5$. The formula gives $O = \lfloor (17 - 5) / 2 \rfloor + 1 = \lfloor 6.0 \rfloor + 1 = 7$. The 7th output starts at index $6 \times 2 = 12$ and taps padded indices $[12, 14, 16]$, ending exactly on the final padded cell.
:::

{{pyq:M25_9}}

## Stacking layers: receptive field and small versus large kernels

A single $3 \times 3$ kernel looks at just $3$ samples wide. At $16\text{ kHz}$, $3$ samples last less than $0.2\text{ ms}$, far too brief to capture even one vocal-fold pulse or a vowel formant transition. Deep CNNs solve this by stacking layers: a neuron in layer $2$ looks at three neurons in layer $1$, and each of those already looked at three input samples.

The **receptive field** ($RF_l$) of a layer $l$ is the size of the region in the **original input** that can influence one output neuron of layer $l$. To track how fast it grows when layers have strides, you also track the **jump** ($j_l$, or cumulative stride): the spacing in original input samples between two adjacent neurons in layer $l$.

Start at the raw input, where each sample sees only itself and sits $1$ sample from its neighbour:

$$RF_0 = 1, \qquad j_0 = 1.$$

After layer $l$ with kernel size $k_l$, stride $s_l$, and dilation $d_l$ (effective span $k_{\text{eff}, l} = d_l(k_l - 1) + 1$):

$$RF_l = RF_{l-1} + (k_{\text{eff}, l} - 1) \cdot j_{l-1}, \qquad j_l = j_{l-1} \cdot s_l.$$

When $d_l = 1$, this simplifies to $RF_l = RF_{l-1} + (k_l - 1) \cdot j_{l-1}$.

Notice two crucial details. First, you multiply $(k_{\text{eff}, l} - 1)$ by the **previous** layer's jump $j_{l-1}$, not $j_l$: stepping one neuron over inside layer $l - 1$ moves by $j_{l-1}$ steps in the original input. Second, zero padding $P$ does **not** change the receptive field formula. Padding keeps the feature map from shrinking, but it never widens how many input cells a neuron's stencil spans.

<figure><svg viewBox="0 0 700 320" role="img" aria-label="Receptive field tree for three stacked 1-D convolution layers with kernel size 3 and stride 1, growing from 1 to 3 to 5 to 7 inputs" font-family="inherit" font-size="15"><line x1="394" y1="46" x2="342" y2="122" stroke="#c4b2ff" stroke-width="2.2" stroke-opacity="0.9"/><line x1="394" y1="46" x2="394" y2="122" stroke="#c4b2ff" stroke-width="2.2" stroke-opacity="0.9"/><line x1="394" y1="46" x2="446" y2="122" stroke="#c4b2ff" stroke-width="2.2" stroke-opacity="0.9"/><line x1="342" y1="122" x2="290" y2="198" stroke="#7fd6e0" stroke-width="1.8" stroke-opacity="0.9"/><line x1="342" y1="122" x2="342" y2="198" stroke="#7fd6e0" stroke-width="1.8" stroke-opacity="0.9"/><line x1="342" y1="122" x2="394" y2="198" stroke="#7fd6e0" stroke-width="1.8" stroke-opacity="0.9"/><line x1="394" y1="122" x2="342" y2="198" stroke="#7fd6e0" stroke-width="1.8" stroke-opacity="0.9"/><line x1="394" y1="122" x2="394" y2="198" stroke="#7fd6e0" stroke-width="1.8" stroke-opacity="0.9"/><line x1="394" y1="122" x2="446" y2="198" stroke="#7fd6e0" stroke-width="1.8" stroke-opacity="0.9"/><line x1="446" y1="122" x2="394" y2="198" stroke="#7fd6e0" stroke-width="1.8" stroke-opacity="0.9"/><line x1="446" y1="122" x2="446" y2="198" stroke="#7fd6e0" stroke-width="1.8" stroke-opacity="0.9"/><line x1="446" y1="122" x2="498" y2="198" stroke="#7fd6e0" stroke-width="1.8" stroke-opacity="0.9"/><line x1="290" y1="198" x2="238" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="290" y1="198" x2="290" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="290" y1="198" x2="342" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="342" y1="198" x2="290" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="342" y1="198" x2="342" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="342" y1="198" x2="394" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="394" y1="198" x2="342" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="394" y1="198" x2="394" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="394" y1="198" x2="446" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="446" y1="198" x2="394" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="446" y1="198" x2="446" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="446" y1="198" x2="498" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="498" y1="198" x2="446" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="498" y1="198" x2="498" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><line x1="498" y1="198" x2="550" y2="274" stroke="#9691a5" stroke-width="1.8" stroke-opacity="0.75"/><text x="16" y="51" fill="#eeedf3" font-weight="600">Layer 3 (output)</text><text x="684" y="51" fill="#c4b2ff" text-anchor="end" font-weight="600">RF = 7</text><circle cx="186" cy="46" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="238" cy="46" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="290" cy="46" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="342" cy="46" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="394" cy="46" r="12" fill="#c4b2ff" stroke="#c4b2ff" stroke-width="2"/><circle cx="446" cy="46" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="498" cy="46" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="550" cy="46" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="602" cy="46" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><text x="16" y="127" fill="#eeedf3" font-weight="600">Layer 2</text><text x="684" y="127" fill="#bebaca" text-anchor="end" font-weight="600">RF = 5</text><circle cx="186" cy="122" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="238" cy="122" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="290" cy="122" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="342" cy="122" r="10" fill="#312b47" stroke="#c4b2ff" stroke-width="2"/><circle cx="394" cy="122" r="10" fill="#312b47" stroke="#c4b2ff" stroke-width="2"/><circle cx="446" cy="122" r="10" fill="#312b47" stroke="#c4b2ff" stroke-width="2"/><circle cx="498" cy="122" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="550" cy="122" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="602" cy="122" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><text x="16" y="203" fill="#eeedf3" font-weight="600">Layer 1</text><text x="684" y="203" fill="#bebaca" text-anchor="end" font-weight="600">RF = 3</text><circle cx="186" cy="198" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="238" cy="198" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="290" cy="198" r="10" fill="#312b47" stroke="#c4b2ff" stroke-width="2"/><circle cx="342" cy="198" r="10" fill="#312b47" stroke="#c4b2ff" stroke-width="2"/><circle cx="394" cy="198" r="10" fill="#312b47" stroke="#c4b2ff" stroke-width="2"/><circle cx="446" cy="198" r="10" fill="#312b47" stroke="#c4b2ff" stroke-width="2"/><circle cx="498" cy="198" r="10" fill="#312b47" stroke="#c4b2ff" stroke-width="2"/><circle cx="550" cy="198" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="602" cy="198" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><text x="16" y="279" fill="#eeedf3" font-weight="600">Input</text><text x="684" y="279" fill="#7fd6e0" text-anchor="end" font-weight="600">RF = 1</text><circle cx="186" cy="274" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><circle cx="238" cy="274" r="11" fill="#7fd6e0" stroke="#7fd6e0" stroke-width="2"/><circle cx="290" cy="274" r="11" fill="#7fd6e0" stroke="#7fd6e0" stroke-width="2"/><circle cx="342" cy="274" r="11" fill="#7fd6e0" stroke="#7fd6e0" stroke-width="2"/><circle cx="394" cy="274" r="11" fill="#7fd6e0" stroke="#7fd6e0" stroke-width="2"/><circle cx="446" cy="274" r="11" fill="#7fd6e0" stroke="#7fd6e0" stroke-width="2"/><circle cx="498" cy="274" r="11" fill="#7fd6e0" stroke="#7fd6e0" stroke-width="2"/><circle cx="550" cy="274" r="11" fill="#7fd6e0" stroke="#7fd6e0" stroke-width="2"/><circle cx="602" cy="274" r="9" fill="#24222e" stroke="#4b475c" stroke-width="2"/><path d="M228 294 v8 H560 v-8" fill="none" stroke="#7fd6e0" stroke-width="2"/><text x="394.0" y="316" fill="#7fd6e0" text-anchor="middle" font-size="15">7 input samples influence 1 Layer-3 neuron (+2 per extra K=3 layer)</text></svg><figcaption>Overlapping stride-1 layers of kernel size $K = 3$ expand the receptive field by $K - 1 = 2$ at each step, not by $3$. Every adjacent Layer-2 window shares two Layer-1 neurons with its neighbour.</figcaption></figure>

Now compare **stacking small kernels** against **one large kernel**. Suppose you want a $9 \times 9$ receptive field with stride $1$ everywhere:

- **Four stacked $3 \times 3$ layers:** $RF_1 = 3$, $RF_2 = 5$, $RF_3 = 7$, $RF_4 = 9$.
- **One single $9 \times 9$ layer:** $RF_1 = 1 + (9 - 1)(1) = 9$.

Both span $9 \times 9$ inputs. Almost all CNN architectures stack the smaller kernels (the **VGG rule**) for two reasons:

1. **Far fewer parameters (and operations).** Assuming $C$ input and $C$ output channels per layer (ignoring biases):
   - Four $3 \times 3$ layers: $4 \times (3^2 C^2) = 36 C^2$ weights.
   - One $9 \times 9$ layer: $9^2 C^2 = 81 C^2$ weights.
   Stacking saves $(81 - 36) / 81 \approx 55.6\%$ of the weights, which cuts compute and reduces overfitting on small datasets.
2. **More non-linearity.** Four layers put **four** activation functions (such as ReLU) between input and output instead of just **one**. That lets the stack build richer, hierarchical features ($3 \times 3 \to 5 \times 5 \to 7 \times 7 \to 9 \times 9$), whereas a single large layer takes only one linear dot product over the whole patch.

On **local versus global context**: viewed as single layers, a $3 \times 3$ kernel focuses on local details (fine edges, brief transients) while a larger kernel sees broader global context in one step. When stacked to match the same receptive field, the stack sees the exact same final width while building that view gradually from local to global.

Now trace a **strided and dilated** 1-D stack of length $I = 24$:

| Layer | $(K, S, P, D)$ | $K_{\text{eff}}$ | Length out | $j_{l-1}$ | $RF_l$ | $j_l$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Layer 1 | $(3, 2, 1, 1)$ | $3$ | $12$ | $1$ | $1 + (3-1)(1) = 3$ | $1 \times 2 = 2$ |
| Layer 2 | $(3, 2, 1, 1)$ | $3$ | $6$ | $2$ | $3 + (3-1)(2) = 7$ | $2 \times 2 = 4$ |
| Layer 3 | $(3, 1, 0, 2)$ | $5$ | $2$ | $4$ | $7 + (5-1)(4) = 23$ | $4 \times 1 = 4$ |

In just three small layers of size $K = 3$, each final output has a receptive field $23$ samples wide, almost the whole $24$-sample input (near the left edge a few of those positions are padding zeros).

Try this exact 3-layer stack in the explorer below, then swap the layers for `3, 1, 0, 1; 3, 1, 0, 1; 3, 1, 0, 1` and compare its output length and receptive field with a single `7, 1, 0, 1`.

{{widget:conv}}

:::check A 1-D CNN stacks three layers with $P = 0$: Layer 1 has $(K=3, S=1, D=1)$, Layer 2 has $(K=3, S=2, D=1)$, and Layer 3 has $(K=3, S=1, D=2)$. What are $RF_3$ and $j_3$?
Start with $RF_0 = 1, j_0 = 1$. Layer 1 ($K_{\text{eff}} = 3$): $RF_1 = 1 + (3 - 1)(1) = 3$, $j_1 = 1$. Layer 2 ($K_{\text{eff}} = 3$): $RF_2 = 3 + (3 - 1)(1) = 5$, $j_2 = 2$. Layer 3 ($K_{\text{eff}} = 2(3 - 1) + 1 = 5$): $RF_3 = 5 + (5 - 1)(2) = 13$, $j_3 = 2 \times 1 = 2$.
:::

{{pyq:M25_11}}

## Compressing raw audio: total stride and the wav2vec 2.0 front end

At a standard speech sampling rate of $f_s = 16\text{ kHz}$, one second of raw audio contains $16{,}000$ numbers. A $10$-second clip has $160{,}000$ time steps. If you feed $160{,}000$ steps directly into a Transformer (which you meet later), self-attention compares every pair of steps: $160{,}000^2 = 2.56 \times 10^{10}$ pairs for a single short clip.

Instead, modern speech encoders put a **stack of strided 1-D CNN layers** in front. Each layer steps over the *already-shortened* output of the previous layer, turning high-frequency waveform samples into a compact sequence of frame vectors.

Because each layer shrinks the previous layer's output, the strides **multiply**, not add. Across $L$ layers with strides $s_1, s_2, \dots, s_L$, the **total downsampling factor** (or **total stride**) is:

$$D = \prod_{l=1}^{L} s_l = s_1 \times s_2 \times \dots \times s_L.$$

Each output step represents a hop of $D$ raw input samples, which corresponds to a frame spacing of $D / f_s$ seconds and a frame rate of roughly $f_s / D$ frames per second.

For example, take three layers with strides $(2, 5, 4)$ on $16\text{ kHz}$ audio:
- Total stride: $D = 2 \times 5 \times 4 = 40$.
- Frame hop: $40 / 16{,}000 = 0.0025\text{ s} = 2.5\text{ ms}$.
- Approximate frame rate: $16{,}000 / 40 = 400$ frames per second.

And for a single strided layer taking $I = 320$ samples with $K = 8$, $S = 4$, and $P = 0$:

$$O = \left\lfloor \frac{320 + 2(0) - 8}{4} \right\rfloor + 1 = \left\lfloor \frac{312}{4} \right\rfloor + 1 = 78 + 1 = 79.$$

Note that $320 / 4 = 80$ is off by one because the 80th window would start at index $316$ and need index $323$, spilling past the end of the clip (which stops at index $319$).

{{pyq:J26Q2_7}}

A famous real-world design is the **wav2vec 2.0** convolutional feature encoder. It takes raw $16\text{ kHz}$ audio and runs **7** 1-D convolution layers with zero padding ($P = 0, D = 1$), kernels $(10, 3, 3, 3, 3, 2, 2)$, and strides $(5, 2, 2, 2, 2, 2, 2)$. Trace one exact second ($I = 16{,}000$ samples) through every single layer:

| Layer | $(K, S)$ | Input length | Output length $\lfloor(I - K)/S\rfloor + 1$ | $RF$ (samples / ms) | Jump $j$ (samples / ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| L1 | $(10, 5)$ | $16{,}000$ | $3{,}199$ | $10$ ($0.62\text{ ms}$) | $5$ ($0.31\text{ ms}$) |
| L2 | $(3, 2)$ | $3{,}199$ | $1{,}599$ | $20$ ($1.25\text{ ms}$) | $10$ ($0.62\text{ ms}$) |
| L3 | $(3, 2)$ | $1{,}599$ | $799$ | $40$ ($2.50\text{ ms}$) | $20$ ($1.25\text{ ms}$) |
| L4 | $(3, 2)$ | $799$ | $399$ | $80$ ($5.00\text{ ms}$) | $40$ ($2.50\text{ ms}$) |
| L5 | $(3, 2)$ | $399$ | $199$ | $160$ ($10.00\text{ ms}$) | $80$ ($5.00\text{ ms}$) |
| L6 | $(2, 2)$ | $199$ | $99$ | $240$ ($15.00\text{ ms}$) | $160$ ($10.00\text{ ms}$) |
| L7 | $(2, 2)$ | $99$ | $49$ | $400$ ($25.00\text{ ms}$) | $320$ ($20.00\text{ ms}$) |

Look at those last two numbers:
- Total stride: $D = 5 \times 2^6 = 320$ samples = **$20\text{ ms}$ hop**, giving approximately $16{,}000 / 320 = 50$ frames per second.
- Final receptive field: $400$ samples = **$25\text{ ms}$ window**, matching the classic speech frame width from [Spectrograms and MFCCs](learn-features.html).
- A $1$-second ($16{,}000$-sample) clip produces $49$ frames instead of $50$ because window $49$ (index $48$) covers samples $15{,}360$ to $15{,}759$ and fits inside $16{,}000$, whereas window $50$ (index $49$) would start at $49 \times 320 = 15{,}680$ and need $400$ samples ending at $16{,}079$, spilling $80$ samples past the end. On a $10$-second clip ($160{,}000$ samples), it emits $499$ frames: $499^2 = 249{,}001$ attention pairs instead of $2.56 \times 10^{10}$, a reduction of over **$100{,}000$ times**.

<figure><svg viewBox="0 0 700 245" role="img" aria-label="Seven strided 1-D convolution layers compressing 16,000 raw audio samples per second into 49 frames with 20 ms stride and 25 ms receptive field" font-family="inherit" font-size="15"><defs>  <marker id="cnn-arr4" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">    <path d="M0 1 L10 5 L0 9 z" fill="#9691a5"/>  </marker></defs><text x="350" y="24" fill="#eeedf3" text-anchor="middle" font-weight="600" font-size="16">wav2vec 2.0 convolutional front end (1 s of 16 kHz audio, P = 0)</text><rect x="15.0" y="90.0" width="62" height="56" rx="6" fill="#1f343b" stroke="#7fd6e0" stroke-width="1.8"/><text x="46" y="114" fill="#eeedf3" text-anchor="middle" font-weight="600" font-size="15">Raw</text><text x="46" y="133" fill="#bebaca" text-anchor="middle" font-size="15">1 ch</text><text x="46" y="182" fill="#7fd6e0" text-anchor="middle" font-weight="600" font-size="15">16,000</text><line x1="79.0" y1="118" x2="97.0" y2="118" stroke="#9691a5" stroke-width="1.8" marker-end="url(#cnn-arr4)"/><rect x="101.0" y="80.0" width="62" height="76" rx="6" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/><text x="132" y="114" fill="#eeedf3" text-anchor="middle" font-weight="600" font-size="15">L1</text><text x="132" y="133" fill="#bebaca" text-anchor="middle" font-size="15">K10 S5</text><text x="132" y="182" fill="#c4b2ff" text-anchor="middle" font-weight="600" font-size="15">3,199</text><line x1="165.0" y1="118" x2="183.0" y2="118" stroke="#9691a5" stroke-width="1.8" marker-end="url(#cnn-arr4)"/><rect x="187.0" y="80.0" width="62" height="76" rx="6" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/><text x="218" y="114" fill="#eeedf3" text-anchor="middle" font-weight="600" font-size="15">L2</text><text x="218" y="133" fill="#bebaca" text-anchor="middle" font-size="15">K3 S2</text><text x="218" y="182" fill="#c4b2ff" text-anchor="middle" font-weight="600" font-size="15">1,599</text><line x1="251.0" y1="118" x2="269.0" y2="118" stroke="#9691a5" stroke-width="1.8" marker-end="url(#cnn-arr4)"/><rect x="273.0" y="80.0" width="62" height="76" rx="6" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/><text x="304" y="114" fill="#eeedf3" text-anchor="middle" font-weight="600" font-size="15">L3</text><text x="304" y="133" fill="#bebaca" text-anchor="middle" font-size="15">K3 S2</text><text x="304" y="182" fill="#c4b2ff" text-anchor="middle" font-weight="600" font-size="15">799</text><line x1="337.0" y1="118" x2="355.0" y2="118" stroke="#9691a5" stroke-width="1.8" marker-end="url(#cnn-arr4)"/><rect x="359.0" y="80.0" width="62" height="76" rx="6" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/><text x="390" y="114" fill="#eeedf3" text-anchor="middle" font-weight="600" font-size="15">L4</text><text x="390" y="133" fill="#bebaca" text-anchor="middle" font-size="15">K3 S2</text><text x="390" y="182" fill="#c4b2ff" text-anchor="middle" font-weight="600" font-size="15">399</text><line x1="423.0" y1="118" x2="441.0" y2="118" stroke="#9691a5" stroke-width="1.8" marker-end="url(#cnn-arr4)"/><rect x="445.0" y="80.0" width="62" height="76" rx="6" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/><text x="476" y="114" fill="#eeedf3" text-anchor="middle" font-weight="600" font-size="15">L5</text><text x="476" y="133" fill="#bebaca" text-anchor="middle" font-size="15">K3 S2</text><text x="476" y="182" fill="#c4b2ff" text-anchor="middle" font-weight="600" font-size="15">199</text><line x1="509.0" y1="118" x2="527.0" y2="118" stroke="#9691a5" stroke-width="1.8" marker-end="url(#cnn-arr4)"/><rect x="531.0" y="80.0" width="62" height="76" rx="6" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/><text x="562" y="114" fill="#eeedf3" text-anchor="middle" font-weight="600" font-size="15">L6</text><text x="562" y="133" fill="#bebaca" text-anchor="middle" font-size="15">K2 S2</text><text x="562" y="182" fill="#c4b2ff" text-anchor="middle" font-weight="600" font-size="15">99</text><line x1="595.0" y1="118" x2="615.0" y2="118" stroke="#9691a5" stroke-width="1.8" marker-end="url(#cnn-arr4)"/><rect x="619.0" y="80.0" width="62" height="76" rx="6" fill="#1f343b" stroke="#7fd6e0" stroke-width="1.8"/><text x="650" y="114" fill="#eeedf3" text-anchor="middle" font-weight="600" font-size="15">L7</text><text x="650" y="133" fill="#bebaca" text-anchor="middle" font-size="15">K2 S2</text><text x="650" y="182" fill="#7fd6e0" text-anchor="middle" font-weight="600" font-size="15">49</text><text x="350" y="218" fill="#bebaca" text-anchor="middle" font-size="15">Total stride = 5 × 2⁶ = 320 (20 ms hop, ~50 frames/s)  |  Final RF = 400 samples (25 ms)</text></svg><figcaption>Seven unpadded 1-D convolution layers compress one second of 16 kHz audio from 16,000 raw samples to 49 latent vectors. Each final vector spans a 25 ms window with a 20 ms step between neighbours.</figcaption></figure>

:::check A 4-layer 1-D CNN front end takes $16\text{ kHz}$ speech and uses strides $(2, 4, 5, 4)$. What are the total downsampling factor, the frame hop in milliseconds, and the approximate frame rate?
Multiply the strides: $D = 2 \times 4 \times 5 \times 4 = 160$. Frame hop is $160 / 16{,}000 = 0.01\text{ s} = 10\text{ ms}$. Approximate frame rate is $16{,}000 / 160 = 100$ frames per second.
:::

{{pyq:J26_20}}

## Pooling, equivariance, and the full CNN block

After convolution runs, you pass every output through a non-linear activation such as ReLU, $\max(0, x)$ (see [Neural network basics](learn-nets.html)). The resulting feature maps still keep exact frame-by-frame sensitivity: if a word shifts by one tiny step, the map shifts too. You often want to summarise each small neighbourhood to cut resolution and ignore tiny jitters.

A **pooling layer** slides a window (usually non-overlapping, with $S = K$ and $P = 0$) across each channel separately and outputs one summary number per window. It has **zero learnable parameters**:

- **Max pooling** keeps the largest value in each window. It asks "did this pattern fire anywhere inside this tiny patch?"
- **Average pooling** computes the mean of each window. It smooths local energy smoothly.
- **Global average pooling** averages an entire feature map (all time steps) down to a single number per channel, commonly used right before a clip-level classifier.

Pooling follows the exact same floor output-length formula as convolution (with $D = 1$).

Take a $4 \times 4$ feature map and pool with a $2 \times 2$ window and stride $2$ ($4$ non-overlapping $2 \times 2$ blocks):

$$M = \begin{bmatrix} 2 & 5 & 1 & 3 \\ 1 & 4 & 2 & 0 \\ 6 & 2 & 7 & 1 \\ 3 & 0 & 4 & 5 \end{bmatrix}.$$

- Top-left block $\begin{bmatrix} 2 & 5 \\ 1 & 4 \end{bmatrix}$: max $= 5$, avg $= (2+5+1+4)/4 = 3.0$.
- Top-right block $\begin{bmatrix} 1 & 3 \\ 2 & 0 \end{bmatrix}$: max $= 3$, avg $= (1+3+2+0)/4 = 1.5$.
- Bottom-left block $\begin{bmatrix} 6 & 2 \\ 3 & 0 \end{bmatrix}$: max $= 6$, avg $= (6+2+3+0)/4 = 2.75$.
- Bottom-right block $\begin{bmatrix} 7 & 1 \\ 4 & 5 \end{bmatrix}$: max $= 7$, avg $= (7+1+4+5)/4 = 4.25$.

So max pooling outputs $\begin{bmatrix} 5 & 3 \\ 6 & 7 \end{bmatrix}$ and average pooling outputs $\begin{bmatrix} 3.0 & 1.5 \\ 2.75 & 4.25 \end{bmatrix}$.

Now separate two easily confused properties:

- **Translation equivariance (convolution):** Shifting the input shifts the output by the same amount, $f(\text{shift}(x)) = \text{shift}(f(x))$. Test with kernel $w = [-1, 2, -1]$ on a spike at index $2$:
  - $x_1 = [0, 0, 5, 0, 0, 0, 0] \implies y_1 = [-5, 10, -5, 0, 0]$.
  - Shift the spike right by $2$: $x_2 = [0, 0, 0, 0, 5, 0, 0] \implies y_2 = [0, 0, -5, 10, -5]$.
  The exact same $[-5, 10, -5]$ response moves right by $2$ slots. (Edge effects and strides $> 1$ can make this approximate rather than exact.)
- **Local translation invariance (pooling):** Shifting a feature slightly *does not change* the pooled output as long as the peak stays inside the same pooling window. Compare $f_a = [1, 5, 2, 0, 4, 3]$ and $f_b = [5, 1, 2, 0, 4, 3]$ under 1-D max pooling ($K = 2, S = 2$): both give $[5, 2, 4]$. If the peak crosses a window boundary ($f_c = [0, 1, 5, 2, 0, 4]$), max pooling gives $[1, 5, 4]$, so pooling only guarantees *local* invariance.

:::note Time versus frequency in speech
For speech, translation equivariance along **time** is ideal: a vowel or word sounds the same whether spoken at $0.3\text{ s}$ or $1.5\text{ s}$. Along **frequency**, speech is **not** fully shift-invariant. Shifting energy upward by a few mel bins shifts the formants and can turn one vowel into another (see [How people make and hear speech](learn-speech.html)). That is why some 2-D speech CNNs use different kernels or pooling along frequency than along time.
:::

Putting every piece together gives the standard **CNN building block** used throughout audio and vision:

1. **Convolution layer** with local receptive field and shared weights (computes dot products plus bias to produce feature maps).
2. **Non-linearity** such as ReLU, $\max(0, x)$, applied element-wise so stacked layers do not collapse into one linear filter.
3. **Pooling layer** (or a **strided convolution** instead) to shrink resolution and add local shift invariance.
4. **Hierarchy:** Early layers catch simple local patterns (edges, energy bursts, pitch pulses); deeper layers combine them into motifs such as formant glides, syllables, or object parts, before passing the compact representations to dense layers (for classification) or sequence models like RNNs and Transformers (for transcription).

:::check Given the 1-D feature map $[2, 8, 1, 3, 6, 4]$, apply max pooling with $K = 2, S = 2$. Then swap the first two values to $[8, 2, 1, 3, 6, 4]$ and pool again. What does the unchanged output illustrate?
Both inputs divide into windows $(2,8)$, $(1,3)$, $(6,4)$ (with the first pair swapped in the second input), and both yield $[8, 3, 6]$. Because the peak $8$ stayed inside the first pooling window, the output did not change. This illustrates **local translation invariance**.
:::

{{pyq:J23_9}}

## What gets asked

This table summarises **six end terms and seven quizzes** in this course archive. It is a small sample: CNNs accounted for $11$ of $50$ marks in the two recent end terms (May 2025 and January 2026), $7$ of $160$ marks in the four older end terms (2022 and 2023), and $1$ mark across seven quizzes. Do not treat counts this small as a rigid ranking.

| Pattern (plain English) | Where it appeared | Marks |
| :--- | :--- | :---: |
| Receptive field growth and stacking small kernels vs one large kernel | May 2025 end term | $5$ |
| Explaining kernel, stride, padding, and dilation with formula and example | September 2023 end term, morning | $5$ |
| 1-D CNN raw-audio downsampling and single-layer output length | January 2026 end term | $3$ |
| Multi-layer 2-D CNN output spatial size with padding and stride | May 2025 end term | $3$ |
| High-level overview of CNNs and their building blocks | January 2023 end term, afternoon | $2$ |
| Total downsampling factor of stacked strided CNN layers (MCQ) | January 2026 Quiz 2 | $1$ |

## How to write the answer

**Pattern 1: Compare stacked small kernels vs one large kernel (5 marks)**
1. State your stride assumption explicitly (usually $s = 1$ at every layer if unstated) and note $RF_0 = 1$, $j_0 = 1$.
2. Write the recurrence $RF_l = RF_{l-1} + (k_l - 1) j_{l-1}$ and derive the receptive field step by step for both architectures.
3. State local vs global context clearly: a single small kernel reads local detail, a single large kernel reads wider context in one jump, and an equal-RF stack spans the same total patch hierarchically.
4. Compare parameter count assuming $C$ input and $C$ output channels per layer (ignoring biases): list $L \cdot k_{\text{small}}^2 C^2$ vs $k_{\text{large}}^2 C^2$ and compute the percentage saved.
5. State the non-linearity gain: the stack applies $L$ activations (e.g., ReLU) instead of $1$, learning a richer feature hierarchy.

**Pattern 2: Describe kernel, stride, padding, and dilation with an example (5 marks)**
1. Define each of the four terms in one crisp sentence: **kernel** (learnable local stencil), **stride** (shift between positions), **padding** (extra border cells, usually zeros), **dilation** (spacing factor between weights, skipping $D - 1$ cells, effective span $K_{\text{eff}} = D(K - 1) + 1$).
2. State the general output-size formula per axis: $O = \lfloor (I + 2P - D(K - 1) - 1) / S \rfloor + 1$.
3. Pick one clean input size and kernel size (e.g., $5 \times 5$ with $3 \times 3$ kernel) and show a 4-row table varying baseline, padding, stride, and dilation.
4. Show one explicit dot-product calculation for a single patch-times-kernel position to make the convolution step concrete.

## Do not lose marks here

- **Missing the $+1$ in the output formula.** Wrong: $O = I / S = 400 / 5 = 80$. Right: $O = \lfloor (400 + 0 - 10) / 5 \rfloor + 1 = 79$ (a partial window at the right end is dropped).
- **Rounding up inside the floor.** Wrong: $\lfloor 1.5 \rfloor + 1 = 2 + 1 = 3$. Right: $\lfloor 1.5 \rfloor + 1 = 1 + 1 = 2$.
- **Forgetting to double padding.** Wrong: $I + P - K$. Right: $I + 2P - K$, because padding sits on both ends of each axis.
- **Adding kernel sizes for receptive field.** Wrong: three $3 \times 3$ stride-$1$ layers give $3 + 3 + 3 = 9$. Right: they overlap, growing by $k - 1 = 2$ per extra layer to give $3 \to 5 \to 7$.
- **Using $j_l$ instead of $j_{l-1}$ in the RF recurrence.** Wrong: $RF_l = RF_{l-1} + (k_l - 1) j_l$. Right: multiply by the *previous* layer's jump $j_{l-1}$.
- **Adding strides instead of multiplying.** Wrong: strides $(4, 4, 5)$ give $4 + 4 + 5 = 13$. Right: total downsampling multiplies to $4 \times 4 \times 5 = 80$.
- **Confusing dilation factor with skipped cells.** Wrong: $D = 2$ skips $2$ cells between weights. Right: $D = 2$ skips $D - 1 = 1$ cell (effective span $D(K - 1) + 1$).
- **Forgetting input channels in parameter count.** Wrong: $C_{\text{out}} K_h K_w$. Right: $C_{\text{out}} (C_{\text{in}} K_h K_w + 1)$ with biases.
- **Calling a CNN "just a smaller dense layer."** Always name **local receptive fields**, **weight sharing**, **non-linearity**, and **pooling** (or strided downsampling).
- **Forgetting the $-1$ inside the dilated formula.** Wrong: $\lfloor (I + 2P - D(K - 1)) / S \rfloor + 1$. Right: $\lfloor (I + 2P - D(K - 1) - 1) / S \rfloor + 1$.

## Quick recap

- A CNN slides small, shared **kernels** across an input (1-D along time, 2-D along time and frequency) to detect local patterns anywhere without blowing up parameter count.
- **Weight sharing** makes parameter count independent of input length: $C_{\text{out}}(C_{\text{in}} K + 1)$ for 1-D and $C_{\text{out}}(C_{\text{in}} K_h K_w + 1)$ for 2-D (drop $+1$ without biases).
- **Padding** ($P$) adds zeros to both ends ($2P$ per axis); **stride** ($S$) sets the step jump; **dilation** ($D$) skips $D - 1$ cells between weights, giving effective span $K_{\text{eff}} = D(K - 1) + 1$.
- Output length per axis is $O = \lfloor (I + 2P - D(K - 1) - 1) / S \rfloor + 1$, which simplifies to $\lfloor (I + 2P - K) / S \rfloor + 1$ when $D = 1$.
- **Receptive field** grows via $RF_l = RF_{l-1} + (k_{\text{eff}, l} - 1) j_{l-1}$ and $j_l = j_{l-1} s_l$, starting from $RF_0 = 1, j_0 = 1$. Zero padding does not alter $RF$.
- Stacking small kernels (e.g., three $3 \times 3$ instead of one $7 \times 7$) reaches the same receptive field with far fewer weights and more non-linearities, building features hierarchically.
- Stacked strides **multiply**: $D = \prod s_l$. For wav2vec 2.0, strides $(5, 2, 2, 2, 2, 2, 2)$ and kernels $(10, 3, 3, 3, 3, 2, 2)$ compress $16\text{ kHz}$ audio by $320\times$ into ${\approx}50$ frames/s ($20\text{ ms}$ hop, $25\text{ ms}$ RF).
- **Pooling** (max, average, global average) has zero learnable weights, reduces resolution, and adds **local translation invariance**, whereas convolution gives **translation equivariance**.

## Key terms

- **Convolutional neural network (CNN)**: A neural network that slides small, shared learnable filters across structured inputs such as waveforms or spectrograms.
- **Kernel**: A small array of learnable weights (also called a filter) that multiplies element-wise with a local input patch and sums the result.
- **Feature map**: The output sequence or grid produced by sliding one kernel across every valid position of the input.
- **Cross-correlation**: Sliding a kernel over an input without flipping it first, which is the operation most deep learning libraries call convolution.
- **Channel**: One parallel track of an input or feature map, such as log-mel energy, its delta, or one filter's output from the previous layer.
- **Weight sharing**: Reusing the exact same kernel weights at every spatial or temporal position, cutting parameter count and allowing patterns to be detected anywhere.
- **Local connectivity**: Connecting each output neuron only to a small nearby patch of the input instead of the entire input vector.
- **Padding**: Extra border values (usually zeros) added to each side of an input axis to control output shrinkage and preserve edge information.
- **Stride**: The step size between consecutive placements of a sliding kernel or pooling window.
- **Dilation**: The spacing factor between adjacent kernel weights, skipping $D - 1$ cells between taps to widen reach without adding parameters.
- **Effective kernel span**: The total width $D(K - 1) + 1$ from the leftmost tap to the rightmost tap of a dilated kernel.
- **Receptive field**: The size of the region in the original input that can influence a single output neuron in a given layer.
- **Jump**: The cumulative stride across layers up to a given depth, measuring how many raw input steps separate adjacent neurons in that layer.
- **Total downsampling factor**: The product of strides across all stacked layers, giving how many raw input samples correspond to one final output frame.
- **Pooling layer**: A parameter-free layer (max, average, or global average) that summarises small neighbourhoods to shrink feature maps and smooth small shifts.
- **Translation equivariance**: The property that shifting the input shifts the output feature map by the same amount, provided by convolution.
- **Local translation invariance**: The property that small shifts inside a window leave the output unchanged, provided by pooling.

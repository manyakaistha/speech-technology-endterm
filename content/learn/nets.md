After the previous lesson, our speech recogniser can turn a waveform into a string of words by combining three hand-built pieces: a Gaussian mixture model that scores each acoustic frame, a hidden Markov model that tracks how sounds unfold over time, and an n-gram language model that favours likely word sequences. That setup works, but the acoustic scorer assumes every speech sound forms a neat cluster of bell curves across features that are mostly treated as independent. Real speech frames bend, overlap, and correlate strongly across frequency bands and neighbouring milliseconds. This lesson replaces hand-shaped density models with **neural networks**: flexible functions built from simple weighted sums and smooth bends, trained directly from labelled data to separate sounds. We start with a single neuron drawing one line, build up to multi-layer networks that learn curved boundaries, pick the right activations and losses, walk through one backpropagation step by hand, and see where these networks first plugged straight into the speech recogniser.

:::pre Before you start
- Dot products, matrix-vector multiplication shapes, and the chain rule: [Maths you need first](learn-foundations.html)
- Natural logarithms, $\exp(x)$, and probabilities that sum to 1: [Maths you need first](learn-foundations.html)
- Acoustic frames and log-mel or MFCC feature vectors: [Spectrograms and MFCCs](learn-features.html)
- Gaussian mixtures and why speech frames are hard to model with ellipses: [K-means, Gaussians and GMMs](learn-gmm.html)
- States, emissions, and the Viterbi decoder that accepts neural scores: [Hidden Markov models](learn-hmm.html) and [Building a classic speech recogniser](learn-asr.html)
:::

## A single neuron draws a straight line

Suppose you want a computer to decide whether one 25 ms audio frame sounds like a vowel or silence. You have a short vector of measurements from that frame, such as energy and spectral slope, and you want one yes-or-no decision. Writing fixed `if` rules by hand breaks as soon as speakers talk louder, softer, or in a noisier room.

A **perceptron** (the simplest artificial neuron) solves this with a weighted vote. Each input measurement gets a **weight** that says how strongly it votes for "yes" (positive weight) or "no" (negative weight). You add up all the weighted votes, shift the score by a **bias** (or compare it against a **threshold**), and fire $1$ if the score clears the bar and $0$ otherwise. Think of a panel of judges where each judge has a different megaphone size, and the crowd cheers only if the total volume passes a chosen mark.

Let the input vector be $x = [x_1, x_2, \dots, x_d]^T$ and the weight vector be $w = [w_1, w_2, \dots, w_d]^T$, both with $d$ numbers. The **pre-activation** (net input) $z$ is their dot product plus a scalar bias $b$:

$$z = w^T x + b = \sum_{i=1}^{d} w_i x_i + b$$

The **hard threshold** (Heaviside step) function turns $z$ into a binary output:

$$f(z) = \begin{cases} 1, & z \ge 0 \\ 0, & z < 0 \end{cases}$$

Many course questions write the same rule without a separate bias letter by placing a threshold $\theta$ on the right:

$$f(z) = 1 \quad \text{if } w^T x \ge \theta, \quad \text{else } 0$$

The two forms are identical whenever $b = -\theta$. Subtracting $\theta$ from both sides of $w^T x \ge \theta$ gives $w^T x - \theta \ge 0$, which is $w^T x + b \ge 0$. The equation $w^T x + b = 0$ defines a **hyperplane**: a straight line when $d = 2$, a flat plane when $d = 3$, and a flat wall in higher dimensions. Every input on one side scores $1$, and every input on the other side scores $0$. Because one flat wall splits the space into two halves, a problem is **linearly separable** if and only if a single flat wall can put all class-1 points on one side and all class-0 points on the other.

### Worked example: checking if a neuron fires

Take an input $x = [1.5, -1.0, 2.0]^T$, weights $w = [0.6, -0.8, 0.2]^T$, and bias $b = -0.5$ (equivalently threshold $\theta = 0.5$).

1. Multiply each input by its matching weight:
   - $w_1 x_1 = (0.6)(1.5) = 0.9$
   - $w_2 x_2 = (-0.8)(-1.0) = +0.8$
   - $w_3 x_3 = (0.2)(2.0) = 0.4$
2. Sum the products: $w^T x = 0.9 + 0.8 + 0.4 = 2.1$.
3. Add the bias: $z = 2.1 + (-0.5) = 1.6$.
4. Apply the rule: since $1.6 \ge 0$ (equivalently $w^T x = 2.1 \ge \theta = 0.5$), the neuron outputs $1$ and fires.

### Building AND, OR, and NAND by hand

Because two-input logic gates live in a 2D square with corners $(0,0)$, $(0,1)$, $(1,0)$, and $(1,1)$, you can build any linearly separable gate by picking weights and a bias that satisfy all four corner inequalities.

Using the standard step $f(z) = 1$ for $z \ge 0$ and $0$ for $z < 0$:

| Gate | Rule | Weights $(w_1, w_2)$ | Bias $b$ | Corner values $z$ at $(0,0), (0,1), (1,0), (1,1)$ | Outputs |
|---|---|---:|---:|---|---|
| AND | both inputs 1 | $(1, 1)$ | $-1.5$ | $-1.5, -0.5, -0.5, +0.5$ | $0, 0, 0, 1$ |
| OR | at least one 1 | $(1, 1)$ | $-0.5$ | $-0.5, +0.5, +0.5, +1.5$ | $0, 1, 1, 1$ |
| NAND | not both 1 | $(-1, -1)$ | $+1.5$ | $+1.5, +0.5, +0.5, -0.5$ | $1, 1, 1, 0$ |

Notice how cleanly the bias positions the line. For AND and OR, the weights are the same $(1, 1)$ so both lines have slope $-1$; shifting $b$ from $-0.5$ to $-1.5$ slides the line away from the origin so only $(1,1)$ stays above it. For NAND, flipping the signs of both weights and the bias flips which side of the AND line outputs $1$.

:::trap Watch the sign of the step function in exams
Always read the piecewise definition of $f(z)$ carefully before choosing weights. One exam question flips the step function to output $1$ for $z < 0$ and $0$ for $z \ge 0$. Under that inverted rule, standard NAND parameters $(-1, -1, +1.5)$ produce AND instead of NAND. Write out all four inequalities first and test every row of the truth table.
:::

:::check A neuron uses $w = [1, -2]^T$, $b = 0.5$, and the rule $f(z) = 1$ if $z \ge 0$ else $0$. Does it fire on $x = [2, 1]^T$? What if you drop the bias?
With the bias: $z = (1)(2) + (-2)(1) + 0.5 = 0.5 \ge 0$, so it fires ($1$). Without the bias: $z = 2 - 2 = 0$, which still fires ($1$) because the boundary rule includes equality ($z \ge 0$). Dropping the bias forces the separating line through $(0,0)$ and puts $(0,0)$ itself on the firing side.
:::

## Why XOR needs a hidden layer

A single straight line handles AND, OR, and NAND effortlessly. Now plot **XOR** (exclusive OR, outputting $1$ when the two inputs differ): $(0,1)$ and $(1,0)$ belong to class 1, while $(0,0)$ and $(1,1)$ belong to class 0. Try to lay a ruler across the square to put the two filled corners on one side and the two hollow corners on the other. You cannot do it. Opposite corners always block each other, so XOR is **not linearly separable**.

The plain idea out of this trap is teamwork. One neuron draws one line, so put two neurons in a **hidden layer** to draw two lines, and let one **output neuron** combine their answers. Together, these stacked layers form a **multi-layer perceptron (MLP)**. In speech, the same logic lets lower layers detect simple acoustic cues (such as high energy or a spectral peak) while higher layers combine them to recognise a specific phoneme that only occurs when several cues agree.

For XOR, rewrite "exactly one input is 1" as "at least one input is 1, AND not both are 1":

$$x_1 \oplus x_2 = \mathrm{OR}(x_1, x_2) \land \mathrm{NAND}(x_1, x_2)$$

This gives a **2-2-1 MLP** (2 inputs, 2 hidden neurons, 1 output neuron). Hidden neuron $h_1$ draws the OR line ($x_1 + x_2 = 0.5$) and keeps everything above it. Hidden neuron $h_2$ draws the NAND line ($x_1 + x_2 = 1.5$) and keeps everything below it. The output neuron $y$ computes AND on $(h_1, h_2)$, keeping only the diagonal strip where both hidden neurons fire.

<figure><svg viewBox="0 0 700 290" role="img" aria-label="Left: the four XOR points separated by two lines, OR and NAND. Right: a 2-2-1 multi-layer perceptron that computes OR and NAND in its hidden layer and combines them with AND.">
<defs><marker id="nets-arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/></marker></defs>
<text x="160" y="24" text-anchor="middle" fill="#eeedf3" font-size="16" font-weight="600" font-family="inherit">Two lines isolate XOR = 1</text>
<line x1="60" y1="220" x2="262" y2="220" stroke="#9691a5" stroke-width="1.5" marker-end="url(#nets-arr1)"/>
<line x1="60" y1="220" x2="60" y2="48" stroke="#9691a5" stroke-width="1.5" marker-end="url(#nets-arr1)"/>
<text x="272" y="225" fill="#bebaca" font-size="15" font-family="inherit">x1</text>
<text x="41" y="50" text-anchor="end" fill="#bebaca" font-size="15" font-family="inherit">x2</text>
<polygon points="60,165 115,220 225,220 60,55" fill="#7fd6e0" fill-opacity="0.16"/>
<line x1="48" y1="153" x2="127" y2="232" stroke="#c4b2ff" stroke-width="2" stroke-dasharray="6 5"/>
<line x1="60" y1="55" x2="236" y2="231" stroke="#7fd6e0" stroke-width="2" stroke-dasharray="6 5"/>
<text x="139" y="198" fill="#c4b2ff" font-size="15" font-family="inherit">OR</text>
<text x="208" y="142" fill="#7fd6e0" font-size="15" font-family="inherit">NAND</text>
<circle cx="60" cy="220" r="8" fill="#24222e" stroke="#eeedf3" stroke-width="2"/>
<text x="46" y="246" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">(0,0)</text>
<circle cx="170" cy="110" r="8" fill="#24222e" stroke="#eeedf3" stroke-width="2"/>
<text x="196" y="102" fill="#bebaca" font-size="15" font-family="inherit">(1,1)</text>
<circle cx="60" cy="110" r="8" fill="#7fd6e0" stroke="#eeedf3" stroke-width="1.5"/>
<text x="31" y="115" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">(0,1)</text>
<circle cx="170" cy="220" r="8" fill="#7fd6e0" stroke="#eeedf3" stroke-width="1.5"/>
<text x="170" y="246" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">(1,0)</text>
<text x="160" y="276" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">filled = 1, hollow = 0</text>
<line x1="308" y1="36" x2="308" y2="262" stroke="#4b475c" stroke-width="1" stroke-dasharray="4 4"/>
<text x="506" y="24" text-anchor="middle" fill="#eeedf3" font-size="16" font-weight="600" font-family="inherit">2-2-1 MLP for XOR</text>
<line x1="372" y1="96" x2="469" y2="96" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#nets-arr1)"/>
<line x1="372" y1="186" x2="471" y2="104" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#nets-arr1)"/>
<line x1="372" y1="96" x2="471" y2="178" stroke="#7fd6e0" stroke-width="1.5" marker-end="url(#nets-arr1)"/>
<line x1="372" y1="186" x2="469" y2="186" stroke="#7fd6e0" stroke-width="1.5" marker-end="url(#nets-arr1)"/>
<line x1="533" y1="96" x2="607" y2="136" stroke="#9691a5" stroke-width="1.5" marker-end="url(#nets-arr1)"/>
<line x1="533" y1="186" x2="607" y2="146" stroke="#9691a5" stroke-width="1.5" marker-end="url(#nets-arr1)"/>
<circle cx="351" cy="96" r="21" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="351" y="101" text-anchor="middle" fill="#eeedf3" font-size="15" font-family="inherit">x1</text>
<circle cx="351" cy="186" r="21" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
<text x="351" y="191" text-anchor="middle" fill="#eeedf3" font-size="15" font-family="inherit">x2</text>
<circle cx="503" cy="96" r="30" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
<text x="503" y="92" text-anchor="middle" fill="#eeedf3" font-size="15" font-family="inherit">h1</text>
<text x="503" y="110" text-anchor="middle" fill="#c4b2ff" font-size="15" font-family="inherit">OR</text>
<circle cx="503" cy="186" r="30" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
<text x="503" y="182" text-anchor="middle" fill="#eeedf3" font-size="15" font-family="inherit">h2</text>
<text x="503" y="200" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">NAND</text>
<circle cx="634" cy="141" r="27" fill="#24222e" stroke="#eeedf3" stroke-width="2"/>
<text x="634" y="137" text-anchor="middle" fill="#eeedf3" font-size="15" font-family="inherit">y</text>
<text x="634" y="155" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">AND</text>
<text x="418" y="86" text-anchor="middle" fill="#c4b2ff" font-size="15" font-family="inherit">+1</text>
<text x="418" y="207" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">-1</text>
<text x="503" y="55" text-anchor="middle" fill="#c4b2ff" font-size="15" font-family="inherit">b = -0.5</text>
<text x="503" y="238" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">b = +1.5</text>
<text x="572" y="106" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">+1</text>
<text x="572" y="186" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">+1</text>
<text x="634" y="189" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">b = -1.5</text>
<text x="506" y="276" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">edges to h1: +1, to h2: -1</text>
</svg><figcaption>One straight line cannot separate the opposite corners of XOR. Two hidden neurons draw the OR (purple) and NAND (cyan) lines, and the output neuron keeps only the shaded band where both equal 1.</figcaption></figure>

Notice what the hidden layer actually did to the four corners: it mapped $(0,0) \mapsto (0,1)$, $(0,1) \mapsto (1,1)$, $(1,0) \mapsto (1,1)$, and $(1,1) \mapsto (1,0)$. In the new $(h_1, h_2)$ space, the two XOR-1 inputs land on the exact same corner $(1,1)$, making them linearly separable from $(0,1)$ and $(1,0)$ with a single AND line.

:::check In the 2-2-1 XOR network, why does the single hidden layer need two neurons instead of one?
One hidden neuron produces only a single binary bit ($0$ or $1$), so it can only split the input square into two groups. Separating $(0,1)$ and $(1,0)$ from $(0,0)$ and $(1,1)$ requires two distinct linear cuts, one to exclude $(0,0)$ and one to exclude $(1,1)$.
:::

{{pyq:S22Q2_3}}

## Why stacking linear layers collapses to one

You might wonder why we bothered putting a step function (or any curved bend) after each hidden neuron. What happens if we stack two, ten, or a hundred layers that only multiply by a weight matrix and add a bias, with no **non-linear activation function** in between?

Nothing useful happens. Rotating a flat sheet of paper and then stretching it leaves you with a flat sheet of paper you could have drawn in one move. In algebra, composing two **affine** (linear plus bias) maps produces one single affine map:

$$h = W_1 x + b_1, \qquad y = W_2 h + b_2 = W_2(W_1 x + b_1) + b_2$$

Expand the brackets and regroup:

$$y = \underbrace{(W_2 W_1)}_{W'} x + \underbrace{(W_2 b_1 + b_2)}_{b'} = W' x + b'$$

Here $W_1$ and $W_2$ are the layer weight matrices, $b_1$ and $b_2$ are the bias vectors, $W' = W_2 W_1$ is one combined matrix, and $b' = W_2 b_1 + b_2$ is one combined bias. By repeating the same expansion, a 100-layer linear network collapses into a single layer $y = W_{\text{eff}} x + b_{\text{eff}}$. It adds thousands of extra numbers to tune and zero extra modelling power. It still cannot solve XOR.

### Worked example: two 2x2 layers collapsing into one

Let:

$$W_1 = \begin{bmatrix} 2 & -1 \\ 1 & 3 \end{bmatrix}, \quad b_1 = \begin{bmatrix} 1 \\ -2 \end{bmatrix}, \quad W_2 = \begin{bmatrix} -1 & 2 \\ 0 & 1 \end{bmatrix}, \quad b_2 = \begin{bmatrix} 3 \\ 1 \end{bmatrix}, \quad x = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$$

Running the two layers separately:
1. $h = W_1 x + b_1 = \begin{bmatrix} 2(1) + (-1)(2) \\ 1(1) + 3(2) \end{bmatrix} + \begin{bmatrix} 1 \\ -2 \end{bmatrix} = \begin{bmatrix} 0 \\ 7 \end{bmatrix} + \begin{bmatrix} 1 \\ -2 \end{bmatrix} = \begin{bmatrix} 1 \\ 5 \end{bmatrix}$.
2. $y = W_2 h + b_2 = \begin{bmatrix} -1(1) + 2(5) \\ 0(1) + 1(5) \end{bmatrix} + \begin{bmatrix} 3 \\ 1 \end{bmatrix} = \begin{bmatrix} 9 \\ 5 \end{bmatrix} + \begin{bmatrix} 3 \\ 1 \end{bmatrix} = \begin{bmatrix} 12 \\ 6 \end{bmatrix}$.

Now collapse the two layers into one before seeing $x$:
1. $W' = W_2 W_1 = \begin{bmatrix} (-1)(2) + 2(1) & (-1)(-1) + 2(3) \\ 0(2) + 1(1) & 0(-1) + 1(3) \end{bmatrix} = \begin{bmatrix} 0 & 7 \\ 1 & 3 \end{bmatrix}$.
2. $b' = W_2 b_1 + b_2 = \begin{bmatrix} (-1)(1) + 2(-2) \\ 0(1) + 1(-2) \end{bmatrix} + \begin{bmatrix} 3 \\ 1 \end{bmatrix} = \begin{bmatrix} -5 \\ -2 \end{bmatrix} + \begin{bmatrix} 3 \\ 1 \end{bmatrix} = \begin{bmatrix} -2 \\ -1 \end{bmatrix}$.
3. One-layer output: $W' x + b' = \begin{bmatrix} 0(1) + 7(2) \\ 1(1) + 3(2) \end{bmatrix} + \begin{bmatrix} -2 \\ -1 \end{bmatrix} = \begin{bmatrix} 14 \\ 7 \end{bmatrix} + \begin{bmatrix} -2 \\ -1 \end{bmatrix} = \begin{bmatrix} 12 \\ 6 \end{bmatrix}$.

Exact match, for *every* input $x$. The primary job of an activation function is breaking this collapse by introducing **non-linearity**. (Squashing values into a range like $(0, 1)$ is a handy side effect for some activations, not their main purpose.)

:::check Suppose a network has 5 hidden layers of 1000 neurons each, all using $f(z) = 3z + 2$. Can it learn a curved boundary around a vowel cluster?
No. $f(z) = 3z + 2$ is affine, so scaling by $3$ and adding $2$ gets absorbed into the next layer's weights and biases. The whole 5-layer network collapses to one flat linear boundary.
:::

## Smooth activations and their slopes

We just learned we need a non-linear bend after each layer. The hard threshold bends, so it lets us hand-build XOR. Yet when we want to *learn* the weights automatically by nudging them slightly downhill, the hard threshold breaks: almost everywhere it is completely flat (zero slope), giving no hint whether raising or lowering a weight helps. We need **smooth** (or piecewise smooth) non-linear activations whose **derivative** (slope) tells learning how strongly to move.

Three classic activations appear throughout speech models, plus one common ReLU fix:

### Sigmoid (logistic)

The **sigmoid** function $\sigma(z)$ squashes any real number into $(0, 1)$ along a smooth S-curve:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

Large negative inputs map close to $0$, $z = 0$ maps to $0.5$, and large positive inputs map close to $1$. To derive its derivative slowly, rewrite $\sigma(z) = (1 + e^{-z})^{-1}$ and apply the chain rule ($\frac{d}{dz}(u^{-1}) = -u^{-2} \frac{du}{dz}$, with $\frac{d}{dz}(1 + e^{-z}) = -e^{-z}$):

$$\sigma'(z) = -(1 + e^{-z})^{-2} \cdot (-e^{-z}) = \frac{e^{-z}}{(1 + e^{-z})^2}$$

Notice the two minus signs cancel, so the slope is always positive (sigmoid always climbs). Split the fraction into two factors:

$$\sigma'(z) = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}}$$

In the second numerator, add and subtract $1$:

$$\frac{e^{-z}}{1 + e^{-z}} = \frac{(1 + e^{-z}) - 1}{1 + e^{-z}} = 1 - \frac{1}{1 + e^{-z}} = 1 - \sigma(z)$$

Putting both factors back together gives the famous shortcut:

$$\sigma'(z) = \sigma(z)\bigl(1 - \sigma(z)\bigr)$$

Because training already computed $y = \sigma(z)$ during the forward pass, the slope is just $y(1 - y)$ with no new exponential needed. Its largest value is $0.5 \times 0.5 = 0.25$ at $z = 0$. Far out in the tails ($z = \pm 5$), $\sigma'(z)$ shrinks to $0.0066$, a behaviour called **saturation**.

### Hyperbolic tangent (tanh)

The **tanh** function is a rescaled, zero-centred S-curve mapping any real number into $(-1, 1)$:

$$f(z) = \tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$$

Because its output is centred at $0$ instead of $0.5$, hidden activations stay balanced between positive and negative values. Derive its slope with the quotient rule $\left(\frac{u}{v}\right)' = \frac{u'v - uv'}{v^2}$. Set $u = e^z - e^{-z}$ and $v = e^z + e^{-z}$. Conveniently, $u' = e^z + e^{-z} = v$ and $v' = e^z - e^{-z} = u$:

$$f'(z) = \frac{v \cdot v - u \cdot u}{v^2} = \frac{v^2}{v^2} - \frac{u^2}{v^2} = 1 - \tanh^2(z) = 1 - f^2(z)$$

Quick sanity check: at $z = 0$, $f(0) = 0$ so $f'(0) = 1$ (four times steeper than sigmoid's $0.25$). As $z \to \pm\infty$, $f(z) \to \pm 1$ and $f'(z) \to 0$, so tanh still saturates in both tails.

### ReLU and Leaky ReLU

The **Rectified Linear Unit (ReLU)** replaces negative values with zero and leaves positive values untouched:

$$\mathrm{ReLU}(z) = \max(0, z)$$

Its slope is $1$ for $z > 0$ and $0$ for $z < 0$. At the corner $z = 0$, there is no unique tangent line, so software picks a **subgradient** (usually $0$). Unlike sigmoid and tanh, ReLU never saturates for positive inputs, which lets gradients travel cleanly through many layers. Its main flaw is **dying ReLU**: if a neuron's pre-activation stays negative for every training example, its slope is stuck at $0$ and it stops updating. **Leaky ReLU** fixes that by leaving a tiny negative slope (such as $0.1z$ for $z < 0$).

| Activation | Formula | Output range | Derivative in terms of $y = f(z)$ or $z$ | Peak slope |
|---|---|---|---|---|
| Sigmoid | $1/(1+e^{-z})$ | $(0, 1)$ | $y(1 - y)$ | $0.25$ at $z = 0$ |
| Tanh | $(e^z - e^{-z})/(e^z + e^{-z})$ | $(-1, 1)$ | $1 - y^2$ | $1$ at $z = 0$ |
| ReLU | $\max(0, z)$ | $[0, \infty)$ | $1$ if $z > 0$, $0$ if $z < 0$ | $1$ for all $z > 0$ |
| Leaky ReLU | $\max(\alpha z, z)$, e.g. $\alpha = 0.1$ | $(-\infty, \infty)$ | $1$ if $z > 0$, $\alpha$ if $z < 0$ | $1$ for all $z > 0$ |

### Worked example: one sigmoid neuron by hand

Take weights $w = [0.5, -0.3, 0.4]$, input $x = [1.0, 2.0, -0.5]$, and bias $b = 0.2$.

1. Pre-activation:
   $$z = (0.5)(1.0) + (-0.3)(2.0) + (0.4)(-0.5) + 0.2 = 0.5 - 0.6 - 0.2 + 0.2 = -0.1$$
2. Output: since $e^{-z} = e^{+0.1} \approx 1.105171$,
   $$y = \sigma(-0.1) = \frac{1}{1 + 1.105171} = \frac{1}{2.105171} \approx 0.475021$$
   Sanity check: $z < 0$, so $y$ must sit just below $0.5$. It does.
3. Derivative:
   $$\frac{\partial y}{\partial z} = y(1 - y) = 0.475021 \times 0.524979 \approx 0.249376$$
   Sanity check: $z$ is very close to $0$, so the slope should sit just below the maximum of $0.25$.

Pick each function in the widget below and drag `Input z` from `-5` to `5`. Watch how the dashed slope curve disappears in the tails of Sigmoid and Tanh, stays flat at `1` for positive ReLU, and drops to `0` everywhere except the jump on Hard threshold.

{{widget:activation}}

:::check A neuron computes $z = 0.3$ using weights $[0.4, -0.6]$, input $[2, 1]$, and bias $0.1$. Given $e^{-0.3} \approx 0.740818$, find the sigmoid output $y$ and slope $\sigma'(z)$ to three decimals.
First verify $z = 0.8 - 0.6 + 0.1 = 0.3$. Then $y = 1/(1 + 0.740818) = 1/1.740818 \approx 0.574$, and $\sigma'(0.3) = y(1-y) = 0.574443 \times 0.425557 \approx 0.244$. Both make sense because $z$ is slightly positive ($y > 0.5$, slope just under $0.25$).
:::

{{pyq:M25Q2_5}}

{{pyq:D23Q2_6}}

## Deciding whether a function is a valid activation

Exams often hand you two or three unfamiliar functions and ask which ones are valid activation functions, with sketches and reasons. Instead of guessing from memory, run every candidate through the same four-question checklist:

1. **Is it non-linear?** If $f(x) = ax + b$ is a straight line, reject it for hidden layers (stacking linear layers collapses to one). Note that a linear function is still fine on a **regression output layer** when you want to predict an unbounded number.
2. **Is it continuous?** Check for jumps or vertical gaps where the left and right limits disagree. A jump breaks differentiability right where the function changes.
3. **Is it differentiable (almost everywhere)?** A single sharp corner like ReLU at $x = 0$ is totally fine because software assigns a subgradient there. A jump discontinuity is not.
4. **Does it have useful, well-behaved slopes?** Flat zero regions kill gradients (step functions). Non-monotonic curves (like waves or parabolas) and unbounded curves can still train mathematically, so explain *both* why they qualify and what practical problem they cause (oscillating loss, exploding gradients).

### Worked example: testing four custom functions

Test these four functions by sketching them first and checking each criterion:

1. $g_1(x) = \max(0, 0.5x)$: **Valid.** This is a scaled ReLU. It bends at $x = 0$ (non-linear), stays continuous everywhere, and has slope $0$ for $x < 0$ and $0.5$ for $x > 0$ (differentiable except at the single corner $x = 0$). Like ReLU, units stuck in $x < 0$ stop updating.
2. $g_2(x) = 0.5x - 0.3$: **Invalid for hidden layers.** It is smooth and differentiable with constant slope $0.5$, **but it is linear**. Any stack of layers using $g_2$ collapses to one linear map. (Usable only as a regression output.)
3. $g_3(x) = 0.25x^2 - x + 1$: **Valid mathematically, poor in practice.** It is non-linear, continuous, and smoothly differentiable everywhere with $g_3'(x) = 0.5x - 1$. Find the vertex using $x = -b/(2a) = 1/0.5 = 2$, where $g_3(2) = 0$. It passes through $(0, 1)$ and $(4, 1)$. However, it is **non-monotonic** (two different inputs give the same output) and **unbounded above** ($g_3(10) = 16$, $g_3'(10) = 4$), risking exploding activations and gradients.
4. $g_4(x) = \begin{cases} -0.5 & x < 0 \\ 0.5x + 0.5 & x \ge 0 \end{cases}$: **Invalid for gradient-based training.** Even though it is non-linear and increasing, it jumps from $-0.5$ (open circle) to $+0.5$ (filled dot) at $x = 0$. That gap breaks continuity and differentiability at $0$, and the flat left branch gives zero gradient for all $x < 0$.

<figure><svg viewBox="0 0 700 320" role="img" aria-label="Four candidate activation functions plotted in a two by two grid: scaled ReLU (valid), straight line (invalid for hidden layers), upward parabola (valid mathematically, poor in practice), and a piecewise jump step (invalid for gradient descent).">
<rect x="18" y="14" width="320" height="140" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="1"/>
<line x1="60" y1="108" x2="300" y2="108" stroke="#9691a5" stroke-width="1.2"/>
<line x1="180" y1="48" x2="180" y2="124" stroke="#9691a5" stroke-width="1.2"/>
<polyline points="80,108 180,108 280,58" fill="none" stroke="#7fd6e0" stroke-width="3" stroke-linejoin="round"/>
<circle cx="180" cy="108" r="4" fill="#c4b2ff"/>
<text x="34" y="37" fill="#eeedf3" font-size="15" font-weight="600" font-family="inherit">g1(x) = max(0, 0.5x)</text>
<text x="34" y="142" fill="#7fd6e0" font-size="15" font-family="inherit">Valid: bend at 0, continuous</text>
<rect x="362" y="14" width="320" height="140" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="1"/>
<line x1="404" y1="90" x2="644" y2="90" stroke="#9691a5" stroke-width="1.2"/>
<line x1="524" y1="48" x2="524" y2="124" stroke="#9691a5" stroke-width="1.2"/>
<line x1="424" y1="120" x2="624" y2="54" stroke="#c4b2ff" stroke-width="3"/>
<text x="378" y="37" fill="#eeedf3" font-size="15" font-weight="600" font-family="inherit">g2(x) = 0.5x - 0.3</text>
<text x="378" y="142" fill="#bebaca" font-size="15" font-family="inherit">Invalid (hidden): straight line</text>
<rect x="18" y="168" width="320" height="140" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="1"/>
<line x1="60" y1="262" x2="300" y2="262" stroke="#9691a5" stroke-width="1.2"/>
<line x1="120" y1="200" x2="120" y2="274" stroke="#9691a5" stroke-width="1.2"/>
<path d="M 80 202 Q 180 322 280 202" fill="none" stroke="#c4b2ff" stroke-width="3"/>
<circle cx="180" cy="262" r="4" fill="#7fd6e0"/>
<text x="180" y="246" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">(2, 0)</text>
<text x="34" y="191" fill="#eeedf3" font-size="15" font-weight="600" font-family="inherit">g3(x) = 0.25x^2 - x + 1</text>
<text x="34" y="295" fill="#bebaca" font-size="15" font-family="inherit">Valid mathematically; unbounded</text>
<rect x="362" y="168" width="320" height="140" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="1"/>
<line x1="404" y1="244" x2="644" y2="244" stroke="#9691a5" stroke-width="1.2"/>
<line x1="524" y1="200" x2="524" y2="274" stroke="#9691a5" stroke-width="1.2"/>
<line x1="424" y1="264" x2="519" y2="264" stroke="#c4b2ff" stroke-width="3"/>
<circle cx="524" cy="264" r="4.5" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
<line x1="524" y1="224" x2="624" y2="198" stroke="#c4b2ff" stroke-width="3"/>
<circle cx="524" cy="224" r="4.5" fill="#c4b2ff"/>
<text x="378" y="191" fill="#eeedf3" font-size="15" font-weight="600" font-family="inherit">g4(x): jump at x = 0</text>
<text x="378" y="295" fill="#bebaca" font-size="15" font-family="inherit">Invalid: gap &amp; flat left branch</text>
</svg><figcaption>Testing four candidate activation functions by eye before doing the algebra. An open circle marks an excluded endpoint; a filled dot marks the included value.</figcaption></figure>

:::note Mirroring or flipping ReLU does not make it invalid
Students often reject $f(x) = \min(0, x)$ because it outputs negative numbers or has a corner at $0$. In fact, $\min(0, x) = -\mathrm{ReLU}(-x)$ is just a mirror image of ReLU: non-linear, continuous, monotonic, and slope $1$ on one side and $0$ on the other. It is a valid hidden-layer activation.
:::

:::check Is $f(x) = |x|$ (absolute value) a valid activation function mathematically, and what drawback does it have?
Yes mathematically: it is non-linear (forms a V-shape), continuous everywhere, and differentiable everywhere except at $x = 0$ (slope $-1$ for $x < 0$, $+1$ for $x > 0$). Its drawbacks are that it is non-monotonic (both $-2$ and $+2$ map to $+2$) and unbounded above.
:::

{{pyq:S22_10}}

## Softmax and cross-entropy loss

A speech recogniser does not just answer yes or no. For each audio frame, it chooses among $C$ competing phonemes (roughly 40 to 50 for English), where every frame belongs to **exactly one** true class. The final linear layer produces $C$ raw scores called **logits**, $z = [z_1, z_2, \dots, z_C]$. Those numbers can be negative, huge, or sum to anything.

To turn logits into probabilities that are strictly positive and sum to $1$, pass them through **softmax**:

$$p_k = \frac{e^{z_k}}{\sum_{j=1}^{C} e^{z_j}}$$

Exponentiating turns every score positive and amplifies differences so the largest logit wins the biggest share. Dividing by the total sum normalises the vector into a valid probability distribution.

Next we need a **loss function** that measures how wrong those predicted probabilities are against the true label. Write the true label as a **one-hot vector** $y$ that puts $1$ on the true class $c$ and $0$ on every other class. **Categorical cross-entropy** (also called softmax cross-entropy) compares $y$ and $p$:

$$\mathcal{L} = -\sum_{k=1}^{C} y_k \ln(p_k) = -\ln(p_c)$$

Every term with $y_k = 0$ vanishes, leaving only $-\ln(p_c)$. Check how this behaves:
- If the model is confident and right ($p_c = 0.90$), $\mathcal{L} = -\ln(0.90) \approx 0.1054$, a tiny penalty.
- If the model is confident and wrong ($p_c = 0.01$), $\mathcal{L} = -\ln(0.01) \approx 4.6052$, a huge penalty.

Why not pick another loss for phoneme classification? **Mean squared error (MSE)** gives flat gradients when a softmax unit is confidently wrong. **Binary cross-entropy** treats each class as an independent yes/no decision, which fits multi-label tagging rather than mutually exclusive phonemes whose probabilities must sum to $1$. **Hinge loss** belongs to margin-based classifiers like SVMs, not calibrated probabilities. (Remember from [Building a classic speech recogniser](learn-asr.html) that calibrated posteriors matter when dividing by class priors.)

### Worked example: 3-class softmax and cross-entropy

Suppose a network outputs logits $z = [1.5, 0.5, -0.5]$ for three phonemes:

1. Exponentiate each logit:
   - $e^{1.5} \approx 4.481689$
   - $e^{0.5} \approx 1.648721$
   - $e^{-0.5} \approx 0.606531$
2. Sum the exponentials: $4.481689 + 1.648721 + 0.606531 = 6.736941$.
3. Divide each term by the sum:
   - $p_1 = 4.481689 / 6.736941 \approx 0.665241$
   - $p_2 = 1.648721 / 6.736941 \approx 0.244728$
   - $p_3 = 0.606531 / 6.736941 \approx 0.090031$
   Check: $0.665241 + 0.244728 + 0.090031 = 1.000000$.
4. Compute cross-entropy loss depending on which class is true:
   - True class 1: $-\ln(0.665241) \approx 0.407606$
   - True class 2: $-\ln(0.244728) \approx 1.407606$
   - True class 3: $-\ln(0.090031) \approx 2.407606$
   Notice how dropping the true logit by $1.0$ raises the loss by exactly $1.0$, because $-\ln(e^{z_c}/S) = \ln(S) - z_c$.

In code, huge logits like `1000` overflow `exp(1000)` to infinity. Subtracting `max(logits)` before exponentiating leaves the probabilities mathematically identical ($e^{z_k - m} / \sum_j e^{z_j - m}$ cancels $e^{-m}$ from top and bottom):

```python
import math

def softmax_ce(logits, true_idx):
    shift = max(logits)
    exps = [math.exp(z - shift) for z in logits]
    total = sum(exps)
    probs = [e / total for e in exps]
    loss = -math.log(probs[true_idx])
    return probs, loss

probs, loss = softmax_ce([1.5, 0.5, -0.5], 0)
print("probs:", [round(p, 4) for p in probs], "sum:", round(sum(probs), 4))
print("loss: ", round(loss, 4))
```

Running this prints:

```text
probs: [0.6652, 0.2447, 0.09] sum: 1.0
loss:  0.4076
```

In the widget below, type `1.5, 0.5, -0.5` and flip `True class` between `1`, `2`, and `3` to see the loss jump by exactly `1.0` each time. Then try `100, 99, 98` to verify the shift-invariance trick.

{{widget:softmax}}

:::check A 3-class model outputs identical logits $[0, 0, 0]$. What are its probabilities, and what is the cross-entropy loss no matter which class is true?
All three exponentials are $e^0 = 1$, summing to $3$, so every probability is $1/3 \approx 0.3333$. The cross-entropy loss is $-\ln(1/3) = \ln(3) \approx 1.0986$. That is the baseline loss of pure random guessing over 3 classes.
:::

{{pyq:M25Q2_6}}

{{pyq:M25Q2_4}}

{{pyq:J26Q2_10}}

## Gradient descent and backpropagation on a tiny network

Once a loss function scores how wrong a network is, training means adjusting every weight and bias $\theta$ to drive that loss down. **Gradient descent** follows the local slope downhill:

$$\theta \leftarrow \theta - \eta \frac{\partial \mathcal{L}}{\partial \theta}$$

Here $\eta > 0$ is the **learning rate**, which controls how big a step you take. If the slope $\frac{\partial \mathcal{L}}{\partial \theta}$ is positive, increasing $\theta$ makes the loss worse, so subtracting $\eta$ times the slope moves $\theta$ down to the left.

Take a quick 1D warm-up: $\mathcal{L}(\theta) = (\theta - 3)^2$, starting at $\theta = 0$ with $\eta = 0.2$. Its slope is $2(\theta - 3)$.
- Step 0: $\theta = 0$, $\mathcal{L} = 9.0000$, slope $= -6.0$. Update: $\theta = 0 - 0.2(-6.0) = 1.2$.
- Step 1: $\theta = 1.2$, $\mathcal{L} = 3.2400$, slope $= -3.6$. Update: $\theta = 1.2 - 0.2(-3.6) = 1.92$.
- Step 2: $\theta = 1.92$, $\mathcal{L} = 1.1664$, slope $= -2.16$. Update: $\theta = 1.92 - 0.2(-2.16) = 2.352$.
- Step 3: $\theta = 2.352$, $\mathcal{L} = 0.4199$.

Each step moves closer to $\theta = 3$ and shrinks the loss.

In a multi-layer network, **backpropagation** is just the chain rule organised right-to-left so we compute $\frac{\partial \mathcal{L}}{\partial \theta}$ for *every* weight and bias in one backward sweep, reusing intermediate values saved during the forward pass.

### Worked example: one full step on a 1-1-1 sigmoid network

Build the smallest network that still has a hidden layer: one input $x$, one sigmoid hidden unit $h = \sigma(z_1)$, one sigmoid output $\hat{y} = \sigma(z_2)$, and half squared-error loss $\mathcal{L} = \frac{1}{2}(\hat{y} - t)^2$ (the $\frac{1}{2}$ cancels the $2$ when differentiating).

Set $x = 1.0$, true target $t = 1.0$, initial weights $w_1 = 0.5, b_1 = 0.0, w_2 = -0.5, b_2 = 0.5$, and learning rate $\eta = 0.5$.

**Forward pass (left to right):**
1. $z_1 = w_1 x + b_1 = (0.5)(1.0) + 0.0 = 0.5000$
2. $h = \sigma(0.5) = 1/(1 + e^{-0.5}) \approx 0.622459$
3. $z_2 = w_2 h + b_2 = (-0.5)(0.622459) + 0.5 \approx 0.188770$
4. $\hat{y} = \sigma(0.188770) \approx 0.547053$
5. $\mathcal{L} = \frac{1}{2}(0.547053 - 1.0)^2 = \frac{1}{2}(-0.452947)^2 \approx 0.102581$

**Backward pass (right to left):**
1. Loss with respect to output: $\frac{\partial \mathcal{L}}{\partial \hat{y}} = \hat{y} - t = 0.547053 - 1.0 = -0.452947$.
2. Output sigmoid slope: $\frac{\partial \hat{y}}{\partial z_2} = \hat{y}(1 - \hat{y}) = 0.547053 \times 0.452947 \approx 0.247786$.
3. Chain rule to $z_2$: $\frac{\partial \mathcal{L}}{\partial z_2} = (-0.452947)(0.247786) \approx -0.112234$.
4. Output-layer parameter gradients (since $z_2 = w_2 h + b_2$):
   - $\frac{\partial \mathcal{L}}{\partial w_2} = \frac{\partial \mathcal{L}}{\partial z_2} \cdot h = (-0.112234)(0.622459) \approx -0.069861$
   - $\frac{\partial \mathcal{L}}{\partial b_2} = \frac{\partial \mathcal{L}}{\partial z_2} \cdot 1 = -0.112234$
5. Push the gradient into the hidden unit: $\frac{\partial \mathcal{L}}{\partial h} = \frac{\partial \mathcal{L}}{\partial z_2} \cdot w_2 = (-0.112234)(-0.5) \approx +0.056117$.
6. Hidden sigmoid slope: $\frac{\partial h}{\partial z_1} = h(1 - h) = 0.622459 \times 0.377541 \approx 0.235004$.
7. Chain rule to $z_1$: $\frac{\partial \mathcal{L}}{\partial z_1} = (0.056117)(0.235004) \approx +0.013188$.
8. Hidden-layer parameter gradients (since $z_1 = w_1 x + b_1$):
   - $\frac{\partial \mathcal{L}}{\partial w_1} = \frac{\partial \mathcal{L}}{\partial z_1} \cdot x = (0.013188)(1.0) = +0.013188$
   - $\frac{\partial \mathcal{L}}{\partial b_1} = \frac{\partial \mathcal{L}}{\partial z_1} \cdot 1 = +0.013188$

<figure><svg viewBox="0 0 700 225" role="img" aria-label="Forward pass values from input x through hidden unit h and output y-hat to loss L, with chain-rule gradients flowing backward underneath.">
<defs>
<marker id="nets-fwd" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#7fd6e0"/></marker>
<marker id="nets-bwd" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/></marker>
</defs>
<text x="350" y="26" text-anchor="middle" fill="#7fd6e0" font-size="15" font-weight="600" font-family="inherit">Forward pass (left to right)</text>
<line x1="76" y1="86" x2="128" y2="86" stroke="#7fd6e0" stroke-width="2" marker-end="url(#nets-fwd)"/>
<line x1="208" y1="86" x2="256" y2="86" stroke="#7fd6e0" stroke-width="2" marker-end="url(#nets-fwd)"/>
<line x1="336" y1="86" x2="386" y2="86" stroke="#7fd6e0" stroke-width="2" marker-end="url(#nets-fwd)"/>
<line x1="466" y1="86" x2="516" y2="86" stroke="#7fd6e0" stroke-width="2" marker-end="url(#nets-fwd)"/>
<line x1="596" y1="86" x2="626" y2="86" stroke="#7fd6e0" stroke-width="2" marker-end="url(#nets-fwd)"/>
<rect x="20" y="60" width="54" height="52" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="1.8"/>
<text x="47" y="83" text-anchor="middle" fill="#eeedf3" font-size="15" font-family="inherit">x</text>
<text x="47" y="102" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">1.0</text>
<rect x="132" y="60" width="74" height="52" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="1.8"/>
<text x="169" y="83" text-anchor="middle" fill="#eeedf3" font-size="15" font-family="inherit">z1</text>
<text x="169" y="102" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">0.50</text>
<rect x="260" y="60" width="74" height="52" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="1.8"/>
<text x="297" y="83" text-anchor="middle" fill="#eeedf3" font-size="15" font-family="inherit">h</text>
<text x="297" y="102" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">0.622</text>
<rect x="390" y="60" width="74" height="52" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="1.8"/>
<text x="427" y="83" text-anchor="middle" fill="#eeedf3" font-size="15" font-family="inherit">z2</text>
<text x="427" y="102" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">0.189</text>
<rect x="520" y="60" width="74" height="52" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="1.8"/>
<text x="557" y="83" text-anchor="middle" fill="#eeedf3" font-size="15" font-family="inherit">y_hat</text>
<text x="557" y="102" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">0.547</text>
<rect x="630" y="60" width="56" height="52" rx="10" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="658" y="83" text-anchor="middle" fill="#eeedf3" font-size="15" font-family="inherit">L</text>
<text x="658" y="102" text-anchor="middle" fill="#c4b2ff" font-size="15" font-family="inherit">0.103</text>
<text x="102" y="53" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">w1,b1</text>
<text x="232" y="53" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">sig</text>
<text x="361" y="53" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">w2,b2</text>
<text x="491" y="53" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">sig</text>
<text x="611" y="53" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">MSE</text>
<line x1="654" y1="152" x2="562" y2="152" stroke="#c4b2ff" stroke-width="2" marker-end="url(#nets-bwd)"/>
<line x1="552" y1="152" x2="432" y2="152" stroke="#c4b2ff" stroke-width="2" marker-end="url(#nets-bwd)"/>
<line x1="422" y1="152" x2="302" y2="152" stroke="#c4b2ff" stroke-width="2" marker-end="url(#nets-bwd)"/>
<line x1="292" y1="152" x2="174" y2="152" stroke="#c4b2ff" stroke-width="2" marker-end="url(#nets-bwd)"/>
<text x="606" y="176" text-anchor="middle" fill="#c4b2ff" font-size="15" font-family="inherit">-0.453</text>
<text x="492" y="176" text-anchor="middle" fill="#c4b2ff" font-size="15" font-family="inherit">-0.112</text>
<text x="362" y="176" text-anchor="middle" fill="#c4b2ff" font-size="15" font-family="inherit">+0.056</text>
<text x="232" y="176" text-anchor="middle" fill="#c4b2ff" font-size="15" font-family="inherit">+0.013</text>
<text x="350" y="206" text-anchor="middle" fill="#c4b2ff" font-size="15" font-weight="600" font-family="inherit">Backward pass: dL/dy_hat, dL/dz2, dL/dh, dL/dz1 (right to left)</text>
</svg><figcaption>Backpropagation reuses the numbers saved during the forward pass. Each backward step multiplies the arriving gradient by the local slope of one box.</figcaption></figure>

**Update every parameter** using $\theta \leftarrow \theta - 0.5 \cdot \text{grad}$:
- $w_1 \leftarrow 0.5 - 0.5(0.013188) = 0.493406$
- $b_1 \leftarrow 0.0 - 0.5(0.013188) = -0.006594$
- $w_2 \leftarrow -0.5 - 0.5(-0.069861) = -0.465069$
- $b_2 \leftarrow 0.5 - 0.5(-0.112234) = 0.556117$

**Check that it actually worked** by running one forward pass with the updated parameters:
$z_1 = 0.486812$, $h = 0.619355$, $z_2 = 0.268074$, $\hat{y} = 0.566620$, and $\mathcal{L} = 0.093909$. The prediction moved closer to $1.0$ (from $0.547$ to $0.567$) and the loss dropped from $0.1026$ to $0.0939$. Notice also why $w_1$ shifted *down*: because $w_2 = -0.5$ was negative, lowering $h$ made $z_2$ larger and pushed $\hat{y}$ upward toward $1.0$.

When the output layer uses **softmax with cross-entropy** instead of sigmoid with MSE, the combined gradient with respect to the logits $z^{(2)}$ simplifies cleanly to predicted probabilities minus one-hot true label:

$$\frac{\partial \mathcal{L}}{\partial z^{(2)}} = \hat{y} - y$$

For our earlier logits $[1.5, 0.5, -0.5]$ with true class 1 ($y = [1, 0, 0]$), that gradient is $[0.665241 - 1,\; 0.244728,\; 0.090031] = [-0.334759,\; 0.244728,\; 0.090031]$. It pushes the true class's logit up and the wrong classes' logits down.

:::check In the 1-1-1 sigmoid example, suppose the hidden pre-activation had been $z_1 = 4.0$ instead of $0.5$. Roughly how much weaker would the hidden weight gradient be?
At $z_1 = 4.0$, $\sigma(4) \approx 0.9820$ and $\sigma'(4) \approx 0.0177$. Compare that with $\sigma'(0.5) \approx 0.2350$: the local slope shrinks by more than a factor of $13$, choking the gradient reaching $w_1$ and $b_1$.
:::

## Why a hard threshold breaks learning

We now have every piece needed to answer a classic trap question. Suppose you build a classifier with a **hard threshold** ($f(z) = 1$ if $z \ge 0$, else $0$) in the hidden layer, and a softmax + cross-entropy layer on top. You initialise the hidden weights $W^{(1)}$ and biases $b^{(1)}$ randomly from a standard Gaussian $\mathcal{N}(0, 1)$, and run gradient descent. What goes wrong?

Trace the chain rule backwards from the loss $\mathcal{L}$:

1. **The output layer trains normally.** For softmax + cross-entropy, $\frac{\partial \mathcal{L}}{\partial z^{(2)}} = \hat{y} - y$ is generally non-zero, so the gradients for $W^{(2)}$ and $b^{(2)}$ are non-zero and those weights update cleanly.
2. **The hidden activation kills the signal.** The hard threshold is flat everywhere except at its jump:
   $$f'(z) = \begin{cases} 0, & z \ne 0 \\ \text{undefined}, & z = 0 \end{cases}$$
3. **Continuous random init avoids $z = 0$.** Because $W^{(1)}$ and $b^{(1)}$ are drawn from a continuous Gaussian $\mathcal{N}(0, 1)$, the probability that any hidden pre-activation $z_j^{(1)} = (W^{(1)} x + b^{(1)})_j$ lands on *exact* $0.000\ldots$ is zero.
4. **Multiplication by zero freezes the hidden layer.** As backpropagation passes the error into the hidden layer, the chain rule multiplies element-wise ($\odot$) by $f'(z^{(1)})$:
   $$\frac{\partial \mathcal{L}}{\partial z^{(1)}} = \Bigl((W^{(2)})^\top (\hat{y} - y)\Bigr) \odot f'(z^{(1)}) = \mathbf{0}$$
   Therefore $\frac{\partial \mathcal{L}}{\partial W^{(1)}} = \mathbf{0}$ and $\frac{\partial \mathcal{L}}{\partial b^{(1)}} = \mathbf{0}$.

The **output layer does learn**, acting as a plain linear (softmax) classifier sitting on top of fixed random binary features. The **hidden layer never learns**: its weights stay frozen at their random initial values forever.

:::check Compare a network with a hard threshold hidden layer against one with a sigmoid hidden layer when both start with $\mathcal{N}(0, 1)$ weights. Which weights move after step 1?
In the hard-threshold network, only the output layer ($W^{(2)}, b^{(2)}$) moves; the hidden layer ($W^{(1)}, b^{(1)}$) gets exact zero gradients. In the sigmoid network, $\sigma'(z)$ is strictly positive for every finite $z$, so both layers update.
:::

{{pyq:D23Q2_8}}

## Local minima, global minima, and saddle points

Because hidden layers compose non-linear activations, a neural network's loss surface $\mathcal{L}(\theta)$ is **non-convex**: instead of one neat bowl with a single bottom, it forms a rugged landscape of hills, narrow valleys, flat plateaus, and dips of different depths.

- A **local minimum** $\theta^*$ satisfies $\mathcal{L}(\theta^*) \le \mathcal{L}(\theta)$ only inside a small neighbourhood around $\theta^*$. You can walk uphill in every immediate direction, even though a much lower valley exists somewhere else.
- A **global minimum** $\theta_{\text{glob}}$ satisfies $\mathcal{L}(\theta_{\text{glob}}) \le \mathcal{L}(\theta)$ across the *entire* parameter space. Every global minimum is also a local minimum, but most local minima sit higher than the global optimum.
- A **saddle point** curves upward in some directions and downward in others, while having zero slope right at the point itself (like the centre of a horse's saddle). In very high-dimensional deep networks, training stalls far more often near flat plateaus and saddle points than inside poor local minima.

Plain gradient descent looks only at the slope right under its feet. Whenever $\nabla \mathcal{L}(\theta) \approx 0$, updates shrink to nothing and the optimiser gets stuck.

<figure><svg viewBox="0 0 700 250" role="img" aria-label="A non-convex loss curve plotting loss L against parameter theta, marking a shallow local minimum, a flat plateau or saddle region, a ball rolling with momentum, and the lower global minimum.">
<defs><marker id="nets-mom" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#7fd6e0"/></marker></defs>
<line x1="56" y1="204" x2="626" y2="204" stroke="#9691a5" stroke-width="1.5"/>
<line x1="56" y1="204" x2="56" y2="30" stroke="#9691a5" stroke-width="1.5"/>
<text x="636" y="209" fill="#bebaca" font-size="15" font-family="inherit">theta</text>
<text x="56" y="22" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">L</text>
<path d="M 76 58 C 115 64, 130 144, 178 144 C 216 144, 232 102, 270 102 C 304 102, 318 102, 344 102 C 384 102, 412 184, 464 184 C 516 184, 558 80, 610 60" fill="none" stroke="#c4b2ff" stroke-width="3"/>
<circle cx="178" cy="144" r="6" fill="#24222e" stroke="#eeedf3" stroke-width="2"/>
<text x="178" y="176" text-anchor="middle" fill="#eeedf3" font-size="15" font-family="inherit">local min</text>
<line x1="178" y1="150" x2="178" y2="160" stroke="#9691a5" stroke-width="1.2"/>
<circle cx="164" cy="131" r="8" fill="#7fd6e0"/>
<path d="M 176 128 Q 208 98, 240 90" fill="none" stroke="#7fd6e0" stroke-width="2.2" stroke-dasharray="5 4" marker-end="url(#nets-mom)"/>
<text x="205" y="46" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">momentum / noise</text>
<text x="205" y="65" text-anchor="middle" fill="#7fd6e0" font-size="15" font-family="inherit">helps escape</text>
<line x1="274" y1="92" x2="342" y2="92" stroke="#9691a5" stroke-width="1.5" stroke-dasharray="4 3"/>
<text x="336" y="76" text-anchor="middle" fill="#bebaca" font-size="15" font-family="inherit">plateau / saddle</text>
<circle cx="464" cy="184" r="6" fill="#7fd6e0" stroke="#eeedf3" stroke-width="1.5"/>
<text x="464" y="232" text-anchor="middle" fill="#7fd6e0" font-size="15" font-weight="600" font-family="inherit">global min</text>
<line x1="464" y1="190" x2="464" y2="213" stroke="#7fd6e0" stroke-width="1.2"/>
</svg><figcaption>A non-convex loss surface has shallow valleys (local minima), flat stretches (plateaus and, in higher dimensions, saddle points), and a lowest overall valley (the global minimum).</figcaption></figure>

Six practical techniques keep training from getting trapped in poor valleys or flat spots:

1. **Momentum and adaptive optimisers (SGD with momentum, RMSprop, Adam):** keep a running velocity so updates coast straight across flat stretches and over small lips instead of halting the moment the local slope hits zero. Adaptive methods also scale step sizes per parameter to handle steep narrow ravines.
2. **Mini-batch SGD noise:** computing gradients on small random batches adds healthy jitter that bounces parameters out of sharp, shallow local minima and away from saddle points.
3. **Careful initialisation and random restarts:** Xavier or He initialisation starts weights in regions with well-scaled gradients; running multiple random seeds and keeping the lowest validation loss guards against a bad start.
4. **Learning-rate schedules and warm restarts:** start with a larger step size to explore broadly, decay it to settle inside a wide valley, or raise it periodically (cosine annealing with warm restarts, similar in spirit to simulated annealing) to jump out of narrow traps.
5. **Regularisation:** dropout and weight decay discourage brittle, overly sharp minima.
6. **Architectural smoothing:** batch normalisation and residual connections flatten steep cliffs and reduce poorly behaved critical points.

:::check Is a global minimum also a local minimum? Is a local minimum always a global minimum?
Yes to the first, no to the second. If a point is at least as low as every point in the entire space, it is automatically at least as low as its immediate neighbours. The reverse fails whenever a deeper valley exists elsewhere.
:::

{{pyq:D23F_5}}

### Where this first landed in speech: the DNN-HMM hybrid

These building blocks powered the first deep-learning breakthrough in automatic speech recognition: the **DNN-HMM hybrid**. Instead of throwing away the HMM from [Hidden Markov models](learn-hmm.html) and [Building a classic speech recogniser](learn-asr.html), researchers kept the HMM states, pronunciation lexicon, and language model, and swapped out only the GMM emission scorer for a deep feed-forward network trained with **softmax and categorical cross-entropy**.

Given a stacked window of acoustic frames $x$ (such as log-mel or MFCC features with neighbouring left and right context frames), the DNN predicts the posterior probability $P(s \mid x)$ of each HMM senone (tied triphone state) $s$. Because the HMM decoder needs a scaled acoustic likelihood $P(x \mid s)$, Bayes' rule converts the network's output right before feeding it into Viterbi:

$$\frac{P(s \mid x)}{P(s)} \propto P(x \mid s)$$

where $P(s)$ is the class prior counted from training alignments. That one drop-in swap kept all of the timing machinery of the HMM while replacing rigid bell curves with learned, non-linear boundaries. The next lesson introduces **convolutional layers**, which read time-frequency patterns directly instead of flattening every context window into one giant vector.

## What gets asked

This table covers **six end terms and seven quizzes**. That is a small sample, and neural network basics carry **0 of 50 marks** in the two most recent end terms (May 2025 and January 2026) versus **20 of 160 marks** in the four older end terms (2022 and 2023) plus **30 marks** across the seven quiz papers, so treat this as a snapshot of past papers rather than a prediction of future exams.

| Question pattern | Where it appeared | Marks |
|---|---|---:|
| Local vs global minima and how to escape them | Sep 2023 end term (morning); Jan 2023 end term (afternoon); Sep 2022 end term | 2, 3, 3 |
| Testing whether a function is a valid activation | Sep 2023 end term (afternoon); Jan 2023 end term (afternoon); Sep 2022 end term | 2, 3, 3 |
| Building a logic gate (NAND or XOR) with an MLP | Sep 2023 Quiz 2; Sep 2022 Quiz 2 | 5, 5 |
| Sigmoid neuron calculation and slope by hand | May 2025 Quiz 2 | 3 |
| Softmax probabilities and cross-entropy loss by hand | May 2025 Quiz 2 | 3 |
| Why networks need non-linear activations | Sep 2023 end term (afternoon); May 2025 Quiz 2 | 2, 1 |
| Deriving the sigmoid derivative | Sep 2023 Quiz 2; Sep 2022 Quiz 2 | 3, 3 |
| Derivative of tanh | Jan 2023 end term (afternoon); Sep 2022 end term | 1, 1 |
| Cross-entropy loss from given token probabilities | Jan 2026 Quiz 2 | 1 |
| Choosing a loss function for phoneme classification | May 2025 Quiz 2 | 1 |
| Why a hard threshold stops hidden-layer learning | Sep 2023 Quiz 2 | 2 |
| Linear separability (true or false with reason) | Sep 2022 Quiz 2 | 2 |
| Single perceptron firing check | Sep 2022 Quiz 2 | 1 |

## How to write the answer

### Building a logic gate with an MLP (5 marks)

1. **Read the activation rule and truth table carefully.** Copy the exact inequality (check whether $f(z) = 1$ is for $z \ge 0$ or $z < 0$) and verify that the rows match the named gate.
2. **State whether one neuron is enough.** Say whether the gate is linearly separable (AND, OR, NAND need 1 neuron) or not (XOR needs a 2-2-1 MLP combining two linear gates such as OR and NAND into AND).
3. **Write down the inequalities and pick weights and explicit biases.** Pick clean numbers so every row clears $0$ with a comfortable margin (such as $\pm 0.5$), never sitting right on $0$.
4. **Draw a clean diagram** labelling every neuron's gate, weight, and bias.
5. **Verify all four input rows in a truth table** showing $z$, the neuron output(s), and the target column side by side.

### Local vs global minima and how to avoid getting stuck (2 to 3 marks)

1. **Define local minimum** with $\mathcal{L}(\theta^*) \le \mathcal{L}(\theta)$ in a small neighbourhood of $\theta^*$.
2. **Define global minimum** with $\mathcal{L}(\theta_{\text{glob}}) \le \mathcal{L}(\theta)$ over the entire parameter space, and note that every global minimum is also local (but not the reverse).
3. **Explain why gradient descent stalls:** it uses only the local slope $\nabla \mathcal{L}(\theta)$, which vanishes in shallow dips, plateaus, and saddle points.
4. **List 4 to 5 concrete remedies** with one line each on *how* they help: momentum/Adam, mini-batch SGD noise, good initialisation and random restarts, learning-rate schedules/warm restarts, and regularisation or architectural smoothing (batch norm, residual connections).
5. **Add the saddle-point note:** in high-dimensional deep networks, flat saddle points stall training more often than true poor local minima.

## Do not lose marks here

- **Wrong:** Tanh's derivative is $f(z)(1 - f(z))$. **Right:** That is sigmoid's derivative. Tanh's derivative is $1 - f^2(z)$.
- **Wrong:** Cross-entropy loss when true class probability is $0.7$ equals $-\ln(1 - 0.7) = -\ln(0.3)$. **Right:** Cross-entropy plugs in the true class probability directly: $-\ln(0.7)$.
- **Wrong:** Cross-entropy uses $\log_{10}$. **Right:** Use the natural logarithm $\ln$ (unless a question specifies another base).
- **Wrong:** Sigmoid's derivative has a minus sign from differentiating $e^{-z}$. **Right:** Two minus signs cancel (power rule $-1$ times $-e^{-z}$), so $\sigma'(z) = \sigma(z)(1 - \sigma(z)) > 0$, peaking at $0.25$ at $z = 0$.
- **Wrong:** A hard threshold hidden layer freezes the entire network. **Right:** Only the hidden layer (and anything before it) gets zero gradients. A softmax + cross-entropy output layer still has gradient $\hat{y} - y$ and updates normally on fixed random binary features.
- **Wrong:** $f(x) = \min(0, x)$ is invalid because it is negative or has a corner at $0$. **Right:** It is valid (a mirrored ReLU); corners at a single point use a subgradient.
- **Wrong:** $f(x) = 0.2x + 1$ is valid for hidden layers because it is continuous and differentiable. **Right:** It is linear, so stacking layers collapses into one affine map (fine only as a regression output).
- **Wrong:** Phoneme classification uses binary cross-entropy because labels are $0$ or $1$. **Right:** Phonemes are mutually exclusive classes whose probabilities must sum to $1$, so use **categorical (softmax) cross-entropy**.
- **Wrong:** Sketching a parabola like $0.2x^2 + x + 1$ with its minimum at $x = 0$. **Right:** Find the vertex with $x = -b/(2a)$ first (for $0.25x^2 - x + 1$, the vertex is at $(2, 0)$).
- **Wrong:** Dropping biases in a perceptron gate problem. **Right:** Without bias, $(0,0)$ always gives $z = 0$, which fires whenever the rule uses $z \ge 0$.

## Quick recap

- A single perceptron computes $z = w^T x + b$ and draws one flat hyperplane, so it can solve AND, OR, and NAND but never XOR.
- XOR needs a hidden layer (a 2-2-1 MLP combining two lines such as OR and NAND into AND) to separate opposite corners.
- Without non-linear activations, any stack of linear layers collapses mathematically into a single affine transformation $W'x + b'$.
- Sigmoid has derivative $y(1-y)$ (peak $0.25$), tanh has $1 - y^2$ (peak $1$), and ReLU has slope $1$ for $z > 0$ and $0$ for $z < 0$.
- To judge a candidate activation, check non-linearity, continuity, differentiability almost everywhere, and practical slope behaviour (watch for jumps, flat regions, periodicity, and unbounded growth).
- Softmax turns logits into positive probabilities summing to $1$ (subtracting $\max(z)$ prevents overflow without changing outputs); categorical cross-entropy computes $-\ln(p_{\text{true}})$.
- Backpropagation applies the chain rule right-to-left, reusing saved forward values; softmax + cross-entropy yields the clean output gradient $\hat{y} - y$.
- A hard threshold in a hidden layer has zero derivative everywhere except at exact $0$ (avoided almost surely under continuous Gaussian init), freezing hidden weights while leaving the softmax output layer to train.
- Non-convex loss surfaces contain local minima, global minima, and saddle points; momentum, Adam, mini-batch noise, random restarts, learning-rate schedules, and architectural smoothing help escape them.
- The DNN-HMM hybrid replaced GMM emissions with phoneme posteriors from a softmax + cross-entropy network, divided by class priors $P(s)$ before entering the HMM Viterbi decoder.

## Key terms

- **Perceptron**: A single neuron that takes a weighted sum of inputs plus a bias and passes it through a threshold rule to output 0 or 1.
- **Weight**: A learned multiplier attached to one neuron input that controls its strength and sign.
- **Bias**: A learned scalar offset added to a neuron's weighted sum so its decision boundary need not pass through the origin.
- **Pre-activation**: The raw weighted sum plus bias $z = w^T x + b$ before applying the activation function.
- **Linearly separable**: A dataset or gate whose two classes can be separated completely by a single straight line or flat hyperplane.
- **Multi-layer perceptron (MLP)**: A feed-forward neural network with one or more hidden layers of non-linear neurons feeding an output layer.
- **Activation function**: A non-linear function applied element-wise to each neuron's pre-activation so stacked layers can model curved boundaries.
- **Sigmoid**: The smooth S-shaped function $\sigma(z) = 1/(1 + e^{-z})$ mapping real numbers into $(0, 1)$ with derivative $\sigma(z)(1 - \sigma(z))$.
- **Tanh**: The zero-centred S-shaped function mapping real numbers into $(-1, 1)$ with derivative $1 - \tanh^2(z)$.
- **ReLU**: The rectified linear unit $\max(0, z)$, which outputs zero for negative inputs and passes positive inputs unchanged.
- **Saturation**: The flat tail region of sigmoid or tanh where the output barely changes and the derivative approaches zero.
- **Dying ReLU**: A ReLU neuron whose pre-activation stays negative on all inputs so its slope remains zero and it stops updating.
- **Logit**: A raw, unnormalised real-valued class score output by a network's final linear layer before softmax.
- **Softmax**: The function $e^{z_k} / \sum_j e^{z_j}$ that converts a vector of logits into positive probabilities summing to 1.
- **Categorical cross-entropy**: The multi-class loss $-\ln(p_c)$ that penalises low probability on the single true class $c$.
- **Gradient descent**: An optimisation rule $\theta \leftarrow \theta - \eta \nabla \mathcal{L}(\theta)$ that steps parameters downhill in the direction that reduces the loss.
- **Backpropagation**: The right-to-left application of the chain rule that computes the loss gradient for every weight and bias efficiently.
- **Local minimum**: A parameter point whose loss is no higher than nearby points, even though a lower value may exist elsewhere.
- **Global minimum**: A parameter point achieving the lowest loss value across the entire parameter space.
- **Saddle point**: A zero-gradient point where the loss curves upward in some directions and downward in others.

A phone hears one second of someone saying "speech" and has to turn that burst of air pressure into written text, then read text back aloud, and even tell who spoke. Every later page uses the same small handful of mathematical tools to do that job: logs, sums, vectors, matrices, slopes, probabilities, bell curves, bits, and spinning arrows. None of them require university maths, and none of them are meant to be memorised as bare symbols. This page is your reference toolbox, with one short section and one speech-flavoured worked example for each tool, plus a method for reading any formula you have never seen before.

:::pre Before you start
- Basic arithmetic with fractions, decimals, and negative numbers.
- Comfort reading simple Python loops and lists.
- Remembering what an $x$-$y$ graph and a right-angled triangle look like from school.
:::

## Powers, natural logs, and bits

Speech systems constantly multiply probabilities together, one for every tiny slice of sound. Suppose a single slice has probability $0.2$. Over $20$ slices, the product is $0.2^{20} \approx 1.05 \times 10^{-14}$, already fourteen places past the decimal point. Over a few hundred slices, a standard computer rounds the product down to exact zero, and all information vanishes.

A **logarithm** solves this by turning multiplication into addition. Think of a ruler marked in steps of multiplying by $10$: step $1$ is $10$, step $2$ is $100$, step $3$ is $1{,}000$. Moving two steps and then one more lands on step $3$, because $100 \times 10 = 1{,}000$ becomes $2 + 1 = 3$.

The **exponential** $e^x$ grows using the special number $e \approx 2.7183$. The **natural logarithm** $\ln(y)$ is its reverse: it answers "what power of $e$ gives $y$?" In speech courses, an unmarked $\log$ usually means $\ln$ unless a base such as $2$ or $10$ is written. Here are the three rules you actually use:

$$\ln(a \cdot b) = \ln a + \ln b, \qquad \ln\!\left(\frac{a}{b}\right) = \ln a - \ln b, \qquad \ln(a^k) = k \ln a$$

Turning products into sums brings two advantages. First, small probabilities become moderate negative numbers that never round to zero. Second, $\ln$ always rises from left to right: if $a > b > 0$, then $\ln a > \ln b$. That means the winning word or path after taking logs is the exact same winner as before. Note that $\ln(1) = 0$, every probability between $0$ and $1$ gives a negative log, and $\ln(0)$ is undefined ($-\infty$).

Take three consecutive sound slices with probabilities $0.5$, $0.2$, and $0.4$:

- Direct product: $0.5 \times 0.2 \times 0.4 = 0.04$.
- Log values: $\ln(0.5) \approx -0.6931$, $\ln(0.2) \approx -1.6094$, $\ln(0.4) \approx -0.9163$.
- Add them: $-0.6931 + (-1.6094) + (-0.9163) = -3.2189$.
- Check: $\ln(0.04) \approx -3.2189$, and $e^{-3.2189} \approx 0.04$.

In Python, watch a product collapse to zero while its sum of logs stays completely readable:

```python
import math
p = 0.1
print("Product of 325 steps:", p ** 325)
print("Sum of logs of 325 steps:", round(325 * math.log(p), 2))
print("Sum of logs of 1000 steps:", round(1000 * math.log(p), 2))
```

```text
Product of 325 steps: 0.0
Sum of logs of 325 steps: -748.34
Sum of logs of 1000 steps: -2302.59
```

:::check You have two sound slices with probabilities $0.25$ and $0.5$. Compute $\ln(0.25 \times 0.5)$ by adding logs, using $\ln(0.5) \approx -0.6931$.
Since $0.25 = 0.5^2$, $\ln(0.25) = 2 \ln(0.5) \approx -1.3863$. Adding gives $-1.3863 + (-0.6931) = -2.0794$, which equals $\ln(0.125)$.
:::

### Log base 2 counts bits

When speech is compressed into discrete symbols for storage or transmission, you need to know how many binary digits (zeros and ones, called **bits**) one symbol costs. One bit picks between $2$ choices. Two bits pick between $2^2 = 4$ choices. Three bits pick between $2^3 = 8$ choices.

The **log base 2**, written $\log_2(K)$, answers the reverse question: "how many yes-or-no questions do I need to pick one item out of $K$?" If a sound dictionary (later called a codebook) holds $K = 1{,}024$ entries, then:

$$\log_2(1{,}024) = 10 \text{ bits}$$

because $2^{10} = 1{,}024$. If $K$ is not a neat power of $2$, say $K = 1{,}000$, then $\log_2(1{,}000) \approx 9.97$ bits on average; to give every entry its own fixed-length binary label, you round up to $10$ bits. (Audio loudness and the mel frequency scale also use base $10$, written $\log_{10}$, where every step of $1$ means ten times larger.)

:::check A codec stores a table of $64$ sound shapes. How many bits label one entry? If it doubles the table to $128$ entries, how many extra bits does each label need?
Since $2^6 = 64$, one entry needs $\log_2(64) = 6$ bits. Doubling the table to $128$ entries adds just $1$ extra bit ($2^7 = 128$, so $7$ bits).
:::

## Sums and products with sigma and pi

Writing $x_1 + x_2 + x_3 + \cdots + x_{400}$ for every slice of a sound clip would fill the page. You need compact shorthand for "loop over a list and add" and "loop over a list and multiply".

Think of $\sum$ (capital Greek **sigma**) as a Python `for` loop that adds into a running total, and $\prod$ (capital Greek **pi**) as a `for` loop that multiplies into a running product.

$$\sum_{t=1}^{T} x_t = x_1 + x_2 + \cdots + x_T \qquad \text{and} \qquad \prod_{t=1}^{T} p_t = p_1 \cdot p_2 \cdots p_T$$

Read the three parts of $\sum_{t=1}^{T} x_t$ in order:

- The **index** $t=1$ underneath says where the loop variable starts.
- The upper limit $T$ on top says where it stops (inclusive).
- The expression $x_t$ on the right says what to add during each step.

Sometimes you see a **double sum** such as $\sum_{t=1}^{2}\sum_{k=1}^{3} M_{t,k}$. That is a nested loop: pick $t=1$ and add across $k=1,2,3$, then pick $t=2$ and add across $k=1,2,3$. Also notice a useful rule for products inside logs:

$$\ln\!\left(\prod_{t=1}^{T} p_t\right) = \sum_{t=1}^{T} \ln p_t$$

Work three tiny examples by hand:

1. **Weighted energy sum.** Three frequency bands have energies $e = [0.5, 2.0, 1.5]$ and weights $w = [0.2, 0.5, 0.3]$.
   $$\sum_{k=1}^{3} w_k e_k = 0.2(0.5) + 0.5(2.0) + 0.3(1.5) = 0.10 + 1.00 + 0.45 = 1.55$$
2. **Double sum over a table.** Two time frames and three bins hold energies $M = \begin{bmatrix} 1 & 2 & 0 \\ 3 & 1 & 2 \end{bmatrix}$.
   $$\sum_{t=1}^{2}\sum_{k=1}^{3} M_{t,k} = (1 + 2 + 0) + (3 + 1 + 2) = 3 + 6 = 9$$
3. **Product of probabilities.** Three frames have scores $p = [0.8, 0.5, 0.9]$.
   $$\prod_{t=1}^{3} p_t = 0.8 \times 0.5 \times 0.9 = 0.36$$

In Python, `sum` and `math.prod` match those two symbols directly:

```python
import math
probs = [0.8, 0.5, 0.9]
total = sum(probs)
joint = math.prod(probs)
print("sum:", total, "prod:", round(joint, 4))
```

```text
sum: 2.2 prod: 0.36
```

:::check Evaluate $\sum_{t=1}^{3} (2t - 1)$ by writing out every term.
Plug in $t=1, 2, 3$: $(2\cdot 1 - 1) + (2\cdot 2 - 1) + (2\cdot 3 - 1) = 1 + 3 + 5 = 9$.
:::

## Vectors, length, and dot product

A single sound frame cannot be described by one number. You measure its loudness in low, middle, and high frequency bands at the same time, producing an ordered list of numbers. Without a way to compare two lists, you cannot tell whether two frames sound like the same vowel.

A **vector** is an ordered list of numbers written in brackets, like $a = [3, 1]$ or as a column $\begin{bmatrix} 3 \\ 1 \end{bmatrix}$. Geometrically, it is an arrow from the origin $(0, 0)$ to the point $(3, 1)$.

Two operations do most of the work in speech processing. First, the **length** (or **norm**, written $\lVert a \rVert$) comes straight from Pythagoras' theorem: square each entry, add them, and take the square root.

$$\lVert a \rVert = \sqrt{\sum_{i=1}^{d} a_i^2}$$

Second, the **dot product** of two vectors of the same length multiplies matching positions and adds the results:

$$a \cdot b = a^\top b = \sum_{i=1}^{d} a_i b_i$$

Here the small $\top$ stands for **transpose** (turning a column into a row, explained in the next section). The dot product has a geometric meaning: $a \cdot b = \lVert a \rVert\,\lVert b \rVert \cos\theta$, where $\theta$ is the angle between the two arrows. Because $\cos 0^\circ = 1$, $\cos 90^\circ = 0$, and $\cos 180^\circ = -1$, dividing out the lengths gives **cosine similarity**:

$$\cos\theta = \frac{a \cdot b}{\lVert a \rVert\,\lVert b \rVert}$$

Cosine similarity stays between $-1$ and $+1$. It ignores how long the arrows are (for example, how loud a speaker talks) and measures only whether they point in the same direction. Later, speaker verification compares two voice prints this exact way.

<figure><svg viewBox="0 0 700 320" role="img" aria-label="Two-dimensional vectors a=(3,1), b=(2,2), and c=(-1,3) showing a small angle between a and b and a right angle between a and c" xmlns="http://www.w3.org/2000/svg"><defs><marker id="foundations-arr-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#c4b2ff"/></marker><marker id="foundations-arr-acc2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#7fd6e0"/></marker><marker id="foundations-arr-txt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#eeedf3"/></marker></defs><line x1="71.0" y1="280.0" x2="71.0" y2="56.4" stroke="#4b475c" stroke-width="1" stroke-dasharray="2,4"/><line x1="123.0" y1="280.0" x2="123.0" y2="56.4" stroke="#4b475c" stroke-width="1" stroke-dasharray="2,4"/><line x1="175.0" y1="280.0" x2="175.0" y2="56.4" stroke="#4b475c" stroke-width="1" stroke-dasharray="2,4"/><line x1="227.0" y1="280.0" x2="227.0" y2="56.4" stroke="#4b475c" stroke-width="1" stroke-dasharray="2,4"/><line x1="279.0" y1="280.0" x2="279.0" y2="56.4" stroke="#4b475c" stroke-width="1" stroke-dasharray="2,4"/><line x1="331.0" y1="280.0" x2="331.0" y2="56.4" stroke="#4b475c" stroke-width="1" stroke-dasharray="2,4"/><line x1="383.0" y1="280.0" x2="383.0" y2="56.4" stroke="#4b475c" stroke-width="1" stroke-dasharray="2,4"/><line x1="60.6" y1="280.0" x2="393.4" y2="280.0" stroke="#4b475c" stroke-width="1" stroke-dasharray="2,4"/><line x1="60.6" y1="228.0" x2="393.4" y2="228.0" stroke="#4b475c" stroke-width="1" stroke-dasharray="2,4"/><line x1="60.6" y1="176.0" x2="393.4" y2="176.0" stroke="#4b475c" stroke-width="1" stroke-dasharray="2,4"/><line x1="60.6" y1="124.0" x2="393.4" y2="124.0" stroke="#4b475c" stroke-width="1" stroke-dasharray="2,4"/><line x1="60.6" y1="72.0" x2="393.4" y2="72.0" stroke="#4b475c" stroke-width="1" stroke-dasharray="2,4"/><line x1="55.4" y1="228.0" x2="398.6" y2="228.0" stroke="#9691a5" stroke-width="1.6"/><line x1="175.0" y1="285.2" x2="175.0" y2="51.2" stroke="#9691a5" stroke-width="1.6"/><text x="392.6" y="248.0" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="end">x</text><text x="185.0" y="59.2" fill="#bebaca" font-size="15" font-family="inherit">y</text><circle cx="175" cy="228" r="3.5" fill="#eeedf3"/><path d="M 188.8,223.4 L 184.2,209.6 L 170.4,214.2" fill="none" stroke="#bebaca" stroke-width="1.5"/><path d="M 236.7,207.4 A 65.0,65.0 0 0 0 221.0,182.0" fill="none" stroke="#7fd6e0" stroke-width="1.6"/><text x="250.2" y="182.0" fill="#7fd6e0" font-size="15" font-family="inherit">26.6°</text><line x1="175" y1="228" x2="331.0" y2="176.0" stroke="#c4b2ff" stroke-width="3" marker-end="url(#foundations-arr-hi)"/><line x1="175" y1="228" x2="279.0" y2="124.0" stroke="#7fd6e0" stroke-width="3" marker-end="url(#foundations-arr-acc2)"/><line x1="175" y1="228" x2="123.0" y2="72.0" stroke="#eeedf3" stroke-width="2.6" marker-end="url(#foundations-arr-txt)"/><text x="339.0" y="182.0" fill="#c4b2ff" font-size="16" font-weight="600" font-family="inherit">a = (3, 1)</text><text x="289.0" y="120.0" fill="#7fd6e0" font-size="16" font-weight="600" font-family="inherit">b = (2, 2)</text><text x="111.0" y="78.0" fill="#eeedf3" font-size="16" font-weight="600" font-family="inherit" text-anchor="end">c = (-1, 3)</text><text x="149.0" y="204.0" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="end">90°</text><rect x="448" y="42" width="236" height="226" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/><text x="466" y="72" fill="#eeedf3" font-size="16" font-weight="600" font-family="inherit">Dot products with a</text><line x1="466" y1="84" x2="666" y2="84" stroke="#4b475c" stroke-width="1"/><text x="466" y="114" fill="#7fd6e0" font-size="15" font-weight="600" font-family="inherit">a · b = 3(2) + 1(2) = 8</text><text x="466" y="136" fill="#bebaca" font-size="15" font-family="inherit">Similar direction (cos = 0.89)</text><text x="466" y="176" fill="#eeedf3" font-size="15" font-weight="600" font-family="inherit">a · c = 3(-1) + 1(3) = 0</text><text x="466" y="198" fill="#bebaca" font-size="15" font-family="inherit">Perpendicular (cos = 0)</text><text x="466" y="236" fill="#c4b2ff" font-size="15" font-weight="600" font-family="inherit">Length of a = √10 ≈ 3.16</text><text x="466" y="256" fill="#bebaca" font-size="15" font-family="inherit">Note: a · a = 10 = |a|²</text></svg><figcaption>Dot product measures alignment. Vectors $a$ and $b$ point nearly the same way, giving a positive score. Vector $c$ sits at $90^\circ$ to $a$, giving zero.</figcaption></figure>

Compute with $a = [3, 1]$, $b = [2, 2]$, $c = [-1, 3]$, and $d = [-3, -1]$:

- Length of $a$: $\lVert a \rVert = \sqrt{3^2 + 1^2} = \sqrt{10} \approx 3.16$.
- Length of $b$: $\lVert b \rVert = \sqrt{2^2 + 2^2} = \sqrt{8} \approx 2.83$.
- Dot product $a \cdot b = 3(2) + 1(2) = 8$. Cosine similarity: $8 / (\sqrt{10}\sqrt{8}) = 8 / \sqrt{80} \approx 0.8944$ (about $26.6^\circ$). They point nearly the same way.
- Dot product $a \cdot c = 3(-1) + 1(3) = 0$. Cosine similarity: $0$. They are perpendicular ($90^\circ$).
- Dot product $a \cdot d = 3(-3) + 1(-1) = -10$. Cosine similarity: $-10 / 10 = -1$. They point in exact opposite directions ($180^\circ$).

:::check Two tiny speech frames measure energy in three bands: $f_1 = [4, 1, 2]$ and $f_2 = [2, 0, 3]$. Find $f_1 \cdot f_2$, $\lVert f_1 \rVert$, $\lVert f_2 \rVert$, and their cosine similarity.
Dot product: $4(2) + 1(0) + 2(3) = 8 + 0 + 6 = 14$. Lengths: $\lVert f_1 \rVert = \sqrt{16 + 1 + 4} = \sqrt{21} \approx 4.58$, and $\lVert f_2 \rVert = \sqrt{4 + 0 + 9} = \sqrt{13} \approx 3.61$. Cosine similarity: $14 / (4.5826 \times 3.6056) \approx 0.8473$, so the two frames are quite similar.
:::

## Matrices, shapes, and multiplication

A neural network layer does not compute just one dot product on an audio frame. It computes tens or hundreds of them at once, each checking for a different pattern in the sound. Stacking all those dot-product weights together gives a **matrix**.

Think of a matrix as a spreadsheet table of numbers with $m$ rows and $n$ columns, called its **shape** $m \times n$. Each row of a weight matrix $W$ is a separate detector vector waiting to take a dot product with an input vector $x$.

To multiply a matrix $W$ by a column vector $x$:

1. Check the **inner sizes**: $W$ has shape $m \times n$ and $x$ has shape $n \times 1$. The two middle numbers ($n$ and $n$) must match, or the multiplication is undefined.
2. Read the **outer sizes**: the result $y = Wx$ has shape $m \times 1$ (one output number per row of $W$).
3. Compute each entry $y_i$ as the dot product of row $i$ of $W$ with $x$.

$$y_i = \sum_{j=1}^{n} W_{i,j} x_j$$

The exact same shape rule works for multiplying two matrices: $(m \times n)(n \times p) = (m \times p)$. The **transpose** $W^\top$ flips rows into columns, turning an $m \times n$ table into an $n \times m$ table.

<figure><svg viewBox="0 0 700 275" role="img" aria-label="Shape diagram of multiplying a 2 by 3 matrix W by a 3 by 1 vector x to get a 2 by 1 vector y, highlighting the matching inner dimension 3" xmlns="http://www.w3.org/2000/svg"><text x="150.0" y="28" fill="#eeedf3" font-size="16" font-weight="600" font-family="inherit" text-anchor="middle">Matrix W</text><text x="314.0" y="22" fill="#eeedf3" font-size="16" font-weight="600" font-family="inherit" text-anchor="middle">Vector x</text><text x="448.0" y="28" fill="#eeedf3" font-size="16" font-weight="600" font-family="inherit" text-anchor="middle">Output y</text><rect x="66" y="62" width="168" height="96" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><rect x="66" y="62" width="168" height="48" rx="6" fill="#2f2847" stroke="#c4b2ff" stroke-width="2"/><text x="94.0" y="92.0" fill="#c4b2ff" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">2</text><text x="150.0" y="92.0" fill="#c4b2ff" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">-1</text><text x="206.0" y="92.0" fill="#c4b2ff" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">3</text><text x="94.0" y="140.0" fill="#bebaca" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">0</text><text x="150.0" y="140.0" fill="#bebaca" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">4</text><text x="206.0" y="140.0" fill="#bebaca" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">1</text><text x="260" y="116" fill="#bebaca" font-size="22" font-family="inherit" text-anchor="middle">×</text><rect x="286" y="38" width="56" height="144" rx="6" fill="#2f2847" stroke="#c4b2ff" stroke-width="2"/><text x="314.0" y="68.0" fill="#c4b2ff" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">1</text><text x="314.0" y="116.0" fill="#c4b2ff" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">2</text><text x="314.0" y="164.0" fill="#c4b2ff" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">-1</text><text x="380" y="116" fill="#bebaca" font-size="22" font-family="inherit" text-anchor="middle">=</text><rect x="420" y="62" width="56" height="96" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/><rect x="420" y="62" width="56" height="48" rx="6" fill="#183238" stroke="#7fd6e0" stroke-width="2"/><text x="448.0" y="92.0" fill="#7fd6e0" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">-3</text><text x="448.0" y="140.0" fill="#bebaca" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">7</text><rect x="502" y="54" width="186" height="114" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/><text x="516" y="80" fill="#7fd6e0" font-size="15" font-weight="600" font-family="inherit">Top entry (-3):</text><text x="516" y="106" fill="#eeedf3" font-size="15" font-family="inherit">2(1) + (-1)(2) + 3(-1)</text><text x="516" y="130" fill="#bebaca" font-size="15" font-family="inherit">= 2 - 2 - 3 = -3</text><text x="516" y="154" fill="#bebaca" font-size="15" font-family="inherit">Bottom: 0 + 8 - 1 = 7</text><text x="150.0" y="206" fill="#7fd6e0" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">2 <tspan fill="#bebaca">×</tspan> <tspan fill="#c4b2ff">3</tspan></text><text x="260" y="206" fill="#bebaca" font-size="16" font-family="inherit" text-anchor="middle">·</text><text x="314.0" y="206" fill="#c4b2ff" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">3 <tspan fill="#bebaca">×</tspan> <tspan fill="#7fd6e0">1</tspan></text><text x="380" y="206" fill="#bebaca" font-size="16" font-family="inherit" text-anchor="middle">=</text><text x="448.0" y="206" fill="#7fd6e0" font-size="17" font-weight="600" font-family="inherit" text-anchor="middle">2 <tspan fill="#bebaca">×</tspan> 1</text><path d="M 169,216 L 169,232 L 296,232 L 296,216" fill="none" stroke="#c4b2ff" stroke-width="1.8"/><text x="233" y="254" fill="#c4b2ff" font-size="15" font-family="inherit" text-anchor="middle">inner sizes must match (3 = 3)</text><text x="448" y="254" fill="#7fd6e0" font-size="15" font-family="inherit" text-anchor="middle">outer sizes give 2 × 1</text></svg><figcaption>Matrix-vector multiplication pairs each row of $W$ with the column $x$. The inner dimensions must match; the outer dimensions set the output shape.</figcaption></figure>

Take a small layer that turns a $3$-number input frame $x = [1, 2, -1]^\top$ into $2$ output scores, using weights $W$ and a **bias** vector $b = [1, -2]^\top$ (a baseline offset added to each output):

$$W = \begin{bmatrix} 2 & -1 & 3 \\ 0 & 4 & 1 \end{bmatrix}, \quad x = \begin{bmatrix} 1 \\ 2 \\ -1 \end{bmatrix}$$

Check shapes first: $W$ is $2 \times 3$, $x$ is $3 \times 1$. The inner $3$s match, so the output is $2 \times 1$.

- Top row with $x$: $2(1) + (-1)(2) + 3(-1) = 2 - 2 - 3 = -3$.
- Bottom row with $x$: $0(1) + 4(2) + 1(-1) = 0 + 8 - 1 = 7$.
- Add the bias: $Wx + b = \begin{bmatrix} -3 \\ 7 \end{bmatrix} + \begin{bmatrix} 1 \\ -2 \end{bmatrix} = \begin{bmatrix} -2 \\ 5 \end{bmatrix}$.

The transpose $W^\top$ has shape $3 \times 2$: $\begin{bmatrix} 2 & 0 \\ -1 & 4 \\ 3 & 1 \end{bmatrix}$. In plain Python, the matrix-vector product takes one line:

```python
W = [[2, -1, 3], [0, 4, 1]]
x = [1, 2, -1]
y = [sum(w * v for w, v in zip(row, x)) for row in W]
print("y =", y)
```

```text
y = [-3, 7]
```

:::trap Order and shapes matter
Matrix multiplication is not reversible like ordinary numbers. If $W$ is $2 \times 3$ and $x$ is $3 \times 1$, then $Wx$ works and gives $2 \times 1$, whereas $xW$ has shapes $(3 \times 1)(2 \times 3)$: the inner $1$ and $2$ do not match, so it fails.
:::

:::check Matrix $A$ has shape $3 \times 2$: rows $[1, 2]$, $[3, -1]$, and $[0, 4]$. Multiply $A$ by $v = [2, -3]^\top$. State the output shape first, then compute all entries.
Shapes are $(3 \times 2)(2 \times 1)$, so inner $2$s match and the output is $3 \times 1$. Row 1: $1(2) + 2(-3) = -4$. Row 2: $3(2) + (-1)(-3) = 9$. Row 3: $0(2) + 4(-3) = -12$. Result: $[-4, 9, -12]^\top$.
:::

## Slopes, partial derivatives, and the chain rule

Training a speech model means picking a wrongness score (a **loss** $L$) and adjusting millions of weights so that $L$ gets smaller. Without knowing which way nudging a weight changes the loss, you would be guessing blind in the dark.

Think of standing on a foggy hill trying to walk down to the valley. You cannot see the whole landscape, only the steepness right under your feet. If the ground rises to your right (positive slope), step left. If it falls to your right (negative slope), step right.

The **derivative** $\frac{df}{dx}$ is that local slope: how much $f$ changes per tiny step in $x$. Three rules cover nearly every function in these lessons:

- Constant: the slope of $c$ is $0$.
- Power rule: the slope of $x^n$ is $n x^{n-1}$. For example, the slope of $w^2$ is $2w$, and the slope of $3w$ is $3$.
- Exponential and log: the slope of $e^x$ is $e^x$, and the slope of $\ln x$ is $1/x$.

To walk downhill on a loss $L(w)$, subtract a small fraction of the slope:

$$w \leftarrow w - \eta\,\frac{dL}{dw}$$

Here $\eta$ (eta) is the **learning rate**, which controls how big a step you take. Look at $L(w) = (w - 3)^2$, whose valley sits at $w = 3$. Its slope is $\frac{dL}{dw} = 2(w - 3)$. Start at $w = 1$ with $\eta = 0.25$:

- Step 1: $L(1) = (1-3)^2 = 4$. Slope $= 2(1-3) = -4$. New $w = 1 - 0.25(-4) = 2$.
- Step 2: $L(2) = (2-3)^2 = 1$. Slope $= 2(2-3) = -2$. New $w = 2 - 0.25(-2) = 2.5$.
- Step 3: $L(2.5) = 0.25$. Slope $= -1$. New $w = 2.75$.

Each step lands closer to the bottom because the minus sign always opposes the uphill direction.

When a loss depends on several weights, say $w$ and $b$, a **partial derivative** $\frac{\partial L}{\partial w}$ (curly d) measures the slope with respect to $w$ while treating $b$ as a frozen constant. The list of all partial derivatives together is the **gradient**.

Real networks stack functions inside functions: first a weighted sum, then an offset, then a square. The **chain rule** finds the end-to-end slope by multiplying the local slope of each link in the chain:

$$\frac{dL}{dw} = \frac{dL}{de} \cdot \frac{de}{du} \cdot \frac{du}{dw}$$

Take $L(w) = (2w + 1 - 5)^2$ at $w = 3$. Break it into simple links:

- $u = 2w + 1 = 7$, with local slope $\frac{du}{dw} = 2$.
- $e = u - 5 = 2$, with local slope $\frac{de}{du} = 1$.
- $L = e^2 = 4$, with local slope $\frac{dL}{de} = 2e = 4$.

Multiply the links together: $\frac{dL}{dw} = 4 \times 1 \times 2 = 8$. That says nudging $w$ up by $0.01$ raises $L$ by roughly $0.08$. For two variables, take $L(w, b) = (2w + b - 5)^2$ at $w=1, b=1$: here $e = 2(1) + 1 - 5 = -2$, so $\frac{\partial L}{\partial w} = 2e \cdot 2 = -8$ and $\frac{\partial L}{\partial b} = 2e \cdot 1 = -4$.

:::check Use the chain rule to find $\frac{dL}{dw}$ for $L(w) = (3w - 2)^2$ at $w = 2$. Check the sign: should $w$ move up or down to lower $L$?
Set $u = 3w - 2$. At $w = 2$, $u = 4$ and $L = 16$. The link slopes are $\frac{dL}{du} = 2u = 8$ and $\frac{du}{dw} = 3$. Multiply: $\frac{dL}{dw} = 8 \times 3 = 24$. The slope is positive, so increasing $w$ increases $L$; you should move $w$ down.
:::

## Joint probability, Bayes, and independence

Speech is ambiguous. The same muffled sound can come from "cat" or "bat", and background noise never stops. You need a disciplined way to combine what the microphone heard with how common each word is in English.

Probability assigns a number from $0$ (impossible) to $1$ (certain), and the probabilities of all mutually exclusive outcomes sum to $1$. Three notations describe two events $A$ and $B$:

- **Joint probability** $P(A, B)$: the chance that both $A$ and $B$ happen together.
- **Conditional probability** $P(A \mid B)$: the chance of $A$ once you already know $B$ happened. Read the vertical bar `|` as "given".
- **Independence**: $A$ and $B$ are **independent** if knowing one tells you nothing about the other, so $P(A \mid B) = P(A)$ and $P(A, B) = P(A)\,P(B)$.

In general, whether events are independent or not, the **product rule** links joint and conditional probability:

$$P(A, B) = P(A \mid B)\,P(B) = P(B \mid A)\,P(A)$$

Two unrelated events multiply straight across: if a clip contains speech with probability $0.4$ and a phone notification buzzes with probability $0.2$, the joint chance of both happening together is $0.4 \times 0.2 = 0.08$. Neighbouring speech frames $10$ milliseconds apart are *not* truly independent (if frame $t$ is a vowel, frame $t+1$ is very likely the same vowel), yet simple speech models often assume independence to keep the maths tractable.

Rearranging the product rule gives **Bayes' rule**. In speech recognition, $W$ is a candidate word and $X$ is the recorded audio:

$$P(W \mid X) = \frac{P(X \mid W)\,P(W)}{P(X)}$$

Each piece has a plain job:

- $P(W)$ is the **prior**: how often word $W$ occurs before hearing the sound (the language model).
- $P(X \mid W)$ is the **likelihood**: how well sound $X$ matches word $W$ (the acoustic model).
- $P(W \mid X)$ is the **posterior**: how believable word $W$ is after hearing the sound.
- $P(X)$ is the total probability of the sound across all candidate words, which rescales the answers so they add to $1$.

Suppose a recogniser only knows two words, "cat" and "bat". Before listening, "cat" is more common: $P(\text{cat}) = 0.7$, $P(\text{bat}) = 0.3$. A noisy recording $X$ arrives. It fits "bat" much better: $P(X \mid \text{cat}) = 0.2$, $P(X \mid \text{bat}) = 0.6$.

1. Joint probabilities: $P(X, \text{cat}) = 0.2 \times 0.7 = 0.14$, and $P(X, \text{bat}) = 0.6 \times 0.3 = 0.18$.
2. Total evidence: $P(X) = 0.14 + 0.18 = 0.32$.
3. Posteriors:
   $$P(\text{cat} \mid X) = \frac{0.14}{0.32} = 0.4375, \qquad P(\text{bat} \mid X) = \frac{0.18}{0.32} = 0.5625$$

Even though "cat" was more than twice as common before listening, the sound tipped the balance to "bat" ($56.25\%$ against $43.75\%$).

### Argmax versus max

Notice what happened in the last step: we wanted to pick a *word*, not just a score. Two words look alike in formulas, and mixing them up costs marks:

- **max** returns the *largest number itself*: $\max\{0.4375, 0.5625\} = 0.5625$.
- **argmax** returns the *choice that achieved that largest number*: $\arg\max_W P(W \mid X) = \text{bat}$.

Because the denominator $P(X) = 0.32$ is the same positive number for every candidate word, it never changes which word wins. That is why speech decoding drops $P(X)$ and writes:

$$\hat{W} = \arg\max_W P(X \mid W)\,P(W)$$

Check on the same example: $0.18 > 0.14$, so $\arg\max$ still picks "bat" without ever dividing by $0.32$. (Similarly, **argmin** returns the choice that gives the smallest value, such as the closest cluster centre.)

:::check A voice detector hears a noisy clip $E$. Before listening, speech has prior $P(\text{yes}) = 0.4$ and silence has $P(\text{no}) = 0.6$. The likelihoods are $P(E \mid \text{yes}) = 0.5$ and $P(E \mid \text{no}) = 0.2$. Find $P(\text{yes} \mid E)$, then state both $\max_W P(W \mid E)$ and $\arg\max_W P(W \mid E)$.
Joint values are $0.4 \times 0.5 = 0.20$ for yes and $0.6 \times 0.2 = 0.12$ for no. Total $P(E) = 0.20 + 0.12 = 0.32$. So $P(\text{yes} \mid E) = 0.20 / 0.32 = 0.625$ and $P(\text{no} \mid E) = 0.12 / 0.32 = 0.375$. The **max** is $0.625$; the **argmax** is "yes".
:::

## Averages, spread, and the bell curve

If you measure a speaker's pitch across four frames of a vowel, you get slightly different numbers each time. You need two summaries: where the numbers sit on average, and how tightly they bunch together.

The **mean** $\mu$ (mu) is the balance point. The **variance** $\sigma^2$ (sigma squared) is the average squared distance from the mean, and its square root $\sigma$ is the **standard deviation**, which brings the spread back into the original units (like Hz).

$$\mu = \frac{1}{N}\sum_{i=1}^{N} x_i, \qquad \sigma^2 = \frac{1}{N}\sum_{i=1}^{N} (x_i - \mu)^2, \qquad \sigma = \sqrt{\sigma^2}$$

(In statistics classes you also see dividing by $N-1$ when estimating variance from a small sample; speech model formulas such as Gaussian mixtures usually write $N$.)

Take four pitch frames: $x = [100, 110, 120, 130]$ Hz.

- Mean: $\mu = (100 + 110 + 120 + 130) / 4 = 460 / 4 = 115$ Hz.
- Gaps from the mean: $-15, -5, +5, +15$.
- Squared gaps: $225, 25, 25, 225$. Their sum is $500$.
- Variance: $\sigma^2 = 500 / 4 = 125\text{ Hz}^2$.
- Standard deviation: $\sigma = \sqrt{125} \approx 11.18$ Hz.

Once you have $\mu$ and $\sigma^2$, the **Gaussian** (or bell curve) turns them into a smooth formula that scores any continuous measurement $x$:

$$\mathcal{N}(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}}\,\exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$$

Read the two parts separately:

- Inside $\exp(\dots)$: the term $(x - \mu)^2$ is zero right at the mean, so $e^0 = 1$ gives the highest score there. Far from the mean, the minus sign makes the exponent strongly negative, so the score drops quickly toward $0$. Dividing by $2\sigma^2$ controls how wide the curve is.
- Out front: $\frac{1}{\sqrt{2\pi\sigma^2}}$ rescales the curve so the total *area* under it equals $1$.

:::key Why a density can be larger than 1
A discrete probability cannot pass $1$, because the outcomes add up to $1$. A Gaussian gives a **probability density** (height per unit width), not a probability. Probabilities come from *area* over a range. If you squeeze all of that area of $1$ into a very narrow peak, the peak has to shoot above $1$.
:::

<figure><svg viewBox="0 0 700 320" role="img" aria-label="Two Gaussian density curves with mean 0: a wide curve with standard deviation 1 peaking at 0.40 and a narrow curve with standard deviation 0.25 peaking at 1.60, above the dashed line at density 1.0" xmlns="http://www.w3.org/2000/svg"><line x1="78" y1="134.9" x2="668" y2="134.9" stroke="#9691a5" stroke-width="1.4" stroke-dasharray="6,5"/><line x1="72" y1="266.0" x2="78" y2="266.0" stroke="#9691a5" stroke-width="1.5"/><text x="66" y="271.0" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="end">0.0</text><line x1="72" y1="200.4" x2="78" y2="200.4" stroke="#9691a5" stroke-width="1.5"/><text x="66" y="205.4" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="end">0.5</text><line x1="72" y1="134.9" x2="78" y2="134.9" stroke="#9691a5" stroke-width="1.5"/><text x="66" y="139.9" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="end">1.0</text><line x1="72" y1="69.3" x2="78" y2="69.3" stroke="#9691a5" stroke-width="1.5"/><text x="66" y="74.3" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="end">1.5</text><line x1="96.4" y1="266" x2="96.4" y2="272" stroke="#9691a5" stroke-width="1.5"/><text x="96.4" y="290.0" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="middle">-3</text><line x1="188.6" y1="266" x2="188.6" y2="272" stroke="#9691a5" stroke-width="1.5"/><text x="188.6" y="290.0" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="middle">-2</text><line x1="280.8" y1="266" x2="280.8" y2="272" stroke="#9691a5" stroke-width="1.5"/><text x="280.8" y="290.0" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="middle">-1</text><line x1="373.0" y1="266" x2="373.0" y2="272" stroke="#9691a5" stroke-width="1.5"/><text x="373.0" y="290.0" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="middle">0</text><line x1="465.2" y1="266" x2="465.2" y2="272" stroke="#9691a5" stroke-width="1.5"/><text x="465.2" y="290.0" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="middle">1</text><line x1="557.4" y1="266" x2="557.4" y2="272" stroke="#9691a5" stroke-width="1.5"/><text x="557.4" y="290.0" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="middle">2</text><line x1="649.6" y1="266" x2="649.6" y2="272" stroke="#9691a5" stroke-width="1.5"/><text x="649.6" y="290.0" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="middle">3</text><path d="M 78.0,265.7 L 81.0,265.7 L 83.9,265.6 L 86.9,265.6 L 89.8,265.5 L 92.8,265.5 L 95.7,265.4 L 98.7,265.4 L 101.6,265.3 L 104.6,265.2 L 107.5,265.2 L 110.4,265.1 L 113.4,265.0 L 116.3,264.9 L 119.3,264.8 L 122.2,264.7 L 125.2,264.6 L 128.2,264.5 L 131.1,264.3 L 134.1,264.2 L 137.0,264.0 L 140.0,263.9 L 142.9,263.7 L 145.9,263.5 L 148.8,263.3 L 151.8,263.1 L 154.7,262.8 L 157.6,262.6 L 160.6,262.3 L 163.6,262.0 L 166.5,261.7 L 169.4,261.4 L 172.4,261.1 L 175.4,260.7 L 178.3,260.4 L 181.2,260.0 L 184.2,259.6 L 187.2,259.1 L 190.1,258.7 L 193.1,258.2 L 196.0,257.7 L 199.0,257.2 L 201.9,256.7 L 204.8,256.1 L 207.8,255.5 L 210.8,254.9 L 213.7,254.2 L 216.7,253.6 L 219.6,252.9 L 222.6,252.2 L 225.5,251.5 L 228.4,250.7 L 231.4,249.9 L 234.3,249.1 L 237.3,248.3 L 240.2,247.5 L 243.2,246.6 L 246.1,245.7 L 249.1,244.8 L 252.0,243.9 L 255.0,242.9 L 257.9,242.0 L 260.9,241.0 L 263.9,240.0 L 266.8,239.1 L 269.8,238.1 L 272.7,237.1 L 275.6,236.0 L 278.6,235.0 L 281.6,234.0 L 284.5,233.0 L 287.5,232.0 L 290.4,231.0 L 293.4,230.0 L 296.3,229.0 L 299.2,228.0 L 302.2,227.1 L 305.1,226.1 L 308.1,225.2 L 311.0,224.3 L 314.0,223.4 L 316.9,222.5 L 319.9,221.7 L 322.9,220.9 L 325.8,220.1 L 328.8,219.4 L 331.7,218.7 L 334.6,218.0 L 337.6,217.4 L 340.6,216.8 L 343.5,216.3 L 346.4,215.8 L 349.4,215.4 L 352.4,215.0 L 355.3,214.6 L 358.2,214.4 L 361.2,214.1 L 364.2,213.9 L 367.1,213.8 L 370.1,213.7 L 373.0,213.7 L 376.0,213.7 L 378.9,213.8 L 381.9,213.9 L 384.8,214.1 L 387.7,214.4 L 390.7,214.6 L 393.7,215.0 L 396.6,215.4 L 399.5,215.8 L 402.5,216.3 L 405.5,216.8 L 408.4,217.4 L 411.3,218.0 L 414.3,218.7 L 417.2,219.4 L 420.2,220.1 L 423.1,220.9 L 426.1,221.7 L 429.1,222.5 L 432.0,223.4 L 434.9,224.3 L 437.9,225.2 L 440.9,226.1 L 443.8,227.1 L 446.8,228.0 L 449.7,229.0 L 452.6,230.0 L 455.6,231.0 L 458.6,232.0 L 461.5,233.0 L 464.4,234.0 L 467.4,235.0 L 470.4,236.0 L 473.3,237.1 L 476.2,238.1 L 479.2,239.1 L 482.2,240.0 L 485.1,241.0 L 488.1,242.0 L 491.0,242.9 L 494.0,243.9 L 496.9,244.8 L 499.9,245.7 L 502.8,246.6 L 505.7,247.5 L 508.7,248.3 L 511.7,249.1 L 514.6,249.9 L 517.5,250.7 L 520.5,251.5 L 523.5,252.2 L 526.4,252.9 L 529.3,253.6 L 532.3,254.2 L 535.2,254.9 L 538.2,255.5 L 541.1,256.1 L 544.1,256.7 L 547.0,257.2 L 550.0,257.7 L 553.0,258.2 L 555.9,258.7 L 558.8,259.1 L 561.8,259.6 L 564.8,260.0 L 567.7,260.4 L 570.6,260.7 L 573.6,261.1 L 576.5,261.4 L 579.5,261.7 L 582.5,262.0 L 585.4,262.3 L 588.4,262.6 L 591.3,262.8 L 594.2,263.1 L 597.2,263.3 L 600.1,263.5 L 603.1,263.7 L 606.0,263.9 L 609.0,264.0 L 612.0,264.2 L 614.9,264.3 L 617.8,264.5 L 620.8,264.6 L 623.8,264.7 L 626.7,264.8 L 629.6,264.9 L 632.6,265.0 L 635.6,265.1 L 638.5,265.2 L 641.4,265.2 L 644.4,265.3 L 647.4,265.4 L 650.3,265.4 L 653.2,265.5 L 656.2,265.5 L 659.2,265.6 L 662.1,265.6 L 665.0,265.7 L 668.0,265.7 L 668.0,266.0 L 78.0,266.0 Z" fill="#7fd6e0" fill-opacity="0.14"/><path d="M 78.0,266.0 L 81.0,266.0 L 83.9,266.0 L 86.9,266.0 L 89.8,266.0 L 92.8,266.0 L 95.7,266.0 L 98.7,266.0 L 101.6,266.0 L 104.6,266.0 L 107.5,266.0 L 110.4,266.0 L 113.4,266.0 L 116.3,266.0 L 119.3,266.0 L 122.2,266.0 L 125.2,266.0 L 128.2,266.0 L 131.1,266.0 L 134.1,266.0 L 137.0,266.0 L 140.0,266.0 L 142.9,266.0 L 145.9,266.0 L 148.8,266.0 L 151.8,266.0 L 154.7,266.0 L 157.6,266.0 L 160.6,266.0 L 163.6,266.0 L 166.5,266.0 L 169.4,266.0 L 172.4,266.0 L 175.4,266.0 L 178.3,266.0 L 181.2,266.0 L 184.2,266.0 L 187.2,266.0 L 190.1,266.0 L 193.1,266.0 L 196.0,266.0 L 199.0,266.0 L 201.9,266.0 L 204.8,266.0 L 207.8,266.0 L 210.8,266.0 L 213.7,266.0 L 216.7,266.0 L 219.6,266.0 L 222.6,266.0 L 225.5,266.0 L 228.4,266.0 L 231.4,266.0 L 234.3,266.0 L 237.3,266.0 L 240.2,266.0 L 243.2,266.0 L 246.1,266.0 L 249.1,266.0 L 252.0,266.0 L 255.0,266.0 L 257.9,266.0 L 260.9,266.0 L 263.9,266.0 L 266.8,266.0 L 269.8,266.0 L 272.7,266.0 L 275.6,266.0 L 278.6,266.0 L 281.6,265.9 L 284.5,265.9 L 287.5,265.8 L 290.4,265.7 L 293.4,265.5 L 296.3,265.2 L 299.2,264.7 L 302.2,264.1 L 305.1,263.3 L 308.1,262.0 L 311.0,260.4 L 314.0,258.1 L 316.9,255.1 L 319.9,251.3 L 322.9,246.4 L 325.8,240.3 L 328.8,232.9 L 331.7,224.0 L 334.6,213.6 L 337.6,201.7 L 340.6,188.4 L 343.5,173.8 L 346.4,158.2 L 349.4,142.1 L 352.4,126.0 L 355.3,110.2 L 358.2,95.5 L 361.2,82.5 L 364.2,71.6 L 367.1,63.5 L 370.1,58.5 L 373.0,56.8 L 376.0,58.5 L 378.9,63.5 L 381.9,71.6 L 384.8,82.5 L 387.7,95.5 L 390.7,110.2 L 393.7,126.0 L 396.6,142.1 L 399.5,158.2 L 402.5,173.8 L 405.5,188.4 L 408.4,201.7 L 411.3,213.6 L 414.3,224.0 L 417.2,232.9 L 420.2,240.3 L 423.1,246.4 L 426.1,251.3 L 429.1,255.1 L 432.0,258.1 L 434.9,260.4 L 437.9,262.0 L 440.9,263.3 L 443.8,264.1 L 446.8,264.7 L 449.7,265.2 L 452.6,265.5 L 455.6,265.7 L 458.6,265.8 L 461.5,265.9 L 464.4,265.9 L 467.4,266.0 L 470.4,266.0 L 473.3,266.0 L 476.2,266.0 L 479.2,266.0 L 482.2,266.0 L 485.1,266.0 L 488.1,266.0 L 491.0,266.0 L 494.0,266.0 L 496.9,266.0 L 499.9,266.0 L 502.8,266.0 L 505.7,266.0 L 508.7,266.0 L 511.7,266.0 L 514.6,266.0 L 517.5,266.0 L 520.5,266.0 L 523.5,266.0 L 526.4,266.0 L 529.3,266.0 L 532.3,266.0 L 535.2,266.0 L 538.2,266.0 L 541.1,266.0 L 544.1,266.0 L 547.0,266.0 L 550.0,266.0 L 553.0,266.0 L 555.9,266.0 L 558.8,266.0 L 561.8,266.0 L 564.8,266.0 L 567.7,266.0 L 570.6,266.0 L 573.6,266.0 L 576.5,266.0 L 579.5,266.0 L 582.5,266.0 L 585.4,266.0 L 588.4,266.0 L 591.3,266.0 L 594.2,266.0 L 597.2,266.0 L 600.1,266.0 L 603.1,266.0 L 606.0,266.0 L 609.0,266.0 L 612.0,266.0 L 614.9,266.0 L 617.8,266.0 L 620.8,266.0 L 623.8,266.0 L 626.7,266.0 L 629.6,266.0 L 632.6,266.0 L 635.6,266.0 L 638.5,266.0 L 641.4,266.0 L 644.4,266.0 L 647.4,266.0 L 650.3,266.0 L 653.2,266.0 L 656.2,266.0 L 659.2,266.0 L 662.1,266.0 L 665.0,266.0 L 668.0,266.0 L 668.0,266.0 L 78.0,266.0 Z" fill="#c4b2ff" fill-opacity="0.18"/><path d="M 78.0,265.7 L 81.0,265.7 L 83.9,265.6 L 86.9,265.6 L 89.8,265.5 L 92.8,265.5 L 95.7,265.4 L 98.7,265.4 L 101.6,265.3 L 104.6,265.2 L 107.5,265.2 L 110.4,265.1 L 113.4,265.0 L 116.3,264.9 L 119.3,264.8 L 122.2,264.7 L 125.2,264.6 L 128.2,264.5 L 131.1,264.3 L 134.1,264.2 L 137.0,264.0 L 140.0,263.9 L 142.9,263.7 L 145.9,263.5 L 148.8,263.3 L 151.8,263.1 L 154.7,262.8 L 157.6,262.6 L 160.6,262.3 L 163.6,262.0 L 166.5,261.7 L 169.4,261.4 L 172.4,261.1 L 175.4,260.7 L 178.3,260.4 L 181.2,260.0 L 184.2,259.6 L 187.2,259.1 L 190.1,258.7 L 193.1,258.2 L 196.0,257.7 L 199.0,257.2 L 201.9,256.7 L 204.8,256.1 L 207.8,255.5 L 210.8,254.9 L 213.7,254.2 L 216.7,253.6 L 219.6,252.9 L 222.6,252.2 L 225.5,251.5 L 228.4,250.7 L 231.4,249.9 L 234.3,249.1 L 237.3,248.3 L 240.2,247.5 L 243.2,246.6 L 246.1,245.7 L 249.1,244.8 L 252.0,243.9 L 255.0,242.9 L 257.9,242.0 L 260.9,241.0 L 263.9,240.0 L 266.8,239.1 L 269.8,238.1 L 272.7,237.1 L 275.6,236.0 L 278.6,235.0 L 281.6,234.0 L 284.5,233.0 L 287.5,232.0 L 290.4,231.0 L 293.4,230.0 L 296.3,229.0 L 299.2,228.0 L 302.2,227.1 L 305.1,226.1 L 308.1,225.2 L 311.0,224.3 L 314.0,223.4 L 316.9,222.5 L 319.9,221.7 L 322.9,220.9 L 325.8,220.1 L 328.8,219.4 L 331.7,218.7 L 334.6,218.0 L 337.6,217.4 L 340.6,216.8 L 343.5,216.3 L 346.4,215.8 L 349.4,215.4 L 352.4,215.0 L 355.3,214.6 L 358.2,214.4 L 361.2,214.1 L 364.2,213.9 L 367.1,213.8 L 370.1,213.7 L 373.0,213.7 L 376.0,213.7 L 378.9,213.8 L 381.9,213.9 L 384.8,214.1 L 387.7,214.4 L 390.7,214.6 L 393.7,215.0 L 396.6,215.4 L 399.5,215.8 L 402.5,216.3 L 405.5,216.8 L 408.4,217.4 L 411.3,218.0 L 414.3,218.7 L 417.2,219.4 L 420.2,220.1 L 423.1,220.9 L 426.1,221.7 L 429.1,222.5 L 432.0,223.4 L 434.9,224.3 L 437.9,225.2 L 440.9,226.1 L 443.8,227.1 L 446.8,228.0 L 449.7,229.0 L 452.6,230.0 L 455.6,231.0 L 458.6,232.0 L 461.5,233.0 L 464.4,234.0 L 467.4,235.0 L 470.4,236.0 L 473.3,237.1 L 476.2,238.1 L 479.2,239.1 L 482.2,240.0 L 485.1,241.0 L 488.1,242.0 L 491.0,242.9 L 494.0,243.9 L 496.9,244.8 L 499.9,245.7 L 502.8,246.6 L 505.7,247.5 L 508.7,248.3 L 511.7,249.1 L 514.6,249.9 L 517.5,250.7 L 520.5,251.5 L 523.5,252.2 L 526.4,252.9 L 529.3,253.6 L 532.3,254.2 L 535.2,254.9 L 538.2,255.5 L 541.1,256.1 L 544.1,256.7 L 547.0,257.2 L 550.0,257.7 L 553.0,258.2 L 555.9,258.7 L 558.8,259.1 L 561.8,259.6 L 564.8,260.0 L 567.7,260.4 L 570.6,260.7 L 573.6,261.1 L 576.5,261.4 L 579.5,261.7 L 582.5,262.0 L 585.4,262.3 L 588.4,262.6 L 591.3,262.8 L 594.2,263.1 L 597.2,263.3 L 600.1,263.5 L 603.1,263.7 L 606.0,263.9 L 609.0,264.0 L 612.0,264.2 L 614.9,264.3 L 617.8,264.5 L 620.8,264.6 L 623.8,264.7 L 626.7,264.8 L 629.6,264.9 L 632.6,265.0 L 635.6,265.1 L 638.5,265.2 L 641.4,265.2 L 644.4,265.3 L 647.4,265.4 L 650.3,265.4 L 653.2,265.5 L 656.2,265.5 L 659.2,265.6 L 662.1,265.6 L 665.0,265.7 L 668.0,265.7" fill="none" stroke="#7fd6e0" stroke-width="2.8"/><path d="M 78.0,266.0 L 81.0,266.0 L 83.9,266.0 L 86.9,266.0 L 89.8,266.0 L 92.8,266.0 L 95.7,266.0 L 98.7,266.0 L 101.6,266.0 L 104.6,266.0 L 107.5,266.0 L 110.4,266.0 L 113.4,266.0 L 116.3,266.0 L 119.3,266.0 L 122.2,266.0 L 125.2,266.0 L 128.2,266.0 L 131.1,266.0 L 134.1,266.0 L 137.0,266.0 L 140.0,266.0 L 142.9,266.0 L 145.9,266.0 L 148.8,266.0 L 151.8,266.0 L 154.7,266.0 L 157.6,266.0 L 160.6,266.0 L 163.6,266.0 L 166.5,266.0 L 169.4,266.0 L 172.4,266.0 L 175.4,266.0 L 178.3,266.0 L 181.2,266.0 L 184.2,266.0 L 187.2,266.0 L 190.1,266.0 L 193.1,266.0 L 196.0,266.0 L 199.0,266.0 L 201.9,266.0 L 204.8,266.0 L 207.8,266.0 L 210.8,266.0 L 213.7,266.0 L 216.7,266.0 L 219.6,266.0 L 222.6,266.0 L 225.5,266.0 L 228.4,266.0 L 231.4,266.0 L 234.3,266.0 L 237.3,266.0 L 240.2,266.0 L 243.2,266.0 L 246.1,266.0 L 249.1,266.0 L 252.0,266.0 L 255.0,266.0 L 257.9,266.0 L 260.9,266.0 L 263.9,266.0 L 266.8,266.0 L 269.8,266.0 L 272.7,266.0 L 275.6,266.0 L 278.6,266.0 L 281.6,265.9 L 284.5,265.9 L 287.5,265.8 L 290.4,265.7 L 293.4,265.5 L 296.3,265.2 L 299.2,264.7 L 302.2,264.1 L 305.1,263.3 L 308.1,262.0 L 311.0,260.4 L 314.0,258.1 L 316.9,255.1 L 319.9,251.3 L 322.9,246.4 L 325.8,240.3 L 328.8,232.9 L 331.7,224.0 L 334.6,213.6 L 337.6,201.7 L 340.6,188.4 L 343.5,173.8 L 346.4,158.2 L 349.4,142.1 L 352.4,126.0 L 355.3,110.2 L 358.2,95.5 L 361.2,82.5 L 364.2,71.6 L 367.1,63.5 L 370.1,58.5 L 373.0,56.8 L 376.0,58.5 L 378.9,63.5 L 381.9,71.6 L 384.8,82.5 L 387.7,95.5 L 390.7,110.2 L 393.7,126.0 L 396.6,142.1 L 399.5,158.2 L 402.5,173.8 L 405.5,188.4 L 408.4,201.7 L 411.3,213.6 L 414.3,224.0 L 417.2,232.9 L 420.2,240.3 L 423.1,246.4 L 426.1,251.3 L 429.1,255.1 L 432.0,258.1 L 434.9,260.4 L 437.9,262.0 L 440.9,263.3 L 443.8,264.1 L 446.8,264.7 L 449.7,265.2 L 452.6,265.5 L 455.6,265.7 L 458.6,265.8 L 461.5,265.9 L 464.4,265.9 L 467.4,266.0 L 470.4,266.0 L 473.3,266.0 L 476.2,266.0 L 479.2,266.0 L 482.2,266.0 L 485.1,266.0 L 488.1,266.0 L 491.0,266.0 L 494.0,266.0 L 496.9,266.0 L 499.9,266.0 L 502.8,266.0 L 505.7,266.0 L 508.7,266.0 L 511.7,266.0 L 514.6,266.0 L 517.5,266.0 L 520.5,266.0 L 523.5,266.0 L 526.4,266.0 L 529.3,266.0 L 532.3,266.0 L 535.2,266.0 L 538.2,266.0 L 541.1,266.0 L 544.1,266.0 L 547.0,266.0 L 550.0,266.0 L 553.0,266.0 L 555.9,266.0 L 558.8,266.0 L 561.8,266.0 L 564.8,266.0 L 567.7,266.0 L 570.6,266.0 L 573.6,266.0 L 576.5,266.0 L 579.5,266.0 L 582.5,266.0 L 585.4,266.0 L 588.4,266.0 L 591.3,266.0 L 594.2,266.0 L 597.2,266.0 L 600.1,266.0 L 603.1,266.0 L 606.0,266.0 L 609.0,266.0 L 612.0,266.0 L 614.9,266.0 L 617.8,266.0 L 620.8,266.0 L 623.8,266.0 L 626.7,266.0 L 629.6,266.0 L 632.6,266.0 L 635.6,266.0 L 638.5,266.0 L 641.4,266.0 L 644.4,266.0 L 647.4,266.0 L 650.3,266.0 L 653.2,266.0 L 656.2,266.0 L 659.2,266.0 L 662.1,266.0 L 665.0,266.0 L 668.0,266.0" fill="none" stroke="#c4b2ff" stroke-width="2.8"/><line x1="78" y1="266" x2="668" y2="266" stroke="#9691a5" stroke-width="1.6"/><line x1="78" y1="30" x2="78" y2="266" stroke="#9691a5" stroke-width="1.6"/><text x="20" y="148.0" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="middle" transform="rotate(-90 20 148.0)">density</text><text x="373.0" y="310" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="middle">value x</text><circle cx="373.0" cy="56.8" r="4.5" fill="#c4b2ff"/><circle cx="373.0" cy="213.7" r="4.5" fill="#7fd6e0"/><text x="402.5" y="61.8" fill="#c4b2ff" font-size="15" font-weight="600" font-family="inherit">σ = 0.25  (peak ≈ 1.60)</text><text x="402.5" y="82.8" fill="#bebaca" font-size="15" font-family="inherit">narrower, taller, still area = 1</text><text x="500.2" y="200.4" fill="#7fd6e0" font-size="15" font-weight="600" font-family="inherit">σ = 1.0  (peak ≈ 0.40)</text><text x="500.2" y="218.8" fill="#bebaca" font-size="15" font-family="inherit">wider, shorter, area = 1</text><text x="101.0" y="127.0" fill="#bebaca" font-size="15" font-family="inherit">density = 1.0</text></svg><figcaption>Both curves have mean 0 and total area 1. When the spread shrinks, the peak climbs past 1.0 so the total area stays 1.</figcaption></figure>

Check three bell curves all centred at $\mu = 0$:

- $\sigma = 1.0$: peak at $x = 0$ is $\frac{1}{\sqrt{2\pi \cdot 1}} \approx 0.3989$. At $x = 1$, multiply by $e^{-1/2} \approx 0.6065$, giving $0.2420$.
- $\sigma = 0.5$: peak at $x = 0$ is $\frac{1}{\sqrt{2\pi \cdot 0.25}} \approx 0.7979$ (twice as tall, half as wide).
- $\sigma = 0.25$: peak at $x = 0$ is $\frac{1}{\sqrt{2\pi \cdot 0.0625}} \approx 1.5958$ (above $1$, yet the total area under the curve is still exactly $1$).

:::check Compute the mean, variance (dividing by $N$), and standard deviation of $[2, 4, 6, 8]$. If a Gaussian has $\mu = 5$ and $\sigma = 0.2$, can its value at $x = 5$ be larger than $1$?
Mean: $(2+4+6+8)/4 = 5$. Gaps: $-3, -1, 1, 3$. Squared gaps: $9, 1, 1, 9$, sum $= 20$. Variance: $20/4 = 5$. Standard deviation: $\sqrt{5} \approx 2.24$. Yes, a Gaussian with $\sigma = 0.2$ has peak $1 / (0.2\sqrt{2\pi}) \approx 1.99 > 1$, because it is a density whose total area equals $1$.
:::

## Complex numbers as a size and an angle

Soon you will take a sound wave and ask "how much of a $200$ Hz sine is inside it, and where in its cycle does it start?" Answering both questions with a single ordinary number fails, because a shifted wave can cancel a non-shifted one. You need one number object that carries two pieces of information at once: a **size** (strength) and an **angle** (timing shift, or phase).

That is the only role of a **complex number** in speech technology. Forget the confusing textbook word "imaginary". Picture a flat map with an east-west axis (**real**) and a north-south axis (**imaginary**, marked with $j$, because electrical engineers and speech courses save $i$ for current or loop indices). A complex number $z = a + jb$ names the point $a$ steps east and $b$ steps north.

You can describe that exact same arrow from the origin by its length $r$ and angle $\theta$ (measured counter-clockwise from east):

$$r = \sqrt{a^2 + b^2}, \qquad \theta = \tan^{-1}\!\left(\frac{b}{a}\right)$$

(When $a < 0$, adjust $\theta$ by $180^\circ$ to land in the left half of the plane; Python's `math.atan2(b, a)` handles all four quadrants automatically.)

And going back from size and angle to $(a, b)$ uses **Euler's formula**:

$$e^{j\theta} = \cos\theta + j\sin\theta$$

So any point at length $r$ and angle $\theta$ is $z = r e^{j\theta}$. Notice what $e^{j\theta}$ does as $\theta$ increases: the length stays fixed at $1$, and the arrow spins around the unit circle like a clock hand running backwards.

<figure><svg viewBox="0 0 700 320" role="img" aria-label="Unit circle on the complex plane showing real axis horizontally, imaginary axis vertically, and an arrow of length r at angle theta with horizontal projection cos theta and vertical projection sin theta" xmlns="http://www.w3.org/2000/svg"><defs><marker id="foundations-arr-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#c4b2ff"/></marker></defs><line x1="58" y1="168" x2="370" y2="168" stroke="#9691a5" stroke-width="1.5"/><line x1="212" y1="304" x2="212" y2="26" stroke="#9691a5" stroke-width="1.5"/><text x="370" y="190" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="end">Real</text><text x="224" y="38" fill="#bebaca" font-size="15" font-family="inherit">Imag (j)</text><circle cx="212" cy="168" r="108" fill="none" stroke="#4b475c" stroke-width="2"/><line x1="212" y1="168" x2="266.0" y2="168.0" stroke="#7fd6e0" stroke-width="2.6"/><line x1="266.0" y1="168.0" x2="266.0" y2="74.5" stroke="#7fd6e0" stroke-width="2.2" stroke-dasharray="5,4"/><path d="M 256.0,168 L 256.0,158 L 266.0,158" fill="none" stroke="#bebaca" stroke-width="1.4"/><path d="M 238,168 A 26,26 0 0 0 225.0,145.5" fill="none" stroke="#c4b2ff" stroke-width="1.8"/><text x="251" y="159" fill="#c4b2ff" font-size="15" font-weight="600" font-family="inherit" text-anchor="middle">θ</text><line x1="212" y1="168" x2="266.0" y2="74.5" stroke="#c4b2ff" stroke-width="3" marker-end="url(#foundations-arr-c)"/><text x="239.0" y="192" fill="#7fd6e0" font-size="15" font-family="inherit" text-anchor="middle">cos θ</text><text x="276.0" y="126.2" fill="#7fd6e0" font-size="15" font-family="inherit">sin θ</text><text x="332" y="160" fill="#bebaca" font-size="15" font-family="inherit">1</text><text x="92" y="160" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="end">-1</text><text x="202" y="52" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="end">j</text><text x="202" y="296" fill="#bebaca" font-size="15" font-family="inherit" text-anchor="end">-j</text><text x="274.0" y="64.5" fill="#eeedf3" font-size="16" font-weight="600" font-family="inherit">e^(jθ)</text><text x="274.0" y="84.5" fill="#c4b2ff" font-size="15" font-family="inherit">(length r = 1)</text><rect x="424" y="42" width="260" height="236" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/><text x="442" y="72" fill="#eeedf3" font-size="16" font-weight="600" font-family="inherit">Four quarter turns (r = 1)</text><line x1="442" y1="84" x2="666" y2="84" stroke="#4b475c" stroke-width="1"/><text x="442" y="114" fill="#bebaca" font-size="15" font-family="inherit">θ = 0°</text><text x="530" y="114" fill="#bebaca" font-size="15" font-family="inherit">→   1   (right)</text><text x="442" y="142" fill="#bebaca" font-size="15" font-family="inherit">θ = 90°</text><text x="530" y="142" fill="#bebaca" font-size="15" font-family="inherit">→   j   (up)</text><text x="442" y="170" fill="#bebaca" font-size="15" font-family="inherit">θ = 180°</text><text x="530" y="170" fill="#bebaca" font-size="15" font-family="inherit">→  -1   (left)</text><text x="442" y="198" fill="#bebaca" font-size="15" font-family="inherit">θ = -90°</text><text x="530" y="198" fill="#bebaca" font-size="15" font-family="inherit">→  -j   (down)</text><line x1="442" y1="216" x2="666" y2="216" stroke="#4b475c" stroke-width="1"/><text x="442" y="242" fill="#7fd6e0" font-size="15" font-weight="600" font-family="inherit">Size r = √(a² + b²)</text><text x="442" y="264" fill="#c4b2ff" font-size="15" font-weight="600" font-family="inherit">Angle θ = tan⁻¹(b / a)</text></svg><figcaption>A complex number is a length $r$ and an angle $\theta$ on a flat plane. The horizontal piece is the real part and the vertical piece is the imaginary part.</figcaption></figure>

Try two quick examples:

1. **From coordinates to size and angle:** $z = 3 + 4j$ sits $3$ east and $4$ north. Its size is $r = \sqrt{3^2 + 4^2} = \sqrt{25} = 5$. Its angle is $\tan^{-1}(4/3) \approx 0.9273$ radians ($53.13^\circ$).
2. **From size and angle to coordinates:** $z = 2 e^{j\pi/3}$ has length $r = 2$ and angle $\pi/3$ radians ($60^\circ$). Since $\cos 60^\circ = 0.5$ and $\sin 60^\circ \approx 0.8660$:
   $$2 e^{j\pi/3} = 2(0.5 + 0.8660j) = 1.0 + 1.7321j$$

In Python, `j` is built straight into the language, and `cmath.polar` gives size and angle (in radians):

```python
import cmath, math
z = 3 + 4j
r, theta = cmath.polar(z)
print("size:", r, "angle (deg):", round(math.degrees(theta), 2))
```

```text
size: 5.0 angle (deg): 53.13
```

One sign trick helps in the Fourier transform next: flipping $\theta$ to $-\theta$ mirrors the arrow across the horizontal axis, spinning it clockwise instead of counter-clockwise. The size $r$ does not change at all.

:::check Convert $z = 1 - j$ to its size $r$ and angle $\theta$ (in degrees). Remember which quadrant east $1$, south $1$ sits in.
Size: $r = \sqrt{1^2 + (-1)^2} = \sqrt{2} \approx 1.41$. Since it points $1$ step right and $1$ step down, the angle is $-45^\circ$ (or $-\pi/4$ radians).
:::

## How to read an unfamiliar formula

Later pages introduce formulas packed with Greek letters, bars, subscripts, and arrows. Most students freeze because they try to read them left to right like an English sentence. Read them from the inside out instead, using a five-step checklist:

1. **Find the output on the left.** Identify what kind of object pops out: a single number, a probability between $0$ and $1$, a vector, or a chosen word.
2. **Spot the control symbols.** Circle any $\sum$, $\prod$, $\max$, or $\arg\max$, and name the index variable that moves.
3. **Read the innermost piece first.** Cover the outer symbols with your finger and translate the core expression into plain words.
4. **Check constraints and shapes.** Verify that inner matrix dimensions match, outputs sum to $1$ where expected, and extreme values ($0$, negative, huge) behave sensibly.
5. **Plug in two or three tiny numbers.** Real numbers turn abstract symbols into a concrete recipe in seconds.

Apply those five steps to two real formulas you will meet later in this course.

**Example 1: softmax** (turns raw network scores $z_1, \dots, z_K$ into probabilities):

$$p_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$

- Output: $p_i$, one number for class $i$.
- Control symbol: $\sum_{j=1}^{K}$ in the bottom loops over *all* classes $j$ (not just $i$).
- Inside first: $e^{z_i}$ makes every raw score strictly positive, and pushes bigger scores much higher than smaller ones.
- Check: dividing one positive share by the sum of all shares forces every $p_i$ into $(0, 1)$ and makes all $p_i$ add to $1$.
- Test with $z = [1, 2, 0]$: exponentials are $[e^1, e^2, e^0] \approx [2.7183, 7.3891, 1.0000]$. Their sum is $11.1073$. Divide each by the sum: $[0.2447, 0.6652, 0.0900]$. They add to $1.00$, and class $2$ (score $2$) takes two thirds of the total probability.

**Example 2: the mel scale** (converts frequency $f$ in Hz to human-perceived pitch $m$):

$$m = 2595\,\log_{10}\!\left(1 + \frac{f}{700}\right)$$

- Output: $m$, one number (mels).
- Control symbols: none, just plain arithmetic and base-10 log.
- Inside first: $f/700$ measures frequency relative to $700$ Hz. Adding $1$ stops you from ever taking $\log(0)$.
- Check at $f = 0$: $m = 2595 \log_{10}(1) = 0$. As $f$ doubles at high frequencies, $\log_{10}$ grows slowly, matching the ear's reduced sensitivity to high-pitch steps.
- Test with $f = 700$ Hz and $f = 2{,}100$ Hz: at $700$ Hz, $m = 2595 \log_{10}(2) \approx 781.17$. At $2{,}100$ Hz, $1 + 2100/700 = 4$, so $m = 2595 \log_{10}(4) \approx 1562.35$. Jumping $700$ Hz to $2{,}100$ Hz (a $1{,}400$ Hz gap) adds the exact same $781$ mels as jumping $0$ Hz to $700$ Hz.

:::check Apply the five-step check to $\hat{k} = \arg\min_k \lVert x - \mu_k \rVert^2$ (k-means assignment, coming in clustering). What kind of output is $\hat{k}$, what does the inside compute, and what choice wins if $\mu_1 = 2$, $\mu_2 = 10$, and $x = 8$?
The output $\hat{k}$ is an index (which cluster wins), not a distance. The inside computes the squared distance between point $x$ and cluster centre $\mu_k$. For $x = 8$: $(8-2)^2 = 36$ and $(8-10)^2 = 4$. The smaller distance is $4$, so $\hat{k} = 2$.
:::

## Quick recap

- Natural logs turn products of tiny probabilities into sums of moderate negative numbers, keeping computers from rounding to zero and keeping the same winner.
- $\log_2(K)$ counts how many bits (yes-or-no questions) are needed to pick one symbol out of $K$.
- $\sum$ is an adding loop and $\prod$ is a multiplying loop; logs turn $\ln\prod$ into $\sum\ln$.
- Dot product measures how aligned two vectors point; dividing by both lengths gives cosine similarity between $-1$ and $+1$.
- Matrix multiplication $(m \times n)(n \times p) = (m \times p)$ requires matching inner sizes and produces the outer shape.
- The derivative is the local slope; subtract a small step times the slope to reduce a loss, and use the chain rule to multiply slopes through nested layers.
- Bayes' rule flips $P(X \mid W)$ into $P(W \mid X)$. Use `max` for the best score and `argmax` for the winning choice; the shared denominator $P(X)$ can be ignored when picking the winner.
- Variance is average squared distance from the mean; a Gaussian is a probability *density* whose total area is $1$, so narrow peaks can rise above $1$.
- A complex number $a + jb = r e^{j\theta}$ carries a size $r$ and an angle $\theta$; $j$ marks the vertical axis.
- Read any new formula from the inside out: find the output, spot loop symbols, translate the core, check constraints, and test tiny numbers.

## Key terms

- **Logarithm**: The inverse of exponentiation, turning multiplication into addition and division into subtraction.
- **Natural logarithm**: Logarithm with base $e \approx 2.7183$, written $\ln$, and the default meaning of $\log$ in these lessons.
- **Bit**: A single binary choice ($0$ or $1$); $\log_2(K)$ bits label one entry from $K$ possibilities.
- **Vector**: An ordered list of numbers, pictured as an arrow from the origin.
- **Norm**: The geometric length of a vector, computed as the square root of the sum of its squared entries.
- **Dot product**: The sum of element-by-element products of two equal-length vectors, measuring their alignment.
- **Cosine similarity**: The dot product divided by both vector lengths, staying between $-1$ and $+1$ regardless of scale.
- **Matrix**: A rectangular grid of numbers with shape rows by columns, applying one dot product per row to an input vector.
- **Transpose**: Flipping a matrix across its diagonal so rows become columns and columns become rows.
- **Derivative**: The local slope of a function, showing how fast the output changes per tiny step in the input.
- **Partial derivative**: The slope of a multi-variable function with respect to one variable while holding all others fixed.
- **Chain rule**: Multiplying local slopes along nested steps to find the overall slope from input to output.
- **Joint probability**: The probability that two events occur together, written $P(A, B)$.
- **Conditional probability**: The probability of event $A$ given that event $B$ is known to have occurred, written $P(A \mid B)$.
- **Independent**: Two events where knowing one does not change the probability of the other, so $P(A, B) = P(A)\,P(B)$.
- **Bayes' rule**: The identity flipping a likelihood $P(X \mid W)$ and prior $P(W)$ into a posterior $P(W \mid X)$.
- **Argmax**: The input choice that produces the largest value, as opposed to `max`, which returns the largest value itself.
- **Variance**: The average squared distance of numbers from their mean; its square root is the standard deviation.
- **Probability density**: Height per unit width of a continuous distribution; its total area equals $1$, so individual values can exceed $1$.
- **Complex number**: A pair of real and imaginary parts $a + jb$, representing a length $r$ and an angle $\theta$ on a flat plane.

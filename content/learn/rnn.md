After [sliding small detectors with CNNs](learn-cnn.html), a network can spot a local sound pattern anywhere in a spectrogram. A fixed-width window is not memory, though: when a sentence runs for thirty words or an utterance runs for ten seconds, a small filter cannot track what happened near the start. **Recurrent Neural Networks (RNNs)** solve this by carrying a running summary from one time step to the next. Here you learn hidden states and unrolling, backpropagation through time, vanishing and exploding gradients, gated **LSTM** and **GRU** cells, encoder-decoder models with **attention** and **coverage**, and how RNN attention leads directly into the Transformer.

:::pre Before you start
- Matrix times vector, dot product, slope, and the chain rule: [Maths you need first](learn-foundations.html).
- Neurons, sigmoid, tanh, softmax, cross-entropy, gradient descent, and backpropagation: [Neural network basics](learn-nets.html).
- Sliding windows and 2-D feature grids: [CNNs for speech](learn-cnn.html).
- Sequential dependence and why ordering matters in speech: [Hidden Markov models](learn-hmm.html).
:::

## Why a window is not memory, and how an RNN unrolls

**The problem.** Picture listening to the sentence: *"The speaker who recorded the demo tapes in the quiet studio yesterday **was** tired."* To choose *"was"* instead of *"were"*, you have to remember the singular noun *"speaker"* eleven words earlier. A fixed-width CNN filter spans only a handful of frames or words, so by the time it reaches the verb, *"speaker"* has fallen off the edge of the window. Even if you widen the window, speech recordings vary wildly in length, from one syllable to a full minute, and a fixed input layer cannot accept arbitrary lengths without truncation or heavy padding.

**The idea.** Instead of looking at a whole sequence at once, read it one step at a time while keeping a small notepad. After reading each word or audio frame, glance at your previous notes and the new input, update the notes, and move forward. That notepad is a **hidden state**.

**The mechanism.** Let the input sequence be $x_1, x_2, \dots, x_T$, where each $x_t$ is a feature vector at time step $t$ (for example, a log-mel frame or a word vector). Let $h_t$ be the **hidden state** vector at step $t$, starting from an initial state $h_0$ (usually all zeros). A **plain RNN** (sometimes called an Elman or vanilla RNN) computes the next state and an optional output $y_t$ using:

$$h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$$

$$y_t = W_y h_t + b_y$$

Here:
- $W_x$ is the **input-to-hidden weight matrix** that decides how the current input $x_t$ enters the state.
- $W_h$ is the **recurrent (hidden-to-hidden) weight matrix** that mixes in the previous state $h_{t-1}$.
- $b$ is a bias vector, and $\tanh$ squashes every coordinate into $(-1, 1)$ so values stay bounded across repeated updates.
- $W_y$ and $b_y$ project the hidden state to the task output (for classification, followed by softmax).

The crucial rule is **weight sharing across time**: the exact same matrices $W_x$, $W_h$, and $W_y$ are reused at step $1$, step $2$, and step $100$. When you draw the loop expanded across time steps, that view is called **unrolling**. Because every step shares the same weights, the number of trainable parameters stays constant whether the sequence has $5$ frames or $500$. If $x_t$ has length $m$ and $h_t$ has length $d$, then the recurrent cell has $d \cdot m$ entries in $W_x$, $d \cdot d$ entries in $W_h$, and $d$ entries in $b$, for a total of $d(d + m) + d$ parameters regardless of sequence length $T$.

<figure><svg viewBox="0 0 700 265" role="img" aria-label="A folded RNN cell with a self-loop next to its unrolled version over three time steps t=1, t=2, and t=3 sharing weights Wx, Wh, and Wy.">
  <defs>
    <marker id="rnn-arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1 L 9 5 L 1 9 z" fill="#9691a5"/>
    </marker>
    <marker id="rnn-arr1-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1 L 9 5 L 1 9 z" fill="#c4b2ff"/>
    </marker>
  </defs>
  <text x="90" y="28" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">Folded</text>
  <text x="455" y="28" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">Unrolled across time (shared weights)</text>
  <text x="90" y="64" fill="#7fd6e0" font-family="inherit" font-size="16" text-anchor="middle">y_t</text>
  <line x1="90" y1="110" x2="90" y2="73" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr1)"/>
  <text x="108" y="96" fill="#bebaca" font-family="inherit" font-size="15">W_y</text>
  <path d="M 122 132 C 170 102, 170 178, 122 148" fill="none" stroke="#c4b2ff" stroke-width="2.2" marker-end="url(#rnn-arr1-hi)"/>
  <text x="163" y="145" fill="#c4b2ff" font-family="inherit" font-size="15">W_h</text>
  <rect x="58" y="112" width="64" height="56" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
  <text x="90" y="146" fill="#eeedf3" font-family="inherit" font-size="17" text-anchor="middle">h_t</text>
  <line x1="90" y1="212" x2="90" y2="172" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr1)"/>
  <text x="108" y="198" fill="#bebaca" font-family="inherit" font-size="15">W_x</text>
  <text x="90" y="236" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">x_t</text>
  <text x="218" y="147" fill="#9691a5" font-family="inherit" font-size="24" text-anchor="middle">=</text>
  <text x="266" y="146" fill="#bebaca" font-family="inherit" font-size="16" text-anchor="middle">h_0</text>
  <line x1="284" y1="140" x2="313" y2="140" stroke="#c4b2ff" stroke-width="2.2" marker-end="url(#rnn-arr1-hi)"/>
  <rect x="317" y="112" width="64" height="56" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
  <text x="349" y="146" fill="#eeedf3" font-family="inherit" font-size="17" text-anchor="middle">h_1</text>
  <line x1="349" y1="110" x2="349" y2="73" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr1)"/>
  <text x="366" y="96" fill="#bebaca" font-family="inherit" font-size="15">W_y</text>
  <text x="349" y="64" fill="#7fd6e0" font-family="inherit" font-size="16" text-anchor="middle">y_1</text>
  <line x1="349" y1="212" x2="349" y2="172" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr1)"/>
  <text x="366" y="198" fill="#bebaca" font-family="inherit" font-size="15">W_x</text>
  <text x="349" y="236" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">x_1</text>
  <line x1="383" y1="140" x2="439" y2="140" stroke="#c4b2ff" stroke-width="2.2" marker-end="url(#rnn-arr1-hi)"/>
  <text x="411" y="129" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">W_h</text>
  <rect x="443" y="112" width="64" height="56" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
  <text x="475" y="146" fill="#eeedf3" font-family="inherit" font-size="17" text-anchor="middle">h_2</text>
  <line x1="475" y1="110" x2="475" y2="73" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr1)"/>
  <text x="492" y="96" fill="#bebaca" font-family="inherit" font-size="15">W_y</text>
  <text x="475" y="64" fill="#7fd6e0" font-family="inherit" font-size="16" text-anchor="middle">y_2</text>
  <line x1="475" y1="212" x2="475" y2="172" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr1)"/>
  <text x="492" y="198" fill="#bebaca" font-family="inherit" font-size="15">W_x</text>
  <text x="475" y="236" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">x_2</text>
  <line x1="509" y1="140" x2="565" y2="140" stroke="#c4b2ff" stroke-width="2.2" marker-end="url(#rnn-arr1-hi)"/>
  <text x="537" y="129" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">W_h</text>
  <rect x="569" y="112" width="64" height="56" rx="10" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
  <text x="601" y="146" fill="#eeedf3" font-family="inherit" font-size="17" text-anchor="middle">h_3</text>
  <line x1="601" y1="110" x2="601" y2="73" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr1)"/>
  <text x="618" y="96" fill="#bebaca" font-family="inherit" font-size="15">W_y</text>
  <text x="601" y="64" fill="#7fd6e0" font-family="inherit" font-size="16" text-anchor="middle">y_3</text>
  <line x1="601" y1="212" x2="601" y2="172" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr1)"/>
  <text x="618" y="198" fill="#bebaca" font-family="inherit" font-size="15">W_x</text>
  <text x="601" y="236" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">x_3</text>
  <line x1="635" y1="140" x2="676" y2="140" stroke="#9691a5" stroke-width="2" stroke-dasharray="5 4" marker-end="url(#rnn-arr1)"/>
  <text x="349" y="257" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">t = 1</text>
  <text x="475" y="257" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">t = 2</text>
  <text x="601" y="257" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">t = 3</text>
</svg><figcaption>The same recurrent cell (left) unrolled across three steps (right). Every step reuses the exact same matrices $W_x$, $W_h$, and $W_y$.</figcaption></figure>

**Worked example.** Take a 2-unit hidden state ($d=2$) and 2-unit input ($m=2$) with:

$$W_x = \begin{bmatrix} 0.5 & 0 \\ 0 & 0.5 \end{bmatrix}, \quad W_h = \begin{bmatrix} 0.4 & 0.2 \\ -0.2 & 0.4 \end{bmatrix}, \quad b = \begin{bmatrix} 0.1 \\ -0.1 \end{bmatrix}, \quad h_0 = \begin{bmatrix} 0 \\ 0 \end{bmatrix}.$$

Feed three inputs: $x_1 = [1, 0]^\top$, $x_2 = [0, 2]^\top$, $x_3 = [1, 1]^\top$.

- **Step $t = 1$:**
  - $W_x x_1 = [0.5, 0]^\top$ and $W_h h_0 = [0, 0]^\top$.
  - $z_1 = [0.5, 0]^\top + [0, 0]^\top + [0.1, -0.1]^\top = [0.6, -0.1]^\top$.
  - $h_1 = [\tanh(0.6), \tanh(-0.1)]^\top = [0.5370, -0.0997]^\top$.

- **Step $t = 2$:**
  - $W_x x_2 = [0, 1.0]^\top$.
  - $W_h h_1 = [0.4(0.5370) + 0.2(-0.0997),\; -0.2(0.5370) + 0.4(-0.0997)]^\top = [0.1949, -0.1473]^\top$.
  - $z_2 = [0, 1.0]^\top + [0.1949, -0.1473]^\top + [0.1, -0.1]^\top = [0.2949, 0.7527]^\top$.
  - $h_2 = [\tanh(0.2949), \tanh(0.7527)]^\top = [0.2866, 0.6368]^\top$.

- **Step $t = 3$:**
  - $W_x x_3 = [0.5, 0.5]^\top$.
  - $W_h h_2 = [0.4(0.2866) + 0.2(0.6368),\; -0.2(0.2866) + 0.4(0.6368)]^\top = [0.2420, 0.1974]^\top$.
  - $z_3 = [0.5, 0.5]^\top + [0.2420, 0.1974]^\top + [0.1, -0.1]^\top = [0.8420, 0.5974]^\top$.
  - $h_3 = [\tanh(0.8420), \tanh(0.5974)]^\top = [0.6869, 0.5352]^\top$.

Notice that $h_3$ still carries traces of $x_1$ and $x_2$ because $h_1$ flowed into $h_2$, and $h_2$ flowed into $h_3$. Notice too that you could **not** compute $h_3$ until $h_1$ and $h_2$ were finished. That sequential dependency will matter later when we compare RNNs with Transformers.

:::check If a plain RNN processes a 40-frame utterance instead of a 20-frame utterance, how does the number of trainable weights change?
It does not change at all. Every step reuses the same $W_x$, $W_h$, and $b$ (and $W_y, b_y$). Only the number of unrolled steps and the computation time double.
:::

## Training through time, and vanishing and exploding gradients

**The problem.** Unrolling turns an RNN into a deep feed-forward graph with $T$ layers stacked sideways. To adjust $W_h$ after reading a mistake at step $t = 50$, you need to know how a tiny tweak in $W_h$ back at step $t = 1$ changed the loss at step $t = 50$.

**The idea.** Run standard backpropagation backwards through the unrolled graph, one step at a time, and add up the gradient contributions to the shared matrices. If you pass a message through fifty translators in a row and each translator either whispers slightly softer or shouts slightly louder than the last, by the fiftieth person the message is either silence or an ear-splitting scream.

**The mechanism.** This algorithm is **backpropagation through time (BPTT)**. Suppose the total loss is the sum of step losses, $L = \sum_{t=1}^{T} L_t$. To see how the loss $L_t$ at step $t$ depends on an earlier hidden state $h_k$ ($k < t$), apply the chain rule repeatedly along the chain:

$$\frac{\partial L_t}{\partial h_k} = \frac{\partial L_t}{\partial h_t} \prod_{j=k+1}^{t} \frac{\partial h_j}{\partial h_{j-1}}$$

For a plain RNN with $h_j = \tanh(W_h h_{j-1} + W_x x_j + b)$, the derivative of $\tanh(z)$ is $1 - \tanh^2(z) = 1 - h_j^2$ (derived in [Neural network basics](learn-nets.html)). So each single-step factor is:

$$\frac{\partial h_j}{\partial h_{j-1}} = \operatorname{diag}(1 - h_j^2)\, W_h$$

In a 1-D (scalar) RNN, that is just $(1 - h_j^2)\, w_h$ multiplied together $t - k$ times. For a matrix $W_h$, the size of repeated multiplication is governed by the **largest singular value** of $W_h$ together with the $\tanh$ slopes $(1 - h_j^2) \in (0, 1]$.

Two failures happen when $t - k$ is large:
- **Vanishing gradient:** each factor pulls the magnitude below $1$. Multiplied many times, the gradient shrinks exponentially toward $0$. Early time steps receive almost no learning signal, so the RNN cannot learn long-range clues.
- **Exploding gradient:** each factor pushes the magnitude above $1$. Multiplied many times, the gradient grows exponentially until weight updates blow up and become `NaN`.

On very long sequences, full BPTT is also slow and memory-heavy, so practitioners often use **truncated BPTT**: cut the backward pass after a fixed window of steps (say 30), while still carrying the hidden state value forward.

**Worked example.** Compare multiplying the same step factor $50$ times (just half a second of 10 ms speech frames):

| Step factor | After 10 steps | After 20 steps | After 50 steps | Outcome |
| :--- | :---: | :---: | :---: | :--- |
| $0.5$ | $0.000977$ | $9.54 \times 10^{-7}$ | $8.88 \times 10^{-16}$ | Vanishes completely |
| $0.9$ | $0.349$ | $0.122$ | $0.00515$ | Less than 1% survives |
| $1.1$ | $2.59$ | $6.73$ | $117.4$ | Rapid growth |
| $1.5$ | $57.7$ | $3{,}325$ | $6.38 \times 10^{8}$ | Explodes violently |

Even a well-behaved scalar RNN runs into trouble fast. Suppose $h_j = 0.8$ and $w_h = 0.8$ at every step:
- The $\tanh$ slope is $1 - 0.8^2 = 1 - 0.64 = 0.36$.
- One step factor is $0.36 \times 0.8 = 0.288$.
- After just $5$ steps, $0.288^5 = 0.00198$ (under $0.2\%$ of the gradient remains).
- After $10$ steps, $0.288^{10} = 3.93 \times 10^{-6}$.

**Gradient clipping** fixes exploding gradients by capping the length (norm) of the gradient vector $g$ at a threshold $\tau$: if $\|g\| > \tau$, replace $g$ with $g \cdot (\tau / \|g\|)$. Take $g = [12, -16]^\top$ and $\tau = 5$. Its length is $\|g\| = \sqrt{12^2 + (-16)^2} = \sqrt{144 + 256} = 20 > 5$. Rescaling gives:

$$g_{\text{clipped}} = [12, -16]^\top \cdot \frac{5}{20} = [3, -4]^\top,$$

which points in the exact same direction but has length $\sqrt{9 + 16} = 5$. Clipping only shrinks vectors that are too big; it cannot rescue a gradient that has already shrunk to $10^{-15}$.

:::trap Clipping does not fix vanishing gradients
Gradient clipping stops exploding gradients from wrecking weights. It does nothing when gradients shrink to zero. Fixing vanishing gradients across long spans requires changing the architecture, typically with **gated cells** (LSTM or GRU) or shortcuts like attention and residual connections.
:::

:::check A scalar RNN has step factor $(1 - h_j^2) w_h = 0.6$ for 10 consecutive steps. Roughly how much of the gradient survives, and would gradient clipping help?
$0.6^{10} = 0.00605$, so about $0.6\%$ survives. Gradient clipping would not help because the gradient is vanishing (too small), not exploding (too large).
:::

{{pyq:S22_4}}

## Gates and the LSTM cell

**The problem.** In a plain RNN, every single step passes the entire hidden state through a matrix multiply $W_h$ and a squashing $\tanh$. Nothing is protected: useful facts from step $3$ get blended and overwritten by step $10$, and the backward gradient keeps getting multiplied by $(1 - h_j^2) W_h$.

**The idea.** Add a separate, quiet memory track called the **cell state** $c_t$ that runs straight along the top of the cell like a conveyor belt. Items stay on the belt untouched unless a valve opens to remove them or drop new items onto the belt. Those learnable valves are called **gates**.

### Element-wise multiplication

Before writing the equations, remember what the symbol $\odot$ (**element-wise** or Hadamard product) means. You multiply matching entries of two same-length vectors one by one, returning a vector of the same length:

$$[0.5, 0.2] \odot [4, 10] = [0.5 \times 4,\; 0.2 \times 10] = [2.0, 2.0].$$

Because a gate outputs numbers in $(0, 1)$, multiplying by a gate acts like a dimmer switch on each memory slot: $0$ blocks that slot, $1$ lets it pass unchanged, and $0.5$ halves it.

**The mechanism.** A **Long Short-Term Memory (LSTM)** cell keeps two state vectors: the long-term **cell state** $c_t$ and the exposed **hidden state** $h_t$. At time step $t$, it concatenates the previous hidden state and the current input into one vector $[h_{t-1}, x_t]$ (often written $[h_{t-1}; x_t]$), and computes three sigmoid gates plus one $\tanh$ candidate:

1. **Forget gate ($f_t$):** chooses which slots of the old memory $c_{t-1}$ to keep ($\approx 1$) or erase ($\approx 0$):
   $$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$$

2. **Input gate ($i_t$):** chooses which slots of new information to write into memory:
   $$i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$$

3. **Candidate cell state ($\tilde{c}_t$):** proposes new signed values in $(-1, 1)$ that could be added to memory:
   $$\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c)$$

4. **Cell state update ($c_t$):** scales the old memory by $f_t$ and **adds** the gated candidate:
   $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

5. **Output gate ($o_t$) and hidden state ($h_t$):** squashes the updated cell state into $(-1, 1)$ with $\tanh$ and filters which slots become the visible output $h_t$ (sent both to the next step and upward to the next layer or classifier):
   $$o_t = \sigma(W_o [h_{t-1}, x_t] + b_o), \qquad h_t = o_t \odot \tanh(c_t)$$

Look at the activation roles. All three **gates** ($f_t, i_t, o_t$) use the **sigmoid** $\sigma$ because valves need values in $(0, 1)$. The **candidate** $\tilde{c}_t$ and the **cell-state readout** use $\tanh$ because memory content needs signed values in $(-1, 1)$ that can both increase and decrease slots.

Why does this stop vanishing gradients? Look at the derivative of the additive cell-state update with respect to $c_{t-1}$:

$$\frac{\partial c_t}{\partial c_{t-1}} = f_t$$

Along the cell-state highway, the gradient flows back mostly multiplied by $f_t$, not by a dense matrix $W_h$ and not by a saturating $\tanh$ derivative. If the forget gate stays open ($f_t \approx 1$), early memories and their gradients travel many steps nearly intact.

<figure><svg viewBox="0 0 700 320" role="img" aria-label="LSTM cell architecture showing the cell state track across the top, forget gate f_t, input gate i_t, candidate state c_tilde_t, output gate o_t, element-wise multiply and add nodes, and hidden state h_t.">
  <defs>
    <marker id="rnn-arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1 L 9 5 L 1 9 z" fill="#9691a5"/>
    </marker>
    <marker id="rnn-arr2-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1 L 9 5 L 1 9 z" fill="#7fd6e0"/>
    </marker>
  </defs>
  <rect x="86" y="26" width="528" height="226" rx="18" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
  <text x="26" y="64" fill="#7fd6e0" font-family="inherit" font-size="16">c_{t-1}</text>
  <line x1="76" y1="58" x2="152" y2="58" stroke="#7fd6e0" stroke-width="2.5" marker-end="url(#rnn-arr2-c)"/>
  <circle cx="172" cy="58" r="16" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
  <text x="172" y="64" fill="#eeedf3" font-family="inherit" font-size="18" text-anchor="middle">×</text>
  <line x1="190" y1="58" x2="294" y2="58" stroke="#7fd6e0" stroke-width="2.5" marker-end="url(#rnn-arr2-c)"/>
  <circle cx="314" cy="58" r="16" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
  <text x="314" y="64" fill="#eeedf3" font-family="inherit" font-size="19" text-anchor="middle">+</text>
  <line x1="332" y1="58" x2="626" y2="58" stroke="#7fd6e0" stroke-width="2.5" marker-end="url(#rnn-arr2-c)"/>
  <text x="634" y="64" fill="#7fd6e0" font-family="inherit" font-size="16">c_t</text>
  <text x="424" y="45" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">cell state (memory track)</text>
  <line x1="518" y1="58" x2="518" y2="85" stroke="#7fd6e0" stroke-width="2" marker-end="url(#rnn-arr2-c)"/>
  <rect x="488" y="90" width="60" height="32" rx="7" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
  <text x="518" y="111" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">tanh</text>
  <line x1="518" y1="122" x2="518" y2="145" stroke="#7fd6e0" stroke-width="2" marker-end="url(#rnn-arr2-c)"/>
  <circle cx="518" cy="165" r="16" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
  <text x="518" y="171" fill="#eeedf3" font-family="inherit" font-size="18" text-anchor="middle">×</text>
  <circle cx="314" cy="120" r="16" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
  <text x="314" y="126" fill="#eeedf3" font-family="inherit" font-size="18" text-anchor="middle">×</text>
  <line x1="314" y1="104" x2="314" y2="78" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr2)"/>
  <text x="20" y="232" fill="#eeedf3" font-family="inherit" font-size="16">h_{t-1}</text>
  <line x1="74" y1="226" x2="432" y2="226" stroke="#9691a5" stroke-width="2"/>
  <text x="118" y="302" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">x_t</text>
  <line x1="118" y1="282" x2="118" y2="226" stroke="#9691a5" stroke-width="2"/>
  <text x="164" y="216" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">[h_{t-1}, x_t]</text>
  <line x1="172" y1="226" x2="172" y2="199" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr2)"/>
  <rect x="144" y="160" width="56" height="34" rx="7" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
  <text x="172" y="182" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">σ</text>
  <line x1="172" y1="160" x2="172" y2="78" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr2)"/>
  <text x="155" y="138" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="end">f_t</text>
  <text x="172" y="276" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">forget</text>
  <line x1="258" y1="226" x2="258" y2="199" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr2)"/>
  <rect x="230" y="160" width="56" height="34" rx="7" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
  <text x="258" y="182" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">σ</text>
  <path d="M 258 160 L 258 120 L 294 120" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr2)"/>
  <text x="245" y="135" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="end">i_t</text>
  <text x="258" y="276" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">input</text>
  <line x1="354" y1="226" x2="354" y2="199" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr2)"/>
  <rect x="324" y="160" width="60" height="34" rx="7" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
  <text x="354" y="182" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">tanh</text>
  <path d="M 354 160 L 354 120 L 334 120" fill="none" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr2)"/>
  <text x="366" y="138" fill="#7fd6e0" font-family="inherit" font-size="15">c_t</text>
  <text x="366" y="126" fill="#7fd6e0" font-family="inherit" font-size="15">~</text>
  <text x="354" y="276" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">candidate</text>
  <line x1="432" y1="226" x2="432" y2="199" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr2)"/>
  <rect x="404" y="160" width="56" height="34" rx="7" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
  <text x="432" y="182" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">σ</text>
  <line x1="460" y1="165" x2="498" y2="165" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr2)"/>
  <text x="479" y="154" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">o_t</text>
  <text x="432" y="276" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">output</text>
  <line x1="534" y1="165" x2="626" y2="165" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr2)"/>
  <text x="634" y="171" fill="#eeedf3" font-family="inherit" font-size="16">h_t</text>
  <line x1="572" y1="165" x2="572" y2="28" stroke="#9691a5" stroke-width="2" stroke-dasharray="4 4"/>
  <line x1="572" y1="28" x2="572" y2="14" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr2)"/>
  <text x="588" y="20" fill="#bebaca" font-family="inherit" font-size="15">h_t (up)</text>
</svg><figcaption>One LSTM cell at step $t$. The three purple $\sigma$ boxes are sigmoid valves in $(0, 1)$; the two cyan $\tanh$ boxes produce signed values in $(-1, 1)$. Circles mark element-wise multiply ($\times$) and add ($+$).</figcaption></figure>

**Worked example.** Trace a 1-D LSTM cell ($d=1, m=1$) for one step. Suppose $c_{t-1} = 0.8$, $h_{t-1} = 0.5$, and $x_t = 1.0$, with weights $[w_h, w_x]$ and biases:
- Forget: $W_f = [0.4, 0.6]$, $b_f = 0.2$
- Input: $W_i = [0.2, 0.8]$, $b_i = -0.4$
- Candidate: $W_c = [0.5, 0.5]$, $b_c = 0.0$
- Output: $W_o = [0.6, 0.4]$, $b_o = 0.1$

Compute each line in order:
1. $f_t = \sigma(0.4 \cdot 0.5 + 0.6 \cdot 1.0 + 0.2) = \sigma(1.0) = 0.7311$. (Keep about $73\%$ of the old cell state.)
2. $i_t = \sigma(0.2 \cdot 0.5 + 0.8 \cdot 1.0 - 0.4) = \sigma(0.5) = 0.6225$. (Write about $62\%$ of the candidate.)
3. $\tilde{c}_t = \tanh(0.5 \cdot 0.5 + 0.5 \cdot 1.0 + 0.0) = \tanh(0.75) = 0.6351$.
4. $c_t = f_t \cdot 0.8 + i_t \cdot \tilde{c}_t = 0.5848 + 0.3954 = 0.9802$ (keeping full precision in the intermediate products).
5. $o_t = \sigma(0.6 \cdot 0.5 + 0.4 \cdot 1.0 + 0.1) = \sigma(0.8) = 0.6900$. (Expose about $69\%$ of $\tanh(c_t)$.)
6. $h_t = 0.6900 \cdot \tanh(0.9802) = 0.6900 \cdot 0.7532 = 0.5197$.

Here is the exact same step in Python:

```python
import math
sig = lambda z: 1.0 / (1.0 + math.exp(-z))
c_prev, h_prev, x = 0.8, 0.5, 1.0
f = sig(0.4 * h_prev + 0.6 * x + 0.2)
i = sig(0.2 * h_prev + 0.8 * x - 0.4)
c_tilde = math.tanh(0.5 * h_prev + 0.5 * x + 0.0)
c = f * c_prev + i * c_tilde
o = sig(0.6 * h_prev + 0.4 * x + 0.1)
h = o * math.tanh(c)
print(f"f={f:.4f}  i={i:.4f}  c_tilde={c_tilde:.4f}")
print(f"c={c:.4f}  o={o:.4f}  h={h:.4f}")
```

Output:

```text
f=0.7311  i=0.6225  c_tilde=0.6351
c=0.9802  o=0.6900  h=0.5197
```

:::check Suppose an LSTM wants to preserve a clue stored in slot 3 of $c_{t-1}$ while ignoring the current noisy input. What values should $f_t$ and $i_t$ take in slot 3, and what happens to $c_t$ and the backward gradient there?
Set $f_t \approx 1$ and $i_t \approx 0$ in slot 3. Then $c_t \approx 1 \cdot c_{t-1} + 0 \cdot \tilde{c}_t = c_{t-1}$, and the backward gradient $\partial c_t / \partial c_{t-1} \approx 1$ passes straight through unchanged.
:::

{{pyq:S22_5}}

{{pyq:S22_9}}

## The GRU: a lighter gated cell

**The problem.** Each LSTM cell has four separate weight matrices ($W_f, W_i, W_c, W_o$) and carries two state vectors ($c_t$ and $h_t$). That is four times the parameter count of a plain RNN of the same hidden size.

**The idea.** The **Gated Recurrent Unit (GRU)** trims the LSTM down to one state vector $h_t$ and two gates: an **update gate** that trades off old state against new state, and a **reset gate** that decides how much old state to use when proposing the new candidate.

**The mechanism.** At step $t$:
- **Update gate ($z_t$):** $z_t = \sigma(W_z [h_{t-1}, x_t] + b_z)$
- **Reset gate ($r_t$):** $r_t = \sigma(W_r [h_{t-1}, x_t] + b_r)$
- **Candidate state ($\tilde{h}_t$):** $\tilde{h}_t = \tanh(W_h [r_t \odot h_{t-1}, x_t] + b_h)$
- **New hidden state ($h_t$):** $h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$

Read the last equation closely: $(1 - z_t)$ acts like the forget gate and $z_t$ acts like the input gate, tied together so they always sum to $1$. If $z_t = 0$, the cell copies $h_{t-1}$ straight through; if $z_t = 1$, it replaces $h_{t-1}$ entirely with $\tilde{h}_t$.

**Worked example.** Take a 1-D GRU with $h_{t-1} = 1.0$, $x_t = 0.4$, $W_h = [1.0, 0.5]$, $b_h = 0$, and suppose the gates give $z_t = 0.2$ and $r_t = 0.5$:
- Reset the old state inside the candidate: $r_t \cdot h_{t-1} = 0.5 \cdot 1.0 = 0.5$.
- Candidate: $\tilde{h}_t = \tanh(1.0 \cdot 0.5 + 0.5 \cdot 0.4) = \tanh(0.7) = 0.6044$.
- Blend: $h_t = (1 - 0.2) \cdot 1.0 + 0.2 \cdot 0.6044 = 0.8000 + 0.1209 = 0.9209$.

Because the update gate is small ($0.2$), $80\%$ of the old state carries straight forward.

| Cell type | State vectors | Gates | Weight matrices | Params for $d=4, m=3$ |
| :--- | :---: | :---: | :---: | :---: |
| Plain RNN | $1$ ($h_t$) | $0$ | $1$ | $1 \times (4(4+3)+4) = 32$ |
| GRU | $1$ ($h_t$) | $2$ ($z_t, r_t$) | $3$ | $3 \times (4(4+3)+4) = 96$ |
| LSTM | $2$ ($c_t, h_t$) | $3$ ($f_t, i_t, o_t$) | $4$ | $4 \times (4(4+3)+4) = 128$ |

The LSTM gives finer control because forgetting and writing are separate; the GRU is leaner and often trains faster with fewer parameters.

:::check In a GRU, can a slot simultaneously keep 100% of $h_{t-1}$ and add 100% of the candidate state $\tilde{h}_t$?
No. The weights on $h_{t-1}$ and $\tilde{h}_t$ are $(1 - z_t)$ and $z_t$, which always sum to $1$. An LSTM can do both because its forget gate $f_t$ and input gate $i_t$ are independent.
:::

## Encoder-decoder models and the fixed-vector bottleneck

**The problem.** In translation, speech recognition, and image captioning, the input and output do not share the same length or line up one-to-one. A 120-frame recording of *"open the door"* produces three words, not 120 words. A single RNN emitting one output per input frame cannot handle mismatched lengths directly.

**The idea.** Split the network into two specialists. An **encoder** reads the entire input and summarises it. A **decoder** then writes the output sequence one token at a time, feeding each generated token back in as its next input (**autoregressive** generation) until it emits a special **end-of-sequence** marker (`<eos>`).

**The mechanism.** In a classical RNN **encoder-decoder** (or **seq2seq**) model:
1. The encoder RNN reads $(x_1, \dots, x_S)$ and produces hidden states $(h_1, \dots, h_S)$.
2. Everything before the end is thrown away; only the single final vector $h_S$ (called a **fixed-length context vector**) is handed to initialise the decoder state $s_0$.
3. At each decoder step $t = 1, \dots, T$, the decoder takes the previous output token $y_{t-1}$ (starting with `<bos>` at $t = 1$) and its previous state $s_{t-1}$, computes $s_t$, and predicts a probability distribution over the next token $y_t$.

Here lies the **fixed-vector bottleneck**. Whether the input has $4$ words or $40$ words, it must squeeze into the exact same vector size (say $256$ numbers). For a $4$-word sentence, each word effectively gets $256 / 4 = 64$ numbers of storage. For a $40$-word sentence, each word gets $256 / 40 = 6.4$ numbers. Early words fade or get overwritten before the decoder even starts writing. On real translation benchmarks, accuracy drops steeply as input sentences get longer.

The same encoder-decoder idea also pairs **different neural architectures** when the input and output live in different worlds. In **image captioning**, the input is a 2-D grid of pixels (spatial structure: edges, textures, objects), so a **CNN encoder** fits best. The output is a variable-length sentence where each word depends on previous words, so an **RNN (LSTM or GRU) decoder** fits best. Reversing the pair or using a CNN decoder throws away that match between architecture and data type.

:::check Why is squeezing a 40-word sentence into a single 256-number final state harder than squeezing a 4-word sentence into it, and why is a CNN encoder paired with an RNN decoder for image captioning?
A 256-number vector gives a fixed budget of storage, so ten times as many words must compete for the same space and early details are overwritten. For captioning, pixels form a 2-D spatial grid (best handled by a CNN encoder), whereas a caption is a variable-length word sequence (best generated by an RNN decoder).
:::

{{pyq:M25_3}}

{{pyq:M25_7}}

## Attention: looking back at every encoder state

**The problem.** Throwing away $h_1, \dots, h_{S-1}$ forces the encoder to stuff an entire utterance or sentence into $h_S$, which collapses on long inputs.

**The idea.** Keep all encoder states $(h_1, \dots, h_S)$ spread out on a desk. At each decoder step $t$, let the decoder glance back across the desk, score how relevant each encoder state is for the word it needs right now, and read a custom weighted blend of them. That mechanism is **attention**.

**The mechanism.** At every decoder step $t$, let $s$ denote the decoder state used as the query ($s_{t-1}$ in Bahdanau-style attention, or $s_t$ in Luong-style attention). Attention runs four steps:

1. **Compute alignment scores** between $s$ and every encoder state $h_i$ ($i = 1, \dots, S$):
   $$e_{ti} = \operatorname{score}(s, h_i)$$
   Three popular scoring functions are used:
   - **Dot-product:** $\operatorname{score}(s, h_i) = s^\top h_i$. No extra parameters; requires $s$ and $h_i$ to have the same length. (The scaled version divides by $\sqrt{d}$.)
   - **General (multiplicative / bilinear, Luong):** $\operatorname{score}(s, h_i) = s^\top W_a h_i$. A learned matrix $W_a$ lets $s$ and $h_i$ have different sizes.
   - **Additive / concat (Bahdanau):** $\operatorname{score}(s, h_i) = v_a^\top \tanh(W_a [s; h_i])$, equivalently $v_a^\top \tanh(W_1 s + W_2 h_i)$. A tiny one-hidden-layer MLP scores the pair using learned matrices $W_1, W_2$ and vector $v_a$.

2. **Normalize scores with softmax** across all encoder positions $i = 1, \dots, S$ to get **attention weights** $\alpha_{ti}$:
   $$\alpha_{ti} = \frac{\exp(e_{ti})}{\sum_{k=1}^{S} \exp(e_{tk})}$$
   Every weight is positive, and for a fixed decoder step $t$, the weights sum to $1$: $\sum_{i=1}^{S} \alpha_{ti} = 1$.

3. **Form the dynamic context vector** as a weighted average of the encoder states:
   $$c_t = \sum_{i=1}^{S} \alpha_{ti} h_i$$

4. **Predict the output token** by combining $c_t$ with the decoder state (for instance, concatenating $[s_t; c_t]$ before a linear layer and softmax) to pick $y_t$.

Attention removes the fixed-vector bottleneck because $c_t$ is built fresh at every output step from the exact encoder states needed right then. It also creates a direct shortcut for gradients from every output step straight back to every encoder state $h_i$, regardless of sequence length.

<figure><svg viewBox="0 0 700 280" role="img" aria-label="RNN encoder-decoder with attention showing encoder states h1, h2, h3 weighted by alpha_t1, alpha_t2, alpha_t3, summed into context vector c_t, combined with decoder state s_t to predict y_t.">
  <defs>
    <marker id="rnn-arr3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1 L 9 5 L 1 9 z" fill="#9691a5"/>
    </marker>
    <marker id="rnn-arr3-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1 L 9 5 L 1 9 z" fill="#c4b2ff"/>
    </marker>
    <marker id="rnn-arr3-c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1 L 9 5 L 1 9 z" fill="#7fd6e0"/>
    </marker>
  </defs>
  <text x="200" y="256" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">Encoder states</text>
  <rect x="64" y="196" width="60" height="42" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
  <text x="94" y="222" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">h_1</text>
  <line x1="124" y1="217" x2="165" y2="217" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr3)"/>
  <rect x="170" y="196" width="60" height="42" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
  <text x="200" y="222" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">h_2</text>
  <line x1="230" y1="217" x2="271" y2="217" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr3)"/>
  <rect x="276" y="196" width="60" height="42" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
  <text x="306" y="222" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">h_3</text>
  <line x1="94" y1="196" x2="242" y2="112" stroke="#9691a5" stroke-width="1.6" marker-end="url(#rnn-arr3)"/>
  <line x1="200" y1="196" x2="256" y2="116" stroke="#c4b2ff" stroke-width="3.2" marker-end="url(#rnn-arr3-hi)"/>
  <line x1="306" y1="196" x2="270" y2="116" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr3)"/>
  <text x="148" y="148" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">α_t1</text>
  <text x="218" y="156" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="end">α_t2</text>
  <text x="291" y="148" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="start">α_t3</text>
  <circle cx="262" cy="96" r="20" fill="#24222e" stroke="#7fd6e0" stroke-width="2"/>
  <text x="262" y="102" fill="#eeedf3" font-family="inherit" font-size="19" text-anchor="middle">Σ</text>
  <line x1="282" y1="96" x2="458" y2="96" stroke="#7fd6e0" stroke-width="2.5" marker-end="url(#rnn-arr3-c)"/>
  <text x="370" y="84" fill="#7fd6e0" font-family="inherit" font-size="16" text-anchor="middle">context c_t</text>
  <rect x="464" y="182" width="76" height="44" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
  <text x="502" y="209" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">s_{t-1}</text>
  <path d="M 464 204 L 404 204 L 404 172 L 356 172" fill="none" stroke="#c4b2ff" stroke-width="1.8" stroke-dasharray="5 4" marker-end="url(#rnn-arr3-hi)"/>
  <text x="415" y="159" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">score(s_{t-1}, h_i)</text>
  <rect x="464" y="74" width="76" height="44" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="2"/>
  <text x="502" y="102" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">s_t</text>
  <line x1="502" y1="182" x2="502" y2="122" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr3)"/>
  <line x1="540" y1="96" x2="604" y2="96" stroke="#9691a5" stroke-width="2" marker-end="url(#rnn-arr3)"/>
  <text x="630" y="102" fill="#7fd6e0" font-family="inherit" font-size="17" text-anchor="middle">y_t</text>
  <text x="502" y="42" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">Decoder step t</text>
  <line x1="502" y1="74" x2="502" y2="54" stroke="#9691a5" stroke-width="1.6" stroke-dasharray="4 3"/>
</svg><figcaption>At decoder step $t$, the previous decoder state $s_{t-1}$ scores every encoder state $h_i$. Softmax turns those scores into weights $\alpha_{ti}$ (thicker arrow shows stronger focus on $h_2$), and the weighted sum $c_t$ feeds the decoder to predict $y_t$.</figcaption></figure>

**Worked example.** Let three encoder states be $h_1 = [1, 0]^\top$, $h_2 = [0, 2]^\top$, $h_3 = [1, 1]^\top$, and let the decoder state be $s = [0, 1]^\top$.

*Dot-product attention:*
1. Scores:
   - $e_{t1} = [0, 1] \cdot [1, 0]^\top = 0$
   - $e_{t2} = [0, 1] \cdot [0, 2]^\top = 2$
   - $e_{t3} = [0, 1] \cdot [1, 1]^\top = 1$
2. Exponentials: $e^0 = 1.0000$, $e^2 = 7.3891$, $e^1 = 2.7183$. Sum $= 11.1073$ (using unrounded exponentials; rounding adds $0.0001$).
3. Softmax weights:
   - $\alpha_{t1} = 1.0000 / 11.1073 = 0.0900$
   - $\alpha_{t2} = 7.3891 / 11.1073 = 0.6652$
   - $\alpha_{t3} = 2.7183 / 11.1073 = 0.2447$
   (Check: $0.0900 + 0.6652 + 0.2447 = 0.9999$, with the $0.0001$ gap from rounding.)
4. Context vector:
   $$c_t = 0.0900\,[1, 0]^\top + 0.6652\,[0, 2]^\top + 0.2447\,[1, 1]^\top = [0.3348,\; 1.5752]^\top.$$
   Because $h_2$ scored highest, $c_t$ leans heavily toward $[0, 2]^\top$.

*General and additive scores on $h_2 = [0, 2]^\top$:*
- **General** with $W_a = \begin{bmatrix} 1 & 0 \\ 0.5 & 2 \end{bmatrix}$: first $W_a h_2 = [0, 4]^\top$, then $s^\top (W_a h_2) = 0 \cdot 0 + 1 \cdot 4 = 4.0$.
- **Additive** with $W_1 = I$, $W_2 = 0.5 I$, $v_a = [1, 1]^\top$: $W_1 s + W_2 h_2 = [0, 1]^\top + [0, 1]^\top = [0, 2]^\top$, then $\tanh([0, 2]^\top) = [0, 0.9640]^\top$, then $v_a^\top [0, 0.9640]^\top = 0.9640$.

:::check At a fixed decoder step $t$, do the attention weights $\alpha_{ti}$ sum to $1$ across encoder positions $i$ or across decoder steps $t$? And what is $c_t$ if all three scores are equal?
They sum to $1$ across encoder positions $i$ (one row of the attention matrix). If all three scores are equal, softmax gives $[1/3, 1/3, 1/3]$, so $c_t$ is the plain average of $h_1, h_2$, and $h_3$.
:::

{{pyq:S22_13}}

## Coverage: stopping attention from ignoring or repeating input

**The problem.** Softmax forces every **row** of the attention matrix (one decoder step $t$, looking across all $S$ encoder states) to sum to $1$: $\sum_{i=1}^{S} \alpha_{ti} = 1$. Nothing stops every decoder step from staring at the exact same word. If you imagine reading a sentence while repeatedly pointing at word 2 and never reading word 1 or word 3, you repeat word 2 and skip the rest.

**The idea.** Check the **columns** of the attention matrix as well. Each column sum tells you how much total attention one encoder position received across the entire output. Add a penalty to the training loss whenever a column sum drifts away from $1$.

**The mechanism.** Note a quick index check before reading the formula: here we write $\alpha_{ti}$ (row $t$ = decoder step, column $i$ = encoder position). The September 2022 exam reverses the letters and writes $\alpha_{it}$ with $i$ for decoder step and $t$ for encoder position, giving $\sum_{t=1}^{S} \alpha_{it} = 1$. Both describe the exact same row sum over encoder states.

**Doubly stochastic attention regularization** (introduced in Xu et al., *Show, Attend and Tell*) adds a squared column penalty to the usual cross-entropy loss $\mathcal{L}_{\text{task}}$:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \lambda \sum_{i=1}^{S} \left(1 - \sum_{t=1}^{T} \alpha_{ti}\right)^2$$

(In the reversed exam notation: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \lambda \sum_{t=1}^{S} \left(1 - \sum_{i=1}^{T} \alpha_{it}\right)^2$.)

Here $\lambda > 0$ sets how strongly you enforce balanced attention:
- If an encoder word is skipped ($\sum_t \alpha_{ti} \approx 0$), the squared term approaches $(1 - 0)^2 = 1$.
- If an encoder word is attended over and over ($\sum_t \alpha_{ti} = 2.7$), the squared term jumps to $(1 - 2.7)^2 = 2.89$.
- Only when every encoder position receives total attention $1$ does the penalty drop to $0$.

**Length caveat.** All entries in the $T \times S$ attention matrix sum to $T$ (one $1$ per decoder row), so the average column sum is $T/S$. When input and output lengths differ sharply (for example, $100$ audio frames producing $5$ words), targeting $1$ forces an impossible sum. Replacing $1$ with $\tau = T/S$ matches the actual length ratio.

An alternative in sequence models is **coverage loss**: keep a running total of past attention on each source state, $c_{ti} = \sum_{k < t} \alpha_{ki}$, and add $\lambda \sum_{t=1}^{T} \sum_{i=1}^{S} \min(\alpha_{ti}, c_{ti})$. It penalizes attending again to positions that already received attention. Both approaches are differentiable training penalties, so decoding stays unchanged and you do not have to replace softmax with a hard constraint.

<figure><svg viewBox="0 0 700 250" role="img" aria-label="Two 3 by 3 attention weight matrices comparing collapsed attention, where rows sum to 1 but columns are 0.1, 2.7, and 0.2, against balanced attention with coverage penalty, where rows and columns both sum to 1.0.">
  <text x="175" y="28" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">Without coverage (collapsed)</text>
  <text x="115" y="54" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">h_1</text>
  <text x="175" y="54" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">h_2</text>
  <text x="235" y="54" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">h_3</text>
  <text x="292" y="54" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">sum</text>
  <text x="72" y="88" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">t=1</text>
  <text x="72" y="132" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">t=2</text>
  <text x="72" y="176" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">t=3</text>
  <rect x="85" y="64" width="60" height="40" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <rect x="145" y="64" width="60" height="40" fill="#c4b2ff" fill-opacity="0.48" stroke="#4b475c" stroke-width="1.5"/>
  <rect x="205" y="64" width="60" height="40" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="115" y="89" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.05</text>
  <text x="175" y="89" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.90</text>
  <text x="235" y="89" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.05</text>
  <text x="292" y="89" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">1.0</text>
  <rect x="85" y="108" width="60" height="40" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <rect x="145" y="108" width="60" height="40" fill="#c4b2ff" fill-opacity="0.45" stroke="#4b475c" stroke-width="1.5"/>
  <rect x="205" y="108" width="60" height="40" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="115" y="133" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.05</text>
  <text x="175" y="133" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.85</text>
  <text x="235" y="133" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.10</text>
  <text x="292" y="133" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">1.0</text>
  <rect x="85" y="152" width="60" height="40" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <rect x="145" y="152" width="60" height="40" fill="#c4b2ff" fill-opacity="0.52" stroke="#4b475c" stroke-width="1.5"/>
  <rect x="205" y="152" width="60" height="40" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="115" y="177" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.00</text>
  <text x="175" y="177" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.95</text>
  <text x="235" y="177" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.05</text>
  <text x="292" y="177" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">1.0</text>
  <text x="72" y="216" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">col</text>
  <text x="115" y="216" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">0.1</text>
  <text x="175" y="216" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">2.7</text>
  <text x="235" y="216" fill="#c4b2ff" font-family="inherit" font-size="15" text-anchor="middle">0.2</text>
  <text x="175" y="239" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">penalty = 2.17 (λ = 0.5)</text>
  <text x="515" y="28" fill="#eeedf3" font-family="inherit" font-size="16" text-anchor="middle">With coverage penalty (balanced)</text>
  <text x="455" y="54" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">h_1</text>
  <text x="515" y="54" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">h_2</text>
  <text x="575" y="54" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">h_3</text>
  <text x="632" y="54" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">sum</text>
  <text x="412" y="88" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">t=1</text>
  <text x="412" y="132" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">t=2</text>
  <text x="412" y="176" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">t=3</text>
  <rect x="425" y="64" width="60" height="40" fill="#7fd6e0" fill-opacity="0.38" stroke="#4b475c" stroke-width="1.5"/>
  <rect x="485" y="64" width="60" height="40" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <rect x="545" y="64" width="60" height="40" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="455" y="89" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.80</text>
  <text x="515" y="89" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.15</text>
  <text x="575" y="89" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.05</text>
  <text x="632" y="89" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">1.0</text>
  <rect x="425" y="108" width="60" height="40" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <rect x="485" y="108" width="60" height="40" fill="#7fd6e0" fill-opacity="0.34" stroke="#4b475c" stroke-width="1.5"/>
  <rect x="545" y="108" width="60" height="40" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="455" y="133" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.15</text>
  <text x="515" y="133" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.70</text>
  <text x="575" y="133" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.15</text>
  <text x="632" y="133" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">1.0</text>
  <rect x="425" y="152" width="60" height="40" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <rect x="485" y="152" width="60" height="40" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <rect x="545" y="152" width="60" height="40" fill="#7fd6e0" fill-opacity="0.38" stroke="#4b475c" stroke-width="1.5"/>
  <text x="455" y="177" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.05</text>
  <text x="515" y="177" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">0.15</text>
  <text x="575" y="177" fill="#eeedf3" font-family="inherit" font-size="15" text-anchor="middle">0.80</text>
  <text x="632" y="177" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">1.0</text>
  <text x="412" y="216" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="end">col</text>
  <text x="455" y="216" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">1.0</text>
  <text x="515" y="216" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">1.0</text>
  <text x="575" y="216" fill="#7fd6e0" font-family="inherit" font-size="15" text-anchor="middle">1.0</text>
  <text x="515" y="239" fill="#bebaca" font-family="inherit" font-size="15" text-anchor="middle">penalty = 0.00 (λ = 0.5)</text>
</svg><figcaption>Softmax keeps every row sum at 1.0, yet columns can still collapse onto one encoder state (left). Doubly stochastic regularization pushes every column sum toward 1.0 (right).</figcaption></figure>

**Worked example.** Compute the doubly stochastic penalty with $\lambda = 0.5$ on the two $3 \times 3$ matrices shown above.

- **Collapsed matrix:** every row sums to $1.0$, yet the column sums are $0.1$, $2.7$, and $0.2$.
  - Squared errors: $(1 - 0.1)^2 = 0.81$, $(1 - 2.7)^2 = 2.89$, $(1 - 0.2)^2 = 0.64$.
  - Sum: $0.81 + 2.89 + 0.64 = 4.34$.
  - Penalty: $0.5 \times 4.34 = 2.17$.
- **Balanced matrix:** every row sums to $1.0$, and the column sums are $1.0$, $1.0$, and $1.0$.
  - Squared errors: $0 + 0 + 0 = 0$.
  - Penalty: $0.5 \times 0 = 0.00$.

The large penalty of $2.17$ gives gradients a clear signal to move attention off $h_2$ and onto $h_1$ and $h_3$. (Under the alternative cumulative coverage loss with $\lambda = 0.5$, the collapsed matrix scores $0.975$ against $0.375$ for the balanced one.)

:::check Suppose a source sentence has $S = 4$ words and its translation has $T = 8$ words. What is the average column sum, and why would targeting $1$ in the doubly stochastic penalty hurt?
Every row sums to $1$, so all entries sum to $T = 8$. Across $S = 4$ columns, the average column sum is $T/S = 8/4 = 2$. Targeting $1$ would penalize the model for an unavoidable length mismatch; targeting $\tau = T/S = 2$ fixes that.
:::

{{pyq:S22_14}}

## From RNN attention to Transformer attention

**The problem.** Even with LSTM gates and attention, an RNN encoder-decoder is trapped in a line: it must finish step $1$ before starting step $2$, and step $49$ before step $50$. On modern GPUs built for parallel matrix math, long sequences become a bottleneck.

**The idea.** Keep the best invention from the RNN era (attention, the weighted lookup over relevant positions) and remove the recurrence entirely. That move creates the **Transformer**, taught in full in [Transformers](learn-transformers.html).

**The mechanism.** Place the two attention styles side by side:

| Aspect | LSTM encoder-decoder attention | Transformer attention |
| :--- | :--- | :--- |
| **Recurrence & parallelism** | Runs on sequential hidden states; steps compute one after another | Drops recurrence; trains across all positions in parallel |
| **Word order** | Built in automatically by the step-by-step loop | Must be added via positional encodings |
| **Where attention appears** | Cross-attention only (decoder looking at encoder) | Self-attention in encoder, masked self-attention in decoder, plus cross-attention |
| **Scoring formula** | Typically additive MLP: $v_a^\top \tanh(W_1 s + W_2 h_i)$ (or dot/general) | **Scaled dot-product:** $\operatorname{softmax}\!\left(\dfrac{QK^\top}{\sqrt{d_k}}\right)V$ |
| **Attention heads** | Usually a single set of weights per step | **Multi-head**: several parallel heads track different relations at once |

Think of the bridge this way: in an RNN with attention, attention is a *helper* bolted between a recurrent encoder and a recurrent decoder. In a Transformer, attention is the *entire engine*.

:::check Once a Transformer drops recurrence, how does it tell "dog bit man" apart from "man bit dog"? Also name one difference in how its attention scores are computed.
It adds positional encodings to the inputs so every token carries its position. For scoring, classic LSTM attention typically uses a single additive MLP score, whereas the Transformer uses scaled dot-product attention split across multiple parallel heads.
:::

{{pyq:J23_15}}

## What gets asked

Across **six end terms and seven quizzes**, this topic accounts for $2$ of $50$ marks in the two recent end terms (May 2025 and January 2026), $24$ of $160$ marks in the four older end terms (2022 and 2023), and $0$ marks in the seven quizzes. That is a small sample, so treat mark totals as history rather than a forecast.

| Pattern | Where it appeared | Marks |
| :--- | :--- | :---: |
| Fixed encoder bottleneck, attention, and LSTM vs Transformer attention | January 2023 end term, afternoon | 5 |
| Attention coverage / doubly stochastic penalty | September 2022 end term; January 2023 end term, afternoon | 3 each |
| RNN encoder-decoder with attention and three score functions | September 2022 end term | 3 |
| Drawing and explaining the LSTM cell | September 2022 end term | 2 |
| Vanishing and exploding gradients in plain RNNs | September 2022 end term; January 2023 end term, afternoon; September 2023 end term, afternoon | 1, 1, 2 |
| Gates as the LSTM long-range memory mechanism | September 2022 end term; January 2023 end term, afternoon; September 2023 end term, morning | 1, 1, 2 |
| Matching encoder and decoder for image captioning | May 2025 end term | 1 |
| Why attention was introduced in seq2seq RNNs | May 2025 end term | 1 |

## How to write the answer

**Pattern 1: Fixed encoder bottleneck, attention, and comparison with Transformers (5 marks)**
1. **State the bottleneck:** without attention, the encoder passes only its single final hidden state to the decoder, overwriting early information on long sequences.
2. **Explain how attention fixes it:** keep all encoder states $(h_1, \dots, h_S)$; at each decoder step $t$, score every $h_i$ against $s_{t-1}$, apply softmax across $i$ to get weights $\alpha_{ti}$, and compute a fresh context vector $c_t = \sum_{i=1}^S \alpha_{ti} h_i$.
3. **Mention the gradient benefit:** attention creates direct paths back to every encoder step, not just through the final state.
4. **Compare recurrence and parallelism:** LSTM attention runs sequentially on recurrent states; Transformers drop recurrence and compute all positions in parallel using positional encodings for order.
5. **Compare scoring, heads, and self-attention:** write the scaled dot-product formula $\operatorname{softmax}(QK^\top / \sqrt{d_k})V$, mention multi-head attention, and note that Transformers also use self-attention inside both the encoder and decoder (masked in the decoder).

**Pattern 2: Preventing collapsed attention with a loss penalty (3 marks)**
1. **Name the gap:** softmax constrains each **row** to sum to $1$ (across encoder states for a fixed decoder step), but leaves **columns** unconstrained, so some source tokens can be ignored or repeatedly attended.
2. **Name the fix:** doubly stochastic attention regularization (from *Show, Attend and Tell*).
3. **Write the loss cleanly:** match the question's index convention and show $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \lambda \sum_i \left(1 - \sum_t \alpha_{ti}\right)^2$, defining $\lambda > 0$ and the task loss.
4. **Explain how it acts:** ignored tokens ($\text{sum} \approx 0$) and over-attended tokens ($\text{sum} \gg 1$) both raise the squared penalty, pushing gradients to spread attention evenly.
5. **Add the length caveat:** note that when source and target lengths differ ($T \ne S$), replacing $1$ with $\tau = T/S$ (or using cumulative coverage loss $\lambda \sum_t \sum_i \min(\alpha_{ti}, c_{ti})$) avoids penalizing length mismatch.

## Do not lose marks here

- **Wrong:** plain RNNs suffer only from vanishing gradients. **Right:** they suffer from **both** vanishing and exploding gradients depending on whether repeated step factors stay below or above $1$.
- **Wrong:** gradient clipping solves vanishing gradients. **Right:** gradient clipping caps large norms and fixes **exploding** gradients only; vanishing gradients need gated cells (LSTM/GRU) or shortcuts.
- **Wrong:** LSTM gates use $\tanh$ and the candidate uses sigmoid. **Right:** all three **gates** ($f_t, i_t, o_t$) use **sigmoid** $\sigma$ in $(0, 1)$; the candidate $\tilde{c}_t$ and the cell-state readout use $\tanh$ in $(-1, 1)$.
- **Wrong:** CNN and pooling give LSTM long-range memory. **Right:** **gates** and the additive cell-state update give LSTM long-range memory.
- **Wrong:** attention weights sum to $1$ across decoder time steps. **Right:** softmax normalizes across **encoder positions** for each fixed decoder step.
- **Wrong:** doubly stochastic regularization replaces softmax during decoding. **Right:** it adds a differentiable **penalty term to the training loss**, leaving softmax and decoding unchanged.
- **Wrong:** attention made RNNs faster than Transformers. **Right:** RNNs remain sequential even with attention; Transformers are faster in training because they drop recurrence.
- **Wrong:** in image captioning, a Transformer encoder with a CNN decoder is ideal. **Right:** match both halves to the data type, so a **CNN encoder** reads the image grid and an **RNN (LSTM/GRU) decoder** generates the word sequence.

## Quick recap

- An RNN carries a hidden state $h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$ across time, sharing the same weights at every step.
- Unrolling makes training **backpropagation through time (BPTT)**, which multiplies factors $\operatorname{diag}(1 - h_j^2) W_h$ repeatedly.
- Repeated factors under $1$ cause vanishing gradients ($0.9^{50} \approx 0.005$); factors over $1$ cause exploding gradients ($1.1^{50} \approx 117$).
- Gradient clipping fixes exploding gradients; gated cells (LSTM/GRU) fight vanishing gradients.
- An LSTM keeps a separate cell state $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ guarded by three sigmoid gates ($f_t, i_t, o_t$) and a $\tanh$ candidate $\tilde{c}_t$, exposing $h_t = o_t \odot \tanh(c_t)$.
- A GRU merges $c_t$ and $h_t$ using an update gate $z_t$ and reset gate $r_t$ ($3\times$ plain RNN weights vs $4\times$ for LSTM).
- Classical seq2seq RNNs squeeze the whole input into one fixed vector $h_S$, which bottlenecks long inputs.
- Attention keeps all encoder states $(h_1, \dots, h_S)$ and builds a step-specific context vector $c_t = \sum_i \alpha_{ti} h_i$ using dot-product, general ($s^\top W_a h_i$), or additive ($v_a^\top \tanh(W_1 s + W_2 h_i)$) scores.
- Doubly stochastic regularization penalizes column sums far from $1$ (or $T/S$) so attention neither skips nor repeats input tokens.
- Transformers keep attention and drop recurrence, using multi-head scaled dot-product self-attention and cross-attention in parallel.

## Key terms

- **Hidden state**: The running vector summary an RNN passes from one time step to the next.
- **Unrolling**: Drawing a recurrent cell expanded step by step across time with the same shared weights at every step.
- **Weight sharing across time**: Reusing the same matrices $W_x$, $W_h$, and $W_y$ at every step so parameter count does not depend on sequence length.
- **Backpropagation through time (BPTT)**: Training an unrolled RNN by propagating gradients backward across time steps and summing updates to the shared weights.
- **Vanishing gradient**: Exponential shrinking of backpropagated gradients when repeated step factors stay below $1$, preventing early steps from learning.
- **Exploding gradient**: Exponential growth of backpropagated gradients when repeated step factors exceed $1$, causing unstable weight updates.
- **Gradient clipping**: Rescaling a gradient vector whose norm exceeds a threshold $\tau$ back down to length $\tau$ to prevent exploding updates.
- **Cell state**: The separate additive memory track $c_t$ in an LSTM that carries information across many steps.
- **Gate**: A learnable sigmoid layer outputting values in $(0, 1)$ that scales how much information is kept, written, or exposed.
- **LSTM**: Long Short-Term Memory, a gated recurrent cell with a cell state and forget, input, and output gates.
- **GRU**: Gated Recurrent Unit, a lighter gated cell that merges cell and hidden state using an update gate and a reset gate.
- **Encoder-decoder (seq2seq)**: A two-part architecture where an encoder reads a variable-length input and a decoder generates a variable-length output one token at a time.
- **Fixed-vector bottleneck**: The information loss caused by compressing an entire input sequence into a single final encoder vector of fixed size.
- **Attention**: A mechanism that scores every encoder state at each decoder step, normalizes scores with softmax, and forms a dynamic weighted-sum context vector.
- **Context vector**: The weighted sum $c_t = \sum_i \alpha_{ti} h_i$ tailored to one decoder step.
- **Doubly stochastic attention regularization**: A squared column-sum penalty added to the training loss to keep each encoder position from being ignored or over-attended.
- **Coverage loss**: A penalty tracking cumulative past attention so the decoder avoids repeatedly attending to the same encoder states.

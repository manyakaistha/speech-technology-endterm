After [Transformers](learn-transformers.html), you have an architecture that reads a sequence of vectors with attention, and earlier [building a speech recogniser](learn-asr.html) showed why a recogniser must know which words belong together. Text starts as discrete symbols, not numbers, so a neural network cannot measure similarity between `"cat"` and `"dog"` directly. Here you turn words into dense vectors called **word embeddings**, where meaning and grammar show up as geometry. You move from one-hot lookup slots to Word2Vec, subwords in FastText, contextual representations in BERT, and aligned spaces across two languages. Along the way you meet masking, the hide-and-predict idea that returns for raw audio later.

:::pre Before you start
- Dot product, cosine similarity, Euclidean distance, logs, and softmax: [Maths you need first](learn-foundations.html).
- Cross-entropy loss, gradient descent, and backpropagation: [Neural network basics](learn-nets.html).
- Counting word sequences and n-gram language models: [Building a classic speech recogniser](learn-asr.html).
- Self-attention, positional encoding, encoder blocks, and masking: [Transformers](learn-transformers.html).
:::

## One-hot vectors and why they fail

**The problem.** Suppose you have a four-word vocabulary: `cat`, `dog`, `car`, `run`. A neural network takes numbers, not letters. If you just assign integers (`cat` $= 1$, `dog` $= 2$, `car` $= 3$, `run` $= 4$), you accidentally tell the model that `car` is halfway between `dog` and `run`, and that `run` is four times larger than `cat`. Those numbers encode alphabet or list order, not meaning.

**The idea.** The simplest neutral representation gives every word its own slot in a checklist. That vector is a **one-hot vector**: a single $1$ at the word's index and $0$ everywhere else.

**The mechanism.** Let $V$ be the vocabulary (the set of all distinct words), with size $|V|$. Word $i$ becomes a vector $e_i \in \mathbb{R}^{|V|}$ whose $i$-th entry is $1$ and all other $|V| - 1$ entries are $0$.

Two properties break one-hot vectors for learning language:
1. **No similarity.** For any two distinct words $i \neq j$, their dot product is zero, so they sit at right angles (**orthogonal**):
   $$e_i^\top e_j = 0, \qquad \cos(e_i, e_j) = \frac{e_i^\top e_j}{\|e_i\|\|e_j\|} = 0, \qquad \|e_i - e_j\|_2 = \sqrt{2}.$$
   To the model, `"cat"` is just as distant from `"dog"` as `"cat"` is from `"car"`.
2. **Huge and sparse.** Every vector has length $|V|$. In a real speech lexicon of $|V| = 50{,}000$ words, each word needs $50{,}000$ numbers where $49{,}999$ are zeros.

**Worked example.** On $V = \{\text{cat}, \text{dog}, \text{car}, \text{run}\}$:

$$e_{\text{cat}} = [1, 0, 0, 0], \quad e_{\text{dog}} = [0, 1, 0, 0], \quad e_{\text{car}} = [0, 0, 1, 0], \quad e_{\text{run}} = [0, 0, 0, 1].$$

Compute the geometry between `cat` and `dog`:
- Dot product: $1\cdot 0 + 0\cdot 1 + 0\cdot 0 + 0\cdot 0 = 0$.
- Lengths: $\|e_{\text{cat}}\| = \sqrt{1^2} = 1$, $\|e_{\text{dog}}\| = 1$.
- Cosine similarity: $0 / (1 \cdot 1) = 0$.
- Euclidean distance: $\sqrt{(1-0)^2 + (0-1)^2} = \sqrt{2} \approx 1.4142$.

Repeat for `cat` and `car`: you get the exact same numbers ($0$, $0$, and $1.4142$). For memory, storing one vector as 32-bit floats (4 bytes per number) costs $50{,}000 \times 4 = 200{,}000$ bytes ($200\text{ KB}$) for one-hot, versus $300 \times 4 = 1{,}200$ bytes ($1.2\text{ KB}$) for a dense $300$-dimensional embedding.

What replaces one-hot vectors rests on the **distributional hypothesis**: words that appear in similar neighbourhoods tend to share similar meaning. Because `"cat"` and `"dog"` both appear next to `"pet"`, `"fed"`, and `"slept"`, a model trained to predict neighbours puts their vectors close together.

:::check If a vocabulary grows from 20,000 words to 40,000 words, what happens to the length of each one-hot vector and to the cosine similarity between two distinct words?
Each one-hot vector doubles in length (from 20,000 to 40,000 entries), while the cosine similarity between any two distinct words stays 0 because their dot product is still 0.
:::

## Word2Vec: learning vectors from neighbouring words

**The problem.** You cannot hand-code a dense meaning vector for every word in a language. You need an automatic game that runs on raw unlabelled text and forces similar words to land near each other.

**The idea.** Slide a small window across sentences. Turn each window into a fill-in-the-blank puzzle with no human labels needed. **Word2Vec** trains a shallow two-layer neural network on one of two games:
- **CBOW (Continuous Bag-of-Words):** hide the middle word and predict it from the surrounding words. Think of covering one word in a line of text and guessing it from its neighbours.
- **Skip-gram:** keep the middle word and predict each surrounding word one at a time. Given `"sat"`, guess `"the"`, `"cat"`, `"on"`, and `"mat"`.

<figure><svg viewBox="0 0 700 270" role="img" aria-label="Comparison of Word2Vec CBOW and Skip-gram with context window c = 2 on the cat sat on mat">
<defs>
<marker id="emb-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/></marker>
<marker id="emb-arr-p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/></marker>
</defs>
<line x1="350" y1="18" x2="350" y2="252" stroke="#4b475c" stroke-width="1.2" stroke-dasharray="4 5"/>
<text x="170" y="28" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">CBOW</text>
<text x="170" y="50" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">context predicts center</text>
<rect x="20" y="72" width="66" height="34" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/>
<text x="53" y="94" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">the</text>
<rect x="20" y="116" width="66" height="34" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/>
<text x="53" y="138" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">cat</text>
<rect x="20" y="160" width="66" height="34" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/>
<text x="53" y="182" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">on</text>
<rect x="20" y="204" width="66" height="34" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/>
<text x="53" y="226" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">mat</text>
<rect x="134" y="133" width="76" height="44" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="172" y="160" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">average</text>
<rect x="256" y="133" width="66" height="44" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="289" y="160" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">sat</text>
<line x1="86" y1="89" x2="132" y2="144" stroke="#9691a5" stroke-width="1.6" marker-end="url(#emb-arr)"/>
<line x1="86" y1="133" x2="132" y2="151" stroke="#9691a5" stroke-width="1.6" marker-end="url(#emb-arr)"/>
<line x1="86" y1="177" x2="132" y2="159" stroke="#9691a5" stroke-width="1.6" marker-end="url(#emb-arr)"/>
<line x1="86" y1="221" x2="132" y2="167" stroke="#9691a5" stroke-width="1.6" marker-end="url(#emb-arr)"/>
<line x1="210" y1="155" x2="253" y2="155" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#emb-arr-p)"/>
<text x="530" y="28" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Skip-gram</text>
<text x="530" y="50" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">center predicts each context</text>
<rect x="378" y="133" width="66" height="44" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="411" y="160" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">sat</text>
<rect x="490" y="133" width="76" height="44" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="528" y="160" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">vector</text>
<rect x="614" y="72" width="66" height="34" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/>
<text x="647" y="94" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">the</text>
<rect x="614" y="116" width="66" height="34" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/>
<text x="647" y="138" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">cat</text>
<rect x="614" y="160" width="66" height="34" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/>
<text x="647" y="182" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">on</text>
<rect x="614" y="204" width="66" height="34" rx="7" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/>
<text x="647" y="226" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">mat</text>
<line x1="444" y1="155" x2="487" y2="155" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#emb-arr-p)"/>
<line x1="566" y1="144" x2="611" y2="89" stroke="#9691a5" stroke-width="1.6" marker-end="url(#emb-arr)"/>
<line x1="566" y1="151" x2="611" y2="133" stroke="#9691a5" stroke-width="1.6" marker-end="url(#emb-arr)"/>
<line x1="566" y1="159" x2="611" y2="177" stroke="#9691a5" stroke-width="1.6" marker-end="url(#emb-arr)"/>
<line x1="566" y1="167" x2="611" y2="221" stroke="#9691a5" stroke-width="1.6" marker-end="url(#emb-arr)"/>
<text x="172" y="256" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">1 update per window</text>
<text x="528" y="256" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">4 pairs per window (c = 2)</text>
</svg><figcaption>Word2Vec architectures on the sentence "the cat sat on mat" with window radius $c = 2$. Notice that neither model encodes the order of the context words; both treat the window as a bag of neighbours.</figcaption></figure>

**The mechanism.** Focus on **Skip-gram**, which tends to work better on smaller corpora and rarer words because every `(center, context)` pair gets its own update. Let:
- $C$ be the text corpus of words $w_1, w_2, \dots, w_{|C|}$,
- $c$ be the **context window radius** (how many words to look left and right of center word $w_t$),
- $v_w \in \mathbb{R}^d$ be the **input (center) embedding** of word $w$,
- $u_w \in \mathbb{R}^d$ be the **output (context) embedding** of word $w$.

Skip-gram uses two lookup tables of size $|V| \times d$: one for $v_w$ and one for $u_w$. Given a center word $w_I$ and a candidate context word $w_O$, the raw compatibility score is their dot product $u_{w_O}^\top v_{w_I}$. Applying softmax across the entire vocabulary turns scores into a probability:

$$P(w_O \mid w_I) = \frac{\exp(u_{w_O}^\top v_{w_I})}{\sum_{w \in V} \exp(u_w^\top v_{w_I})}.$$

Over the whole corpus, training minimizes the **negative log-likelihood (NLL)** (using natural logs):

$$\mathcal{L} = -\sum_{t=1}^{|C|} \sum_{\substack{-c \le j \le c \\ j \ne 0}} \log P(w_{t+j} \mid w_t).$$

The minus sign turns maximizing probability into minimizing loss. Notice that there is no hidden non-linearity (unlike the layers in [Neural network basics](learn-nets.html)); the projection layer is just a row lookup. After training finishes, you usually keep the input matrix $v_w$ (or average $v_w$ and $u_w$) as the learned word embeddings.

**Worked example (one Skip-gram softmax step).** Use a tiny vocabulary `["cat", "sat", "on", "mat"]` with dimension $d = 2$. Take the pair `(center = "sat", target = "cat")`. Suppose the current vectors are:
- $v_{\text{sat}} = [0.4,\; 0.2]$
- $u_{\text{cat}} = [0.5,\; 0.5]$, $\;u_{\text{sat}} = [0.0,\; 0.0]$, $\;u_{\text{on}} = [-0.5,\; 0.5]$, $\;u_{\text{mat}} = [0.2,\; -0.4]$.

1. **Dot-product scores** ($s_k = u_k^\top v_{\text{sat}}$):
   - `cat`: $(0.5)(0.4) + (0.5)(0.2) = 0.20 + 0.10 = 0.30$
   - `sat`: $(0)(0.4) + (0)(0.2) = 0.00$
   - `on`: $(-0.5)(0.4) + (0.5)(0.2) = -0.20 + 0.10 = -0.10$
   - `mat`: $(0.2)(0.4) + (-0.4)(0.2) = 0.08 - 0.08 = 0.00$

2. **Softmax probabilities:**
   - Exponentials: $e^{0.30} \approx 1.3499$, $\;e^{0} = 1.0000$, $\;e^{-0.10} \approx 0.9048$, $\;e^{0} = 1.0000$.
   - Sum: $Z = 1.3499 + 1.0000 + 0.9048 + 1.0000 = 4.2547$.
   - Probabilities: $p = [0.3173,\; 0.2350,\; 0.2127,\; 0.2350]$.
   - Loss: $-\ln(0.3173) = 1.1480$.

3. **Gradients.** For cross-entropy after softmax, the gradient with respect to score $s_k$ is $\delta_k = p_k - y_k$, where $y = [1, 0, 0, 0]$ marks the true target `cat`:
   $$\delta = [0.3173 - 1,\; 0.2350,\; 0.2127,\; 0.2350] = [-0.6827,\; 0.2350,\; 0.2127,\; 0.2350].$$
   - For the center vector, $\frac{\partial \mathcal{L}}{\partial v_{\text{sat}}} = \sum_k \delta_k u_k$:
     - dim 0: $(-0.6827)(0.5) + 0 + (0.2127)(-0.5) + (0.2350)(0.2) = -0.4007$.
     - dim 1: $(-0.6827)(0.5) + 0 + (0.2127)(0.5) + (0.2350)(-0.4) = -0.3290$.
   - For each output vector, $\frac{\partial \mathcal{L}}{\partial u_k} = \delta_k v_{\text{sat}}$. For `cat`: $-0.6827 \cdot [0.4, 0.2] = [-0.2731,\; -0.1365]$.

4. **One gradient-descent step** with learning rate $\eta = 0.5$:
   - $v_{\text{sat}}^{\text{new}} = [0.4, 0.2] - 0.5[-0.4007, -0.3290] = [0.6003,\; 0.3645]$.
   - $u_{\text{cat}}^{\text{new}} = [0.5, 0.5] - 0.5[-0.2731, -0.1365] = [0.6365,\; 0.5683]$.
   - All three non-target vectors get nudged slightly away from $v_{\text{sat}}$.

The updated `cat` score jumps from $0.30$ to $0.5893$, $P(\text{cat} \mid \text{sat})$ climbs from $0.3173$ to $0.3948$, and loss drops from $1.1480$ to $0.9293$. Check that exact step in Python:

```python
import math
v, lr = [0.4, 0.2], 0.5
U = [[0.5, 0.5], [0.0, 0.0], [-0.5, 0.5], [0.2, -0.4]]
exps = [math.exp(u[0]*v[0] + u[1]*v[1]) for u in U]
probs = [e / sum(exps) for e in exps]
err = [probs[k] - (1.0 if k == 0 else 0.0) for k in range(4)]
v_new = [v[j] - lr * sum(err[k] * U[k][j] for k in range(4)) for j in (0, 1)]
U_new = [[U[k][j] - lr * err[k] * v[j] for j in (0, 1)] for k in range(4)]
e_new = [math.exp(u[0]*v_new[0] + u[1]*v_new[1]) for u in U_new]
p_new = [e / sum(e_new) for e in e_new]
print("P(cat|sat) before:", round(probs[0], 4), "loss:", round(-math.log(probs[0]), 4))
print("P(cat|sat) after: ", round(p_new[0], 4), "loss:", round(-math.log(p_new[0]), 4))
```

```text
P(cat|sat) before: 0.3173 loss: 1.148
P(cat|sat) after:  0.3948 loss: 0.9293
```

### Why negative sampling is needed

The denominator $\sum_{w \in V} \exp(u_w^\top v_{w_I})$ sums over **every word in the vocabulary** on every single training pair. If $|V| = 100{,}000$, one pair forces you to touch $100{,}000$ vectors.

**Negative sampling** replaces that giant multi-class softmax with a few cheap yes/no binary decisions using the sigmoid $\sigma(x) = \frac{1}{1 + e^{-x}}$. For one real pair $(w_I, w_O)$, sample $K$ random "noise" words $w_1, \dots, w_K$ (often $K = 5$ to $20$) and minimize:

$$\mathcal{L}_{\text{NS}} = -\log \sigma(u_{w_O}^\top v_{w_I}) - \sum_{k=1}^{K} \log \sigma(-u_{w_k}^\top v_{w_I}).$$

The first term pushes the true pair's dot product up; the second pushes each random pair's dot product down. You touch only $1 + K$ vectors instead of $|V|$.

On the same toy vectors with positive pair `("sat", "cat")` ($s = 0.30$) and two negative words `"on"` ($s = -0.10$) and `"mat"` ($s = 0.00$):
- Positive: $\sigma(0.30) = 0.5744$, contribution $-\ln(0.5744) = 0.5544$.
- Negative `"on"`: $\sigma(-(-0.10)) = \sigma(0.10) = 0.5250$, contribution $-\ln(0.5250) = 0.6444$.
- Negative `"mat"`: $\sigma(-0.00) = 0.5000$, contribution $-\ln(0.5000) = 0.6931$.
- Total negative-sampling loss: $0.5544 + 0.6444 + 0.6931 = 1.8919$.

:::check For Skip-gram with window radius $c = 2$, how many `(center, context)` training pairs come from the middle word of a five-word sentence? And why is negative sampling much faster than full softmax when $|V| = 100{,}000$?
Four pairs (two words to the left and two words to the right). Negative sampling updates only $1 + K$ output vectors (the true target plus $K$ noise words) instead of summing over all $100{,}000$ vocabulary words on every step.
:::

## What the embedding space looks like

**The problem.** After training finishes, you have a table of $d$-dimensional vectors. How do you check whether those vectors actually captured language structure?

**The idea.** Good embeddings turn word relationships into directions and offsets. Synonyms point in nearly the same direction, and consistent shifts link grammar and meaning pairs such as singular to plural or male to female.

**The mechanism.** To compare two word vectors $a$ and $b$, Word2Vec users usually measure **cosine similarity** instead of Euclidean distance:

$$\cos(a, b) = \frac{a^\top b}{\|a\|_2 \, \|b\|_2}.$$

Cosine similarity ranges from $-1$ (opposite) through $0$ (unrelated) to $+1$ (identical direction), and it ignores vector length. Frequent words often grow larger norms during training even when they point in the same semantic direction as rarer synonyms.

**Worked example (vector analogy).** Take five toy 2-D vectors:
- `king` $= [0.8, 0.9]$, `man` $= [0.8, 0.2]$, `woman` $= [0.2, 0.2]$, `queen` $= [0.2, 0.9]$, `apple` $= [0.9, -0.5]$.

Compute the shift $\text{king} - \text{man} + \text{woman}$:
$$[0.8 - 0.8 + 0.2,\;\; 0.9 - 0.2 + 0.2] = [0.2,\; 0.9].$$

Compare that resulting vector $p = [0.2, 0.9]$ with `queen` and `apple`:
- To `queen` $[0.2, 0.9]$: exact match, so $\cos(p, \text{queen}) = 1.0$.
- To `apple` $[0.9, -0.5]$: dot product is $(0.2)(0.9) + (0.9)(-0.5) = 0.18 - 0.45 = -0.27$. Norms are $\|p\| = \sqrt{0.2^2 + 0.9^2} = \sqrt{0.85} \approx 0.9220$ and $\|\text{apple}\| = \sqrt{0.9^2 + (-0.5)^2} = \sqrt{1.06} \approx 1.0296$. So $\cos(p, \text{apple}) = -0.27 / (0.9220 \times 1.0296) \approx -0.2844$.

The geometry captures one major limitation as well: **polysemy**. Because Word2Vec stores one **static embedding** per word type, `"bank"` gets a single vector averaged across `"river bank"` and `"bank loan"`. Every occurrence of `"bank"` retrieves that same blended point, no matter what sentence surrounds it.

:::check Two word vectors are $a = [1, 0]$ and $b = [10, 0]$. Compute their Euclidean distance and their cosine similarity. Which metric shows that they share the exact same direction?
Euclidean distance is $\sqrt{(10 - 1)^2 + 0^2} = 9.0$. Cosine similarity is $\frac{1 \cdot 10}{1 \cdot 10} = 1.0$. Cosine similarity ignores magnitude and correctly reports identical direction.
:::

## Unseen and rare words: FastText and subwords

**The problem.** Word2Vec treats every whole word as an atomic ID. In a speech transcript archive, suppose `"voiceprint"` appears only twice, while `"voice"` and `"print"` appear hundreds of times. With so few updates, Word2Vec learns a noisy vector for `"voiceprint"`. If a word appears fewer times than the minimum frequency cutoff, Word2Vec drops it entirely as **out-of-vocabulary (OOV)** and gives it no vector at all.

**The idea.** Read unfamiliar words the way you do: break them into familiar spelling pieces. Even if you never saw `"voiceprint"` together, knowing `"voice"` and `"print"` already tells you roughly what it means.

**The mechanism.** **FastText** keeps the Word2Vec Skip-gram idea, but changes how a word vector is built. First, it wraps each word with boundary symbols `<` and `>` so prefixes and suffixes stay distinct from middle substrings. Then it extracts all **character n-grams** (contiguous character slices, commonly lengths $3$ to $6$ in standard FastText) plus the whole wrapped word itself.

Let $G_w$ be the set of character n-grams (and whole word) for word $w$, and let $z_g \in \mathbb{R}^d$ be the learned vector for piece $g$. FastText forms the word vector as the sum (some implementations report the average, which preserves cosine direction) of its piece vectors:

$$v_w = \sum_{g \in G_w} z_g.$$

Because `"voiceprint"` shares pieces with frequent words like `"voice"` and `"print"`, those shared vectors already received hundreds of clean gradient updates.

**Worked example.** Using length $n = 3$ for illustration, compare `"voiceprint"` with `"voice"` and `"print"` in Python:

```python
def ngrams(word, n=3):
    s = f"<{word}>"
    return [s[i:i+n] for i in range(len(s) - n + 1)]

vp, vo, pr = ngrams("voiceprint"), ngrams("voice"), ngrams("print")
print("voiceprint:", vp)
print("from voice:", [g for g in vp if g in vo])
print("from print:", [g for g in vp if g in pr])
print("bridge:    ", [g for g in vp if g not in vo and g not in pr])
```

```text
voiceprint: ['<vo', 'voi', 'oic', 'ice', 'cep', 'epr', 'pri', 'rin', 'int', 'nt>']
from voice: ['<vo', 'voi', 'oic', 'ice']
from print: ['pri', 'rin', 'int', 'nt>']
bridge:     ['cep', 'epr']
```

Eight of the ten 3-grams are shared with `"voice"` and `"print"`. Only the two bridging pieces (`cep`, `epr`) are unique to the compound. Suppose the four `"voice"` pieces sum to $v_{\text{voice}} = [1.2, 0.4]$, the four `"print"` pieces sum to $v_{\text{print}} = [0.4, 1.4]$, and the two unseen bridge pieces contribute $[0, 0]$. Then:
- $v_{\text{voiceprint}} = [1.2 + 0.4,\; 0.4 + 1.4] = [1.6,\; 1.8]$ (average across the 8 seen pieces: $[0.2,\; 0.225]$).
- Check cosine similarity to `"voice"`: dot product $(1.6)(1.2) + (1.8)(0.4) = 1.92 + 0.72 = 2.64$. Norms: $\|v_{\text{voiceprint}}\| = \sqrt{1.6^2 + 1.8^2} = \sqrt{5.80} \approx 2.4083$ and $\|v_{\text{voice}}\| = \sqrt{1.2^2 + 0.4^2} = \sqrt{1.60} \approx 1.2649$. So $\cos = 2.64 / (2.4083 \times 1.2649) \approx 0.8666$.
- Check cosine similarity to `"print"`: dot product $(1.6)(0.4) + (1.8)(1.4) = 0.64 + 2.52 = 3.16$. Norm $\|v_{\text{print}}\| = \sqrt{0.4^2 + 1.4^2} = \sqrt{2.12} \approx 1.4560$. So $\cos = 3.16 / (2.4083 \times 1.4560) \approx 0.9012$.

Even though `"voiceprint"` never received its own reliable updates, FastText places it close to both halves.

Modern Transformer models take a related route called **subword tokenisation** (such as **WordPiece** in BERT). Instead of keeping all overlapping character n-grams, WordPiece splits a rare word into non-overlapping known pieces, turning `"voiceprint"` into `["voice", "##print"]` (where `##` marks a continuation piece). FastText remains **static** (one vector per spelling), while BERT combines subwords with full-sentence attention, covered next.

:::check Why do boundary markers `<` and `>` help FastText distinguish the standalone word `"her"` from the substring `"her"` inside `"where"`?
With boundary markers, standalone `"her"` produces the whole-word token `<her>` and edge 3-grams `<he` and `er>`, whereas `"where"` produces `whe`, `her`, `ere` (and `<wh`, `re>`). Without markers, both share the exact same substring `"her"` with no clue about word boundaries.
:::

{{pyq:M25_8}}

## BERT: bidirectional context and inputs

**The problem.** Static embeddings (both Word2Vec and FastText) hand out one fixed vector per word spelling. In `"she sat on the river bank"` and `"he got a bank loan"`, `"bank"` gets the exact same coordinates. A small bag-of-words window also throws away word order and long-range links across a sentence.

**The idea.** Do not look up a finished meaning vector for a word. Feed the entire sentence into a deep bidirectional Transformer encoder (from [Transformers](learn-transformers.html)). Every token reads every other token on both its left and its right in every layer, so `"bank"` bends toward `"river"` in one sentence and toward `"loan"` in the next.

**The mechanism.** **BERT (Bidirectional Encoder Representations from Transformers)** uses a stack of Transformer **encoder** layers with **no causal mask**. Its workflow has two phases:
1. **Pre-training:** train on huge amounts of unlabelled text using self-supervised tasks (next section).
2. **Fine-tuning:** start from the pre-trained weights, add a small task-specific output layer (such as a linear classifier), and update all weights together on labelled downstream data.

Before the encoder layers run, BERT converts a sequence (either one sentence or a sentence pair `(A, B)`) into input vectors using **WordPiece** subword tokens and two special symbols:
- `[CLS]` sits at position $0$. Its final output vector acts as a summary of the whole input for sequence-level tasks.
- `[SEP]` marks the end of sentence `A` (separating `A` from `B`) and the end of sentence `B`.

At each position $i$, BERT adds three learned vectors of the **same dimension** $d$:

$$h_i^{(0)} = E_{\text{token}}(w_i) + E_{\text{segment}}(s_i) + E_{\text{position}}(i).$$

- **Token embedding** $E_{\text{token}}(w_i)$ identifies the WordPiece token ID.
- **Segment embedding** $E_{\text{segment}}(s_i)$ is $E_A$ for sentence `A` (including `[CLS]` and the first `[SEP]`) and $E_B$ for sentence `B` (including the final `[SEP]`).
- **Positional embedding** $E_{\text{position}}(i)$ tells the encoder where the token sits, since self-attention has no built-in sense of order.

<figure><svg viewBox="0 0 700 264" role="img" aria-label="BERT input representation summing token, segment, and positional embeddings column by column">
<defs>
<marker id="emb-b-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/></marker>
</defs>
<rect x="116" y="14" width="566" height="38" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="399" y="39" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Bidirectional Transformer Encoder</text>
<text x="104" y="100" text-anchor="end" fill="#bebaca" font-family="inherit" font-size="15">Token</text>
<text x="104" y="158" text-anchor="end" fill="#bebaca" font-family="inherit" font-size="15">Segment</text>
<text x="104" y="216" text-anchor="end" fill="#bebaca" font-family="inherit" font-size="15">Position</text>
<rect x="116" y="78" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="188" y="78" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="260" y="78" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="332" y="78" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="404" y="78" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="476" y="78" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="548" y="78" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="620" y="78" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<text x="148" y="100" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">[CLS]</text>
<text x="220" y="100" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">the</text>
<text x="292" y="100" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">cat</text>
<text x="364" y="100" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">sat</text>
<text x="436" y="100" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">[SEP]</text>
<text x="508" y="100" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">it</text>
<text x="580" y="100" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">ran</text>
<text x="652" y="100" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">[SEP]</text>
<line x1="148" y1="76" x2="148" y2="55" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#emb-b-arr)"/>
<line x1="220" y1="76" x2="220" y2="55" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#emb-b-arr)"/>
<line x1="292" y1="76" x2="292" y2="55" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#emb-b-arr)"/>
<line x1="364" y1="76" x2="364" y2="55" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#emb-b-arr)"/>
<line x1="436" y1="76" x2="436" y2="55" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#emb-b-arr)"/>
<line x1="508" y1="76" x2="508" y2="55" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#emb-b-arr)"/>
<line x1="580" y1="76" x2="580" y2="55" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#emb-b-arr)"/>
<line x1="652" y1="76" x2="652" y2="55" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#emb-b-arr)"/>
<text x="148" y="129" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="220" y="129" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="292" y="129" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="364" y="129" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="436" y="129" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="508" y="129" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="580" y="129" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="652" y="129" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<rect x="116" y="136" width="64" height="34" rx="6" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/>
<rect x="188" y="136" width="64" height="34" rx="6" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/>
<rect x="260" y="136" width="64" height="34" rx="6" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/>
<rect x="332" y="136" width="64" height="34" rx="6" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/>
<rect x="404" y="136" width="64" height="34" rx="6" fill="#24222e" stroke="#7fd6e0" stroke-width="1.4"/>
<rect x="476" y="136" width="64" height="34" rx="6" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/>
<rect x="548" y="136" width="64" height="34" rx="6" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/>
<rect x="620" y="136" width="64" height="34" rx="6" fill="#24222e" stroke="#c4b2ff" stroke-width="1.4"/>
<text x="148" y="158" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">A</text>
<text x="220" y="158" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">A</text>
<text x="292" y="158" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">A</text>
<text x="364" y="158" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">A</text>
<text x="436" y="158" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">A</text>
<text x="508" y="158" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">B</text>
<text x="580" y="158" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">B</text>
<text x="652" y="158" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">B</text>
<text x="148" y="187" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="220" y="187" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="292" y="187" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="364" y="187" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="436" y="187" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="508" y="187" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="580" y="187" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<text x="652" y="187" text-anchor="middle" fill="#9691a5" font-family="inherit" font-size="15">+</text>
<rect x="116" y="194" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="188" y="194" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="260" y="194" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="332" y="194" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="404" y="194" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="476" y="194" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="548" y="194" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<rect x="620" y="194" width="64" height="34" rx="6" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<text x="148" y="216" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">P0</text>
<text x="220" y="216" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">P1</text>
<text x="292" y="216" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">P2</text>
<text x="364" y="216" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">P3</text>
<text x="436" y="216" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">P4</text>
<text x="508" y="216" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">P5</text>
<text x="580" y="216" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">P6</text>
<text x="652" y="216" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">P7</text>
<text x="400" y="250" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Each column sums three vectors of equal size d</text>
</svg><figcaption>BERT adds token, segment, and positional embeddings element by element at every position. Adding instead of concatenating keeps the input width fixed at $d$.</figcaption></figure>

**Worked example.** Suppose $d = 3$ and you compute the input vector for `"cat"` at position $2$ inside sentence `A`:
- $E_{\text{token}}(\text{"cat"}) = [0.5,\; -0.3,\; 0.8]$
- $E_{\text{segment}}(A) = [0.1,\; 0.2,\; 0.0]$
- $E_{\text{position}}(2) = [0.0,\; 0.4,\; -0.2]$

Add entry by entry:

$$h_2^{(0)} = [0.5 + 0.1 + 0.0,\;\; -0.3 + 0.2 + 0.4,\;\; 0.8 + 0.0 - 0.2] = [0.6,\; 0.3,\; 0.6].$$

The output stays length $3$ (not $9$), so the encoder's hidden size stays fixed regardless of how many cues you combine.

:::check In the BERT input `[CLS] speech is wave [SEP] text is symbol [SEP]`, how many tokens are there in total, which positions get segment embedding A, and which get segment embedding B?
There are 9 tokens (positions 0 through 8). Positions 0 to 4 (`[CLS]`, `speech`, `is`, `wave`, `[SEP]`) get segment A, and positions 5 to 8 (`text`, `is`, `symbol`, `[SEP]`) get segment B.
:::

## Pre-training BERT: MLM counts and NSP

**The problem.** A left-to-right language model predicts the next word from earlier words only. If you tried that task on a bidirectional encoder, attention in layer 2 could look directly at the answer word sitting right next to it and trivially copy it. The network would memorize zero language.

**The idea.** Hide a small subset of input tokens and train BERT to reconstruct them using **both** left and right context at once. Add a second sentence-level puzzle so the `[CLS]` vector learns how two sentences connect.

**The mechanism.** BERT pre-training sums two self-supervised losses:

$$\mathcal{L} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{NSP}}.$$

1. **Masked Language Modeling (MLM).** In each sequence, randomly select $15\%$ of the tokens as prediction targets. Cross-entropy loss $\mathcal{L}_{\text{MLM}}$ is computed **only at those selected positions** (the remaining $85\%$ are untouched and contribute no MLM loss). Among the selected $15\%$:
   - **80%** are replaced with the special token `[MASK]`,
   - **10%** are replaced with a random token from the vocabulary,
   - **10%** are left unchanged.

   **Why not replace all 15% with `[MASK]`?** During fine-tuning and real-world inference, the token `[MASK]` **never appears**. If BERT only ever predicted hidden `[MASK]` slots, it would learn to concentrate its reasoning on `[MASK]` positions and build weaker representations for real visible words. Leaving $10\%$ unchanged reduces that **pre-training to fine-tuning mismatch** by forcing BERT to preserve accurate contextual vectors for real observed tokens too. Replacing $10\%$ with random words stops the model from lazily trusting whatever token sits in the slot.

2. **Next Sentence Prediction (NSP).** Feed sentence pairs `(A, B)` formatted as `[CLS] A [SEP] B [SEP]`. Half the time ($50\%$), `B` genuinely follows `A` in the document (label `IsNext`). The other half ($50\%$), `B` is drawn randomly from a different document (label `NotNext`). A binary classifier on the final `[CLS]` representation produces $\mathcal{L}_{\text{NSP}}$.

<figure><svg viewBox="0 0 700 226" role="img" aria-label="BERT MLM token selection split: 85 percent untouched and 15 percent selected, divided into 80 percent MASK, 10 percent random, and 10 percent unchanged">
<defs>
<marker id="emb-m-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/></marker>
<marker id="emb-m-p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/></marker>
</defs>
<rect x="16" y="76" width="128" height="58" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/>
<text x="80" y="100" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600">All tokens</text>
<text x="80" y="121" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">100%</text>
<rect x="200" y="20" width="154" height="54" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
<text x="277" y="43" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">Untouched</text>
<text x="277" y="63" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">85%</text>
<text x="372" y="52" fill="#bebaca" font-family="inherit" font-size="15">not in MLM loss</text>
<rect x="200" y="122" width="154" height="58" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="277" y="147" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600">Selected</text>
<text x="277" y="168" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">15% (in loss)</text>
<line x1="144" y1="95" x2="196" y2="49" stroke="#9691a5" stroke-width="1.6" marker-end="url(#emb-m-arr)"/>
<line x1="144" y1="115" x2="196" y2="148" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#emb-m-p)"/>
<rect x="424" y="84" width="258" height="38" rx="7" fill="#24222e" stroke="#7fd6e0" stroke-width="1.7"/>
<text x="553" y="108" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">80% [MASK] (12% of total)</text>
<rect x="424" y="132" width="258" height="38" rx="7" fill="#24222e" stroke="#c4b2ff" stroke-width="1.6"/>
<text x="553" y="156" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">10% random (1.5% of total)</text>
<rect x="424" y="180" width="258" height="38" rx="7" fill="#24222e" stroke="#9691a5" stroke-width="1.6"/>
<text x="553" y="204" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">10% unchanged (1.5% of total)</text>
<line x1="354" y1="141" x2="420" y2="104" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#emb-m-p)"/>
<line x1="354" y1="151" x2="420" y2="151" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#emb-m-p)"/>
<line x1="354" y1="161" x2="420" y2="198" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#emb-m-p)"/>
</svg><figcaption>BERT MLM masking tree. The 80%, 10%, and 10% probabilities apply only inside the selected 15%, giving 12%, 1.5%, and 1.5% of all tokens in the sequence.</figcaption></figure>

**Worked example (expected MLM counts).** By linearity of expectation, expected count equals number of tokens times probability. Take a sequence of length $N = 40$:
- Selected for MLM loss: $40 \times 0.15 = 6.0$.
- Replaced by `[MASK]`: $0.80 \times 6.0 = 4.8$ (check overall fraction: $40 \times 0.12 = 4.8$).
- Replaced by a random token: $0.10 \times 6.0 = 0.6$ (check: $40 \times 0.015 = 0.6$).
- Left unchanged: $0.10 \times 6.0 = 0.6$ (check: $40 \times 0.015 = 0.6$).
- Sum check: $4.8 + 0.6 + 0.6 = 6.0$, and $85\% + 12\% + 1.5\% + 1.5\% = 100\%$.

Now try a shorter sequence where rounding behaves awkwardly, $N = 12$:
- Selected: $12 \times 0.15 = 1.8 \approx 2$.
- `[MASK]`: $0.80 \times 1.8 = 1.44 \approx 1$.
- Random: $0.10 \times 1.8 = 0.18 \approx 0$.
- Unchanged: $0.10 \times 1.8 = 0.18 \approx 0$.

Notice that the exact decimals sum cleanly ($1.44 + 0.18 + 0.18 = 1.80$), whereas independent rounding gives $1 + 0 + 0 = 1$, which is short of $2$. Always write the exact decimals right next to the rounded values.

:::trap Multiply 80/10/10 by the selected count, not the whole sentence
For $N = 40$, `[MASK]` is $0.80 \times 6 = 4.8$ tokens, not $0.80 \times 40 = 32$ tokens. The 80/10/10 split only partitions the selected $15\%$.
:::

:::extra Later encoders dropped NSP
This lesson teaches the original BERT recipe (MLM + NSP). Follow-up encoders such as RoBERTa found that NSP was relatively easy to solve by topic matching alone and dropped it, training longer with MLM and fresh dynamic masks at every epoch.
:::

:::check In a 60-token sequence, what is the expected number of tokens replaced by a random token during BERT MLM training?
Selected tokens: $60 \times 0.15 = 9$. Random replacements: $0.10 \times 9 = 0.9$ (equivalently $60 \times 0.015 = 0.9$, about 1 token rounded).
:::

{{pyq:M25_10}}

## Word2Vec versus BERT side by side

**The problem.** Exam questions often ask you to list BERT's training recipe and contrast it directly with Word2Vec. Vague lines like "BERT is bigger and newer" score poorly; examiners look for specific technical axes.

**The idea.** Place both models side by side across six axes: embedding type, architecture, objective, context and order, tokenisation, and how you deploy them.

| Dimension | Word2Vec | BERT |
| --- | --- | --- |
| Embeddings | **Static**: one fixed vector per word type (blends senses of `"bank"`) | **Contextual**: vector changes with the full surrounding sentence |
| Architecture | Shallow 2-layer neural network | Deep multi-layer bidirectional Transformer encoder |
| Training objective | CBOW or Skip-gram on local window pairs | MLM (masked token prediction) + NSP (sentence-pair prediction) |
| Context and word order | Small fixed window; ignores order (bag-of-words) | Full-sequence bidirectional self-attention; explicit positional embeddings |
| Tokenisation / OOV | Whole-word vocabulary (fails on unseen or rare words) | WordPiece subword tokens (handles rare and unseen words) |
| Compute and usage | Fast and lightweight; exported as frozen lookup vectors | Expensive to pre-train; fine-tuned end-to-end with a task head |

:::note Where FastText sits
FastText sits between the two. Like Word2Vec, it trains quickly on local windows and outputs **static** vectors (so it cannot resolve polysemy). Unlike Word2Vec, it builds vectors from character n-grams, so it handles rare and unseen spellings.
:::

One critical warning: **do not call BERT a causal (left-to-right) language model** like GPT. Every self-attention layer in BERT reads both left and right context simultaneously. That bidirectionality is why BERT uses MLM rather than standard next-word prediction.

:::check Suppose you feed `"she sat by the river bank"` and `"he got a bank loan"` into Word2Vec and into BERT. For which model is the cosine similarity between the two `"bank"` vectors equal to 1.0, and why?
Word2Vec. It stores one static lookup vector per word type, so both sentences return the exact same vector for `"bank"` (cosine similarity 1.0). BERT computes a new vector using surrounding context, so the two `"bank"` vectors differ.
:::

{{pyq:S22_17}}

## Aligning two languages in one shared space

**The problem.** Suppose you train one Word2Vec model on an English corpus $C_{\text{en}}$ and a second Word2Vec model on a French corpus $C_{\text{fr}}$. Inside English, `"cat"` sits close to `"dog"`. Inside French, `"chat"` sits close to `"chien"`. Yet if you compare `"cat"` and `"chat"` directly, they sit nowhere near each other.

Why does that happen? Every Word2Vec objective depends **only on dot products within one language** ($u_{w_O}^\top v_{w_I}$). Rotate the entire French vector cloud by $90^\circ$ (or any angle) around the origin, and every French dot product stays completely unchanged. Two separately trained spaces land at arbitrary rotations relative to each other.

**The idea.** Train both languages together in one shared coordinate system, and add an elastic tether that pulls known translation pairs from a small bilingual dictionary $D$ close together. Once a few anchor pairs line up, the internal geometry of both languages pulls unlabelled translation pairs (like `"king"` and `"roi"`) into matching spots automatically.

<figure><svg viewBox="0 0 700 248" role="img" aria-label="Before and after cross-lingual alignment between English and French Word2Vec spaces">
<line x1="350" y1="16" x2="350" y2="232" stroke="#4b475c" stroke-width="1.2" stroke-dasharray="4 5"/>
<text x="172" y="26" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Separate training</text>
<text x="172" y="48" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">French rotated 90 deg (unaligned)</text>
<line x1="48" y1="150" x2="298" y2="150" stroke="#4b475c" stroke-width="1.2"/>
<line x1="175" y1="68" x2="175" y2="226" stroke="#4b475c" stroke-width="1.2"/>
<circle cx="239" cy="128" r="5" fill="#7fd6e0"/>
<text x="250" y="133" fill="#7fd6e0" font-family="inherit" font-size="15">cat</text>
<circle cx="223" cy="96" r="5" fill="#7fd6e0"/>
<text x="234" y="101" fill="#7fd6e0" font-family="inherit" font-size="15">dog</text>
<circle cx="117" cy="184" r="5" fill="#7fd6e0"/>
<text x="106" y="189" text-anchor="end" fill="#7fd6e0" font-family="inherit" font-size="15">king</text>
<circle cx="153" cy="86" r="5" fill="#c4b2ff"/>
<text x="142" y="91" text-anchor="end" fill="#c4b2ff" font-family="inherit" font-size="15">chat</text>
<circle cx="121" cy="118" r="5" fill="#c4b2ff"/>
<text x="110" y="123" text-anchor="end" fill="#c4b2ff" font-family="inherit" font-size="15">chien</text>
<circle cx="209" cy="208" r="5" fill="#c4b2ff"/>
<text x="220" y="213" fill="#c4b2ff" font-family="inherit" font-size="15">roi</text>
<text x="526" y="26" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">With alignment loss</text>
<text x="526" y="48" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">dictionary pairs pulled close</text>
<line x1="398" y1="150" x2="652" y2="150" stroke="#4b475c" stroke-width="1.2"/>
<line x1="510" y1="68" x2="510" y2="226" stroke="#4b475c" stroke-width="1.2"/>
<line x1="574" y1="128" x2="600" y2="128" stroke="#9691a5" stroke-width="1.6" stroke-dasharray="3 3"/>
<circle cx="574" cy="128" r="5" fill="#7fd6e0"/>
<circle cx="600" cy="128" r="5" fill="#c4b2ff"/>
<text x="563" y="133" text-anchor="end" fill="#7fd6e0" font-family="inherit" font-size="15">cat</text>
<text x="611" y="133" fill="#c4b2ff" font-family="inherit" font-size="15">chat</text>
<line x1="558" y1="94" x2="584" y2="94" stroke="#9691a5" stroke-width="1.6" stroke-dasharray="3 3"/>
<circle cx="558" cy="94" r="5" fill="#7fd6e0"/>
<circle cx="584" cy="94" r="5" fill="#c4b2ff"/>
<text x="547" y="99" text-anchor="end" fill="#7fd6e0" font-family="inherit" font-size="15">dog</text>
<text x="595" y="99" fill="#c4b2ff" font-family="inherit" font-size="15">chien</text>
<line x1="452" y1="184" x2="478" y2="184" stroke="#9691a5" stroke-width="1.6" stroke-dasharray="3 3"/>
<circle cx="452" cy="184" r="5" fill="#7fd6e0"/>
<circle cx="478" cy="184" r="5" fill="#c4b2ff"/>
<text x="441" y="189" text-anchor="end" fill="#7fd6e0" font-family="inherit" font-size="15">king</text>
<text x="489" y="189" fill="#c4b2ff" font-family="inherit" font-size="15">roi</text>
</svg><figcaption>Left: two separately trained spaces keep internal distances intact, but French sits rotated by 90 degrees. Right: adding a dictionary alignment penalty pulls paired words together so the whole space aligns.</figcaption></figure>

**The mechanism.** Let:
- $C_{\text{en}}$ and $C_{\text{fr}}$ be the English and French corpora, with vocabularies $V_{\text{en}}$ and $V_{\text{fr}}$,
- $c$ be the context window radius,
- $v_w, u_w \in \mathbb{R}^d$ be the center and context embeddings of word $w$,
- $D = \{(w_e, w_f)\}$ be the bilingual dictionary of equivalent word pairs,
- $\lambda > 0$ be a trade-off weight controlling how strongly the alignment term pulls.

To **minimize** one combined loss:

$$J(\theta) = \mathcal{L}_{\text{en}}(\theta) + \mathcal{L}_{\text{fr}}(\theta) + \lambda \, \mathcal{L}_{\text{align}}(\theta),$$

where the two monolingual Skip-gram negative log-likelihoods are:

$$\mathcal{L}_{\text{en}} = -\sum_{t=1}^{|C_{\text{en}}|} \sum_{\substack{-c \le j \le c \\ j \ne 0}} \log P(w_{t+j} \mid w_t), \qquad \mathcal{L}_{\text{fr}} = -\sum_{t=1}^{|C_{\text{fr}}|} \sum_{\substack{-c \le j \le c \\ j \ne 0}} \log P(w'_{t+j} \mid w'_t),$$

with $P(w_O \mid w_I) = \frac{\exp(u_{w_O}^\top v_{w_I})}{\sum_{w \in V} \exp(u_w^\top v_{w_I})}$ (in practice approximated with negative sampling), and the dictionary alignment penalty is squared Euclidean distance:

$$\mathcal{L}_{\text{align}} = \sum_{(w_e, w_f) \in D} \|v_{w_e} - v_{w_f}\|_2^2.$$

Each piece plays a clear job:
- $\mathcal{L}_{\text{en}}$ keeps English synonyms and grammar neighbours together.
- $\mathcal{L}_{\text{fr}}$ keeps French synonyms and grammar neighbours together.
- $\lambda \, \mathcal{L}_{\text{align}}$ penalizes separation between translation pairs $(w_e, w_f) \in D$. If $\lambda = 0$, the two spaces stay unaligned. If $\lambda$ is too huge, embeddings collapse onto dictionary anchors and distort monolingual relationships.

Two common alternatives for $\mathcal{L}_{\text{align}}$ work as well:
- Cosine distance: $\sum_{(w_e, w_f) \in D} \bigl(1 - \cos(v_{w_e}, v_{w_f})\bigr)$.
- A learned linear mapping $W$: $\sum_{(w_e, w_f) \in D} \|W v_{w_e} - v_{w_f}\|_2^2$ (or cross-lingual Skip-gram terms predicting $w_f$ from $w_e$ and vice versa).

**Worked example.** Take 2-D vectors for two translation pairs, $D = \{(\text{"cat"}, \text{"chat"}),\, (\text{"dog"}, \text{"chien"})\}$:
- English: $v_{\text{cat}} = [1.0, 0.0]$, $\;v_{\text{dog}} = [0.9, 0.2]$.
- French (unaligned, rotated $90^\circ$ counterclockwise): $v_{\text{chat}} = [0.0, 1.0]$, $\;v_{\text{chien}} = [-0.2, 0.9]$.

Check internal dot products before alignment:
- English: $v_{\text{cat}} \cdot v_{\text{dog}} = (1.0)(0.9) + (0.0)(0.2) = 0.9$.
- French: $v_{\text{chat}} \cdot v_{\text{chien}} = (0.0)(-0.2) + (1.0)(0.9) = 0.9$.

They match internally, yet across languages:
- $\|v_{\text{cat}} - v_{\text{chat}}\|_2^2 = (1 - 0)^2 + (0 - 1)^2 = 2.0$.
- $\|v_{\text{dog}} - v_{\text{chien}}\|_2^2 = (0.9 - (-0.2))^2 + (0.2 - 0.9)^2 = 1.21 + 0.49 = 1.7$.
- Alignment penalty with $\lambda = 0.5$: $0.5 \times (2.0 + 1.7) = 1.85$.

Now rotate the French cloud by $-90^\circ$ (clockwise), mapping $(x, y) \mapsto (y, -x)$:
- Aligned French: $v_{\text{chat}}' = [1.0, 0.0]$, $\;v_{\text{chien}}' = [0.9, 0.2]$.
- Internal French dot product: $(1.0)(0.9) + (0.0)(0.2) = 0.9$ (unchanged, so $\mathcal{L}_{\text{fr}}$ is unchanged).
- Alignment penalty: $0.5 \times (0.0 + 0.0) = 0.0$.

The joint loss drops sharply without harming either language's internal structure.

:::trap Match the sign of lambda to minimize versus maximize
If you write the monolingual terms as **maximizing** log-likelihood ($+\sum \log P$), you must **subtract** the distance penalty ($-\lambda \sum \|v_{w_e} - v_{w_f}\|_2^2$) or **add** a similarity reward ($+\lambda \sum \cos(v_{w_e}, v_{w_f})$). Adding a distance penalty while maximizing pushes translations apart.
:::

:::check Suppose someone maximizes $+\sum \log P_{\text{en}} + \sum \log P_{\text{fr}} + \lambda \sum_{(w_e, w_f) \in D} \|v_{w_e} - v_{w_f}\|_2^2$ with $\lambda > 0$. What goes wrong during training?
Because the objective is being maximized, adding a positive squared-distance term rewards making $\|v_{w_e} - v_{w_f}\|_2^2$ as large as possible, so translation pairs get pushed apart instead of pulled together.
:::

{{pyq:S22_12}}

With embeddings for text in place, the story moves next to [end-to-end speech recognition](learn-e2e.html), where one neural network maps sound straight to text. Right after that, the exact masking idea you saw in BERT returns for raw audio waveforms in [self-supervised speech learning](learn-ssl.html).

## What gets asked

This table covers six end terms and seven quizzes. The sample for embeddings is small (5 of 50 marks across the two recent end terms, 13 of 160 marks across the four older end terms, and 0 marks across the seven quizzes), so treat frequency counts cautiously if you rank topics.

| Question pattern | Where it appeared | Marks |
| --- | --- | :---: |
| Comparing BERT and Word2Vec (training and properties) | September 2022 end term; January 2023 end term (repeat) | 5 |
| Counting masked tokens in BERT MLM | May 2025 end term | 3 |
| Rare and unseen words across Word2Vec, FastText, and BERT | May 2025 end term | 2 |
| Cross-lingual Word2Vec objective | September 2022 end term | 3 |

## How to write the answer

For the **5-mark BERT training and Word2Vec comparison** question:
1. State the two-phase setup: self-supervised **pre-training** on unlabelled text, then end-to-end **fine-tuning** with a task head on labelled data.
2. Describe BERT's **input sum**: token (WordPiece), segment (sentence A vs. B), and positional embeddings, with `[CLS]` at the start and `[SEP]` separating/ending sentences.
3. Explain **MLM**: select $15\%$ of tokens; replace $80\%$ with `[MASK]`, $10\%$ with random, $10\%$ unchanged (to reduce pre-training/fine-tuning mismatch); predict using **bidirectional** context with cross-entropy loss.
4. Explain **NSP**: sentence pairs `(A, B)`, $50\%$ `IsNext` and $50\%$ `NotNext`, binary classification on `[CLS]`. Write $\mathcal{L} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{NSP}}$.
5. Give a **comparison table** with at least four clear axes: static vs. contextual, shallow 2-layer vs. deep bidirectional Transformer encoder, local window CBOW/Skip-gram vs. MLM + NSP, whole-word vs. WordPiece subwords, bag-of-words order vs. positional embeddings, frozen features vs. fine-tuning.
6. Add one line noting BERT is **bidirectional**, not causal left-to-right.

For the **3-mark cross-lingual Word2Vec objective** question:
1. Define all symbols: corpora $C_{\text{en}}, C_{\text{fr}}$, window $c$, input/output vectors $v_w, u_w$, dictionary $D = \{(w_e, w_f)\}$, and weight $\lambda > 0$.
2. State explicitly whether you are **minimizing** loss or **maximizing** log-likelihood.
3. Write the two monolingual Skip-gram (or CBOW) terms, showing the softmax probability formula (and noting negative sampling is used in practice).
4. Write the dictionary alignment term, e.g. $\mathcal{L}_{\text{align}} = \sum_{(w_e, w_f) \in D} \|v_{w_e} - v_{w_f}\|_2^2$ (or cosine distance).
5. Combine all three terms with the right sign on $\lambda$ and explain in one sentence why it works (internal structure preserved while translations are pulled close).

For **MLM expected-count questions**, write the selection count first ($N \times 0.15$), multiply $0.80, 0.10, 0.10$ by that count (not by $N$), display exact decimals beside rounded integers, and explain the `[MASK]` mismatch at fine-tuning time.

## Do not lose marks here

- **Wrong:** multiplying $80\%, 10\%, 10\%$ by the sentence length $N$. **Right:** multiply them by the expected number of selected tokens ($0.15 N$).
- **Wrong:** reporting only rounded counts like `1, 0, 0` without decimals. **Right:** write the exact expectations (`1.44, 0.18, 0.18` for $N = 12$) beside any rounded integers so the examiner sees they sum to the selected count.
- **Wrong:** saying Word2Vec generates reliable embeddings for rare compound words. **Right:** Word2Vec learns one atomic vector per whole word and gets too few updates on rare words (or drops them below a frequency cutoff); FastText and BERT handle them via subwords (plus context in BERT).
- **Wrong:** calling BERT a left-to-right (causal) model. **Right:** BERT is bidirectional in every encoder layer; that is why it masks tokens instead of predicting the next token.
- **Wrong:** adding $+\lambda \sum \|v_{w_e} - v_{w_f}\|_2^2$ to a maximization objective. **Right:** subtract squared distance when maximizing, or add squared distance when minimizing negative log-likelihood.
- **Wrong:** claiming FastText gives contextual embeddings. **Right:** FastText is still static (one vector per spelling); it only solves the out-of-vocabulary and rare-word spelling problem.
- **Wrong:** skipping symbol definitions or forgetting to state whether an objective is minimized or maximized. **Right:** label every variable ($C_{\text{en}}, C_{\text{fr}}, D, v_w, u_w, \lambda > 0$) and state `minimize` or `maximize` before the equation.

## Quick recap

- One-hot vectors are $|V|$-dimensional, sparse, and orthogonal ($\cos = 0$ for every distinct pair), so they encode no similarity.
- Word2Vec learns dense static vectors from local co-occurrence via **CBOW** (context predicts center) or **Skip-gram** (center predicts each context word).
- Full softmax costs $O(|V|)$ per step; **negative sampling** replaces it with $1 + K$ binary sigmoid checks.
- **Cosine similarity** measures vector direction while ignoring length; static vectors cannot separate different senses of a polysemous word like `"bank"`.
- **FastText** wraps words in `<` and `>` and sums character n-gram vectors, building meaningful static representations for rare and unseen words.
- **BERT** sums **token** (WordPiece), **segment** (A vs. B), and **positional** embeddings and runs a deep **bidirectional** Transformer encoder.
- BERT pre-trains with **MLM** ($15\%$ selected; $80\%$ `[MASK]`, $10\%$ random, $10\%$ unchanged to reduce mismatch) and **NSP** ($50\%$ `IsNext` / $50\%$ `NotNext` on `[CLS]`), then fine-tunes end-to-end.
- Cross-lingual Word2Vec minimizes $\mathcal{L}_{\text{en}} + \mathcal{L}_{\text{fr}} + \lambda \sum_{(w_e, w_f) \in D} \|v_{w_e} - v_{w_f}\|_2^2$ so dictionary anchors fix the arbitrary rotation between spaces.
- Always double-check exact decimals in MLM counts, sign of $\lambda$, and static vs. contextual distinctions.

## Key terms

- **Word embedding**: A dense, low-dimensional vector representing a word so similar words lie close together in space.
- **One-hot vector**: A sparse $|V|$-dimensional vector with a single 1 at the word's index and 0 everywhere else.
- **Distributional hypothesis**: The idea that words occurring in similar surrounding contexts tend to have similar meanings.
- **CBOW**: A Word2Vec objective that averages surrounding context vectors to predict the masked center word.
- **Skip-gram**: A Word2Vec objective that takes a center word and predicts each surrounding context word within a window.
- **Negative sampling**: A training shortcut that replaces full-vocabulary softmax with binary sigmoid checks on one true pair and $K$ random noise words.
- **Cosine similarity**: The normalized dot product between two vectors, measuring how closely they point in the same direction.
- **Static embedding**: A representation that assigns one fixed vector to each word type regardless of the sentence it appears in.
- **Polysemy**: A word having multiple unrelated meanings under the same spelling, such as river bank and money bank.
- **Out-of-vocabulary (OOV)**: A word missing from a model's fixed training vocabulary and therefore lacking a learned vector.
- **FastText**: A subword extension of Word2Vec that represents each word as the sum of its character n-gram vectors.
- **WordPiece**: A subword tokeniser used by BERT that splits rare words into known pieces such as voice and ##print.
- **Contextual embedding**: A representation computed from the whole sentence so the same word gets different vectors in different contexts.
- **Masked Language Modeling (MLM)**: BERT's pre-training task of recovering 15% selected tokens using both left and right context.
- **Next Sentence Prediction (NSP)**: BERT's binary pre-training task on `[CLS]` deciding whether sentence B actually follows sentence A.
- **Cross-lingual alignment**: Adding a bilingual dictionary penalty to joint monolingual objectives so translations sit close in one shared space.

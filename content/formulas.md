## Sound and sampling

| What | Formula | Remember |
|---|---|---|
| Frequency and period | $f = \dfrac{1}{T}$ | A period of $5$ ms is $200$ Hz |
| Highest frequency you can record | $f_{\max} = \dfrac{f_s}{2}$ | Sample at more than twice the highest frequency |
| Alias of a tone above $f_s/2$ | $f_{\text{heard}} = \lvert f - k f_s \rvert$ | Pick the whole number $k$ that lands between $0$ and $f_s/2$ |
| Samples in a clip | $N = f_s \times \text{seconds}$ | A $25$ ms window at $16$ kHz is $400$ samples |
| Number of frames | $\left\lfloor\dfrac{N - \text{window}}{\text{hop}}\right\rfloor + 1$ | No padding. Work in samples, not milliseconds |
| DFT | $X[k]=\sum_{n=0}^{N-1} x[n]\,e^{-j2\pi kn/N}$ | Bin $k$ sits at $k f_s/N$ Hz |
| Tube closed at one end | $F_n = \dfrac{(2n-1)\,c}{4L}$ | $c$ is the speed of sound, $L$ the tube length |
| Mel scale | $m = 2595\,\log_{10}\!\left(1+\dfrac{f}{700}\right)$ | Nearly straight below $1$ kHz, squeezed above |

MFCC order: pre-emphasis, frames, window, FFT, mel filters, log, DCT. A usual frame has $13$ values, or $39$ with first and second differences.

## Clusters and Gaussian mixtures

| What | Formula | Remember |
|---|---|---|
| k-means assignment | $\arg\min_k \lVert x-\mu_k\rVert^2$ | Then each centre becomes the mean of its points |
| Gaussian | $\mathcal N(x\mid\mu,\sigma^2)=\dfrac{1}{\sqrt{2\pi\sigma^2}}\,e^{-(x-\mu)^2/2\sigma^2}$ | A density can be larger than $1$ |
| Mixture | $p(x)=\sum_k \pi_k\,\mathcal N(x\mid\mu_k,\Sigma_k)$ | The weights $\pi_k$ add to $1$ |
| Log-likelihood | $\sum_{n}\ln\sum_{k}\pi_k\,\mathcal N(x_n\mid\mu_k,\Sigma_k)$ | The sum over $k$ stays inside the log |
| E step | $\gamma_{nk}=\dfrac{\pi_k\,\mathcal N(x_n\mid\mu_k,\Sigma_k)}{\sum_j \pi_j\,\mathcal N(x_n\mid\mu_j,\Sigma_j)}$ | Each point's shares add to $1$ |
| M step | $N_k=\sum_n\gamma_{nk}$<br>$\mu_k=\dfrac{1}{N_k}\sum_n\gamma_{nk}x_n$<br>$\pi_k=\dfrac{N_k}{N}$ | Variance uses the new mean |

## Hidden Markov models

Here $\pi_i$ is a start probability, $a_{ij}$ goes from state $i$ to state $j$, and $b_j(o_t)$ is how likely state $j$ is to produce the observation at time $t$.

| What | Formula | Remember |
|---|---|---|
| First column | $\pi_i\, b_i(o_1)$ | The same for both algorithms |
| Forward | $\alpha_j(t)=\Big[\sum_i \alpha_i(t-1)\,a_{ij}\Big] b_j(o_t)$ | Add the paths. Total is $\sum_j\alpha_j(T)$ |
| Viterbi | $\gamma_j(t)=\Big[\max_i \gamma_i(t-1)\,a_{ij}\Big] b_j(o_t)$ | Keep the best path and a back-pointer |
| Backward | $\beta_i(t)=\sum_j a_{ij}\,b_j(o_{t+1})\,\beta_j(t+1)$ | Starts from $\beta_i(T)=1$ |

## Recognising words

| What | Formula | Remember |
|---|---|---|
| Bayes decoding | $\hat W=\arg\max_W P(X\mid W)\,P(W)$ | Acoustic model times language model |
| Bigram | $P(w_i\mid w_{i-1})=\dfrac{C(w_{i-1},w_i)}{C(w_{i-1})}$ | The bottom counts pairs that start with $w_{i-1}$ |
| Trigram | $P(w_3\mid w_1,w_2)=\dfrac{C(w_1,w_2,w_3)}{C(w_1,w_2)}$ | It looks back two words |
| Triphones for $N$ phones | $N^2$ for one centre phone, $N^3$ in all | Read which one is asked |
| Word error rate | $\text{WER}=\dfrac{S+D+I}{N_{\text{ref}}}$ | Divide by the reference length. It can pass $100\%$ |

## Neural networks

| What | Formula | Remember |
|---|---|---|
| Sigmoid | $\sigma(z)=\dfrac{1}{1+e^{-z}}$ | Slope $\sigma(1-\sigma)$, at most $0.25$ |
| Tanh | $\tanh z$ | Slope $1-\tanh^2 z$ |
| ReLU | $\max(0,z)$ | Slope $0$ or $1$ |
| Softmax | $p_i=\dfrac{e^{z_i}}{\sum_j e^{z_j}}$ | Outputs add to $1$ |
| Cross-entropy | $L=-\ln p_{\text{true}}$ | With softmax, the slope is $p-y$ |
| Dense layer parameters | $n_{\text{in}}\,n_{\text{out}}+n_{\text{out}}$ | The last term is the biases |
| Gradient step | $w\leftarrow w-\eta\,\dfrac{\partial L}{\partial w}$ | $\eta$ is the learning rate |

## Convolution

| What | Formula | Remember |
|---|---|---|
| Output length | $\left\lfloor\dfrac{I+2P-K}{S}\right\rfloor+1$ | Round down, then add one |
| With dilation $D$ | $\left\lfloor\dfrac{I+2P-D(K-1)-1}{S}\right\rfloor+1$ | $D=1$ gives the line above |
| Parameters | $C_{\text{out}}\,(K\cdot K\cdot C_{\text{in}}+1)$ | Use $K$ once for 1D convolution |
| Total stride | $S_1\times S_2\times\cdots$ | Strides multiply |
| Receptive field | $R_l=R_{l-1}+(K_l-1)\,J_{l-1}$<br>$J_l=J_{l-1}S_l$ | Start with $R_0=1$, $J_0=1$ |

## Recurrent networks and attention

| What | Formula | Remember |
|---|---|---|
| Plain RNN | $h_t=\tanh(W_h h_{t-1}+W_x x_t+b)$ | The same weights at every step |
| LSTM cell state | $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$ | The addition lets the gradient survive |
| LSTM output | $h_t=o_t\odot\tanh(c_t)$ | Three gates: forget, input, output |
| Attention | $\operatorname{softmax}\!\left(\dfrac{QK^\top}{\sqrt{d_k}}\right)V$ | In cross-attention, $Q$ comes from the decoder and $K,V$ from the encoder |
| Head size | $d_k=\dfrac{d_{\text{model}}}{h}$ | More heads do not add parameters |

## Sequence to sequence without alignments

| What | Formula | Remember |
|---|---|---|
| CTC | $P(y\mid x)=\sum_{\text{paths}\to y}\ \prod_t P(\pi_t\mid x)$ | Merge repeats first, then remove blanks |
| Shortest CTC input | $U + (\text{number of adjacent repeats})$ | "hello" needs $6$ frames |
| RNN-T joiner | $z_{t,u}=W\tanh(h_t^{\text{enc}}+h_u^{\text{pred}})$ | Blank moves in time. A label moves in text |

## Tokens and codecs

| What | Formula | Remember |
|---|---|---|
| Bits per token | $\log_2(\text{codebook size})$ | $1024$ entries is $10$ bits |
| Bitrate | $\text{frames per second}\times\text{codebooks}\times\log_2(\text{size})$ | In bits per second |
| Tokens in a clip | $\text{seconds}\times\text{frames per second}\times\text{codebooks}$ | Fewer after repeats are merged |
| Residual VQ | $r_i=r_{i-1}-q_i$<br>$\hat x=\sum_i q_i$ | Each stage codes what the last one missed |
| Size of the RVQ grid | $K^M$ points from $M\times K$ stored vectors | $M$ codebooks of $K$ entries |

## Speakers and scores

| What | Formula | Remember |
|---|---|---|
| Cosine score | $\dfrac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}$ | Accept when it is at or above the threshold |
| False acceptance rate | $\dfrac{\text{impostors accepted}}{\text{impostor trials}}$ | Falls as the threshold rises |
| False rejection rate | $\dfrac{\text{true speakers rejected}}{\text{true trials}}$ | Rises as the threshold rises |
| Equal error rate | the rate where the two are equal | Lower is better |
| Diarisation error rate | $\dfrac{\text{missed}+\text{false alarm}+\text{wrong speaker}}{\text{total speech time}}$ | All four are times |
| Permutation invariant loss | $\min_{\text{orders}}\ \sum_i L(\hat s_i, s_{\text{order}(i)})$ | $n$ speakers give $n!$ orders |

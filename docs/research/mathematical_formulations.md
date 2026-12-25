# ASTRAEA Mathematical Problem Formulations

**Document:** Phase 0 Mathematical Foundation  
**Scope:** Formal definitions, objective functions, probability structures, and modeling assumptions across Engines 01–12.  

---

## 0. Shared Notation

- $t \in \mathbb{R}_{\ge 0}$: continuous or discrete event timestamp; $\mathcal{F}_t$ denotes the filtration (all information strictly observable at or before time $t$, preventing lookahead leakage).
- $i, j \in \mathcal{V}$: financial entities (customers, accounts, merchants, firms, institutions).
- $\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t, \tau_V, \tau_E, \mathbf{X}_t, \mathbf{E}_t)$: heterogeneous temporal financial multigraph observable up to time $t$, with node type map $\tau_V$, edge type map $\tau_E$, node features $\mathbf{X}_t$, and timestamped edge features $\mathbf{E}_t$.
- $\mathbf{H}_i(t)$: historical behavioral sequence of entity $i$ up to time $t$.
- $\mathbf{S}_t \in \mathbb{R}^{d_m}$: macroeconomic state vector at time $t$.

---

## Engine 01 — Financial Fraud Intelligence

### 1.1 Supervised Posterior & Cost-Sensitive Classification
Given transaction feature vector $\mathbf{x}_t$, local graph state $\mathcal{G}_t$, and entity behavioral history $\mathbf{H}_t$, estimate the calibrated posterior fraud probability:
$$p_t = P(F_t = 1 \mid \mathbf{x}_t, \mathcal{G}_t, \mathbf{H}_t; \theta)$$

Under asymmetric financial costs—false negative cost $C_{\text{FN}}(a_t) = \alpha \cdot a_t$ (proportional to transaction amount $a_t$) and false positive cost $C_{\text{FP}}$ (investigation expense + customer friction)—the Bayes-optimal decision rule minimizes expected cost:
$$\mathcal{L}_{\text{cost}}(\theta) = \mathbb{E}\left[ y_t C_{\text{FN}}(a_t) (1 - \hat{p}_t) + (1 - y_t) C_{\text{FP}} \hat{p}_t \right]$$

### 1.2 Zero-Day / Unsupervised Anomaly Discovery
For previously unseen fraud mechanisms, learn a normal-behavior density or reconstruction manifold $q_\phi(\mathbf{x}_t \mid \mathbf{H}_t, \mathcal{G}_t)$ (e.g., VAE / temporal sequence model / isolation forest) and define the anomaly score:
$$s_{\text{anom}}(t) = -\log q_\phi(\mathbf{x}_t \mid \mathbf{H}_t, \mathcal{G}_t) \quad \text{or} \quad \mathbb{E}_{q_\phi(z \mid x)}\left[-\log p_\theta(x \mid z)\right] + D_{\text{KL}}\!\left(q_\phi(z \mid x)\,\|\,p(z)\right)$$

---

## Engine 02 — Financial Crime Network Intelligence

### 2.1 Temporal Heterogeneous Graph Representation
At time $t$, each node $v \in \mathcal{V}_t$ maintains memory state $\mathbf{m}_v(t)$ updated asynchronously upon interaction events $e = (u, v, t, \mathbf{e}_{uv}, \tau_E(e))$:
$$\mathbf{m}_v(t^+) = \text{MemUpdate}\!\left(\mathbf{m}_v(t^-), \text{Msg}(\mathbf{m}_u(t^-), \mathbf{m}_v(t^-), \Delta t_v, \mathbf{e}_{uv})\right)$$
$$\mathbf{z}_v(t) = \sum_{r \in \mathcal{R}} \sum_{u \in \mathcal{N}_r(v, t)} \alpha_{uv}^{(r)}(t) \, \mathbf{W}_r \mathbf{h}_u(t^-)$$
where $\mathcal{R}$ is the set of relation types (transfers, shared device, shared ownership, common counterparty, merchant link) and $\alpha_{uv}^{(r)}(t)$ are temporal attention weights with time encoding $\Phi(t - t_{uv})$.

### 2.2 Temporal Money-Flow Indicators
For a directed weighted temporal subgraph $\mathcal{S} \subseteq \mathcal{G}_{[t-\Delta, t]}$:
- **Circularity / Round-tripping indicator:** existence of time-respecting directed paths $v_0 \xrightarrow{t_1} v_1 \xrightarrow{t_2} \cdots \xrightarrow{t_k} v_0$ with $t_1 \le t_2 \le \dots \le t_k$ and retained value ratio $\frac{\min_m a_m}{a_1} \ge \rho$.
- **Layering / Pass-through velocity:** ratio of outflow to inflow within narrow window $\delta$: $\nu(v, \delta) = \frac{\sum_{e \in \text{out}(v,\delta)} a_e}{\sum_{e \in \text{in}(v,\delta)} a_e + \epsilon}$ combined with short holding time $\Delta t_{\text{hold}}$.
- **Subgraph anomaly score:** $A(\mathcal{S}) = \text{Score}_{\text{density}}(\mathcal{S}) + \text{Score}_{\text{sync}}(\mathcal{S}) + \text{Score}_{\text{flow}}(\mathcal{S})$, explicitly labeled as an *investigative indicator*, never proof of criminal intent.

---

## Engine 03 — Quantitative Credit Risk Intelligence

### 3.1 Core Expected Credit Loss (ECL) Identity
For obligor $i$ over horizon $T$ (12-month Stage 1 vs. lifetime Stage 2/3 under IFRS 9):
$$\text{PD}_{i}(t, T) = P(\tau_i \le t + T \mid \tau_i > t, \mathcal{F}_t)$$
$$\text{LGD}_{i} = \mathbb{E}\!\left[\frac{\text{EAD}_i - \text{PV}(\text{Recoveries}_i)}{\text{EAD}_i} \,\middle|\, \tau_i \le t + T, \mathcal{F}_t\right]$$
$$\text{ECL}_i(t) = \sum_{s=1}^{S} w_s \sum_{k=1}^{T} \frac{\text{MPD}_{i,k}^{(s)} \cdot \text{LGD}_{i,k}^{(s)} \cdot \text{EAD}_{i,k}^{(s)}}{(1 + r_{\text{EIR}, i})^k}$$
where $w_s$ are macroeconomic scenario weights ($\sum_s w_s = 1$), $\text{MPD}_{i,k}^{(s)}$ is the marginal probability of defaulting in period $k$ under scenario $s$, and $r_{\text{EIR},i}$ is the effective interest rate.

### 3.2 Survival & Competing-Risks Formulation
Let $T_i$ be time-to-event and $K_i \in \{\text{Default}, \text{Prepayment}, \text{Censored}\}$ be the competing event type. The cause-specific hazard is:
$$h_k(t \mid \mathbf{x}_i(t)) = \lim_{\Delta t \to 0} \frac{P(t \le T_i < t + \Delta t, K_i = k \mid T_i \ge t, \mathbf{x}_i(t))}{\Delta t}$$
For proportional hazards: $h_k(t \mid \mathbf{x}_i) = h_{0k}(t) \exp(\beta_k^\top \mathbf{x}_i)$, generalized to neural time-varying hazards in deep survival models.

### 3.3 PIT vs. TTC Distinction
- **Point-in-Time (PIT) PD:** conditioned on current macroeconomic state $\mathbf{S}_t$ and dynamic borrower trajectory $\mathbf{H}_i(t)$ (used for IFRS 9 ECL and early warning).
- **Through-the-Cycle (TTC) PD:** integrated over the long-run stationary distribution of macroeconomic states $\pi(\mathbf{S})$ (used for long-run rating stability and Basel capital benchmarking).

---

## Engine 04 — Macroeconomic & Financial Econometrics

### 4.1 Vector Autoregression (VAR / Bayesian VAR)
$$\mathbf{S}_t = \mathbf{c} + \sum_{\ell=1}^{p} \mathbf{A}_\ell \mathbf{S}_{t-\ell} + \boldsymbol{\varepsilon}_t, \qquad \boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$$
In BVAR, Minnesota or hierarchical shrinkage priors on $(\mathbf{A}_1, \dots, \mathbf{A}_p, \boldsymbol{\Sigma})$ stabilize multi-horizon density forecasts under finite macro histories.

### 4.2 Volatility & Regime Switching
- **GARCH(1,1):** $\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2$ with $\omega > 0, \alpha \ge 0, \beta \ge 0, \alpha + \beta < 1$.
- **Markov-Switching Regime Model:** latent discrete regime $M_t \in \{1, \dots, K\}$ with transition matrix $P_{ab} = P(M_t = b \mid M_{t-1} = a)$ governing regime-dependent parameters $(\mathbf{c}^{(M_t)}, \mathbf{A}_\ell^{(M_t)}, \boldsymbol{\Sigma}^{(M_t)})$.

### 4.3 Local Projections (Jordà) for Macro Credit Stress
For horizon $h = 1, \dots, H$, estimate impulse response $\beta_h$ of credit distress outcome $Y_{t+h}$ to macro shock $\Delta S_t$:
$$Y_{t+h} = \alpha_h + \beta_h \Delta S_t + \boldsymbol{\gamma}_h^\top \mathbf{W}_t + u_{t+h}$$
with Newey-West HAC standard errors to account for serial correlation across horizons.

---

## Engine 05 — Causal Financial Intelligence

### 5.1 Structural Causal Model (SCM)
Define $\mathcal{M} = (\mathbf{U}, \mathbf{V}, \mathbf{F}, P(\mathbf{U}))$ where endogenous variables $V_j = f_j(\text{PA}_j, U_j)$ capture borrower fundamentals, macroeconomic conditions, counterparty health, and credit/fraud outcomes. Interventional effect under $\text{do}(A = a)$:
$$\tau(a, a') = \mathbb{E}[Y \mid \text{do}(A = a)] - \mathbb{E}[Y \mid \text{do}(A = a')]$$

### 5.2 Double / Debiased Machine Learning (DML)
For partially linear credit deterioration model $Y = \theta_0 A + g_0(\mathbf{X}) + \varepsilon$, $A = m_0(\mathbf{X}) + \eta$, use cross-fitted Neyman-orthogonal score:
$$\psi(\mathbf{W}; \theta, \hat{\eta}) = \left(Y - \hat{\ell}(\mathbf{X}) - \theta(A - \hat{m}(\mathbf{X}))\right)(A - \hat{m}(\mathbf{X}))$$
where $\ell(\mathbf{X}) = \mathbb{E}[Y \mid \mathbf{X}]$.

### 5.3 Mandatory Identification Disclosure
Every causal estimate reported by Engine 05 must explicitly attach: (1) the causal DAG assumptions, (2) positivity/overlap diagnostics, (3) sensitivity bounds to unobserved confounding (e.g., Rosenbaum / Cinelli-Hazlett), and (4) whether the estimate is observational vs. simulator-verified.

---

## Engine 06 — Adversarial Financial AI

### 6.1 Distributionally Robust Optimization (DRO)
Train parameters $\theta$ to minimize worst-case expected loss over a distribution ball $\mathcal{B}_\rho(P_0)$ (e.g., Wasserstein or $f$-divergence ambiguity set) around empirical training distribution $P_0$:
$$\min_{\theta} \sup_{Q \in \mathcal{B}_\rho(P_0)} \mathbb{E}_{(x,y) \sim Q}\left[\ell(f_\theta(x), y)\right]$$

### 6.2 Drift & Shift Detection
Monitor covariate shift (Population Stability Index, MMD, KS test), label/concept drift (ADWIN / Page-Hinkley on rolling calibration residual $e_t = y_t - \hat{p}_t$), and adversarial evasion resilience under bounded feature perturbations $\delta \in \Delta_{\text{feasible}}(x)$ respecting domain validity constraints (e.g., accounting identities, non-negative amounts).

---

## Engine 07 — Bayesian Financial Decision Intelligence

### 7.1 Uncertainty Decomposition
Given posterior parameter distribution $p(\theta \mid \mathcal{D})$ (approximated via Deep Ensembles, MC Dropout, Variational Inference, or Laplace/MCMC):
$$\underbrace{\text{Var}(y \mid x, \mathcal{D})}_{\text{Total predictive uncertainty}} = \underbrace{\mathbb{E}_{p(\theta \mid \mathcal{D})}\!\left[\text{Var}(y \mid x, \theta)\right]}_{\text{Aleatoric (irreducible)}} + \underbrace{\text{Var}_{p(\theta \mid \mathcal{D})}\!\left(\mathbb{E}[y \mid x, \theta]\right)}_{\text{Epistemic (reducible / OOD)}}$$
For binary classification, epistemic uncertainty is equivalently measured by mutual information (BALD):
$$\mathbb{I}(y; \theta \mid x, \mathcal{D}) = H\!\left(\mathbb{E}_\theta[p(y \mid x, \theta)]\right) - \mathbb{E}_\theta\!\left[H(p(y \mid x, \theta))\right]$$

### 7.2 Conformal Prediction & Selective Abstention
Using a chronological calibration set $\mathcal{D}_{\text{cal}}$ with nonconformity score $s(x, y)$ and miscoverage level $\alpha \in (0, 1)$, form prediction set $C_\alpha(x) = \{y : s(x, y) \le \hat{q}_{1-\alpha}\}$ with finite-sample marginal coverage $P(Y_{n+1} \in C_\alpha(X_{n+1})) \ge 1 - \alpha$ under exchangeability (and adaptive conformal inference $\alpha_t$ under temporal shift). When $|C_\alpha(x)| > 1$ or epistemic uncertainty exceeds $\tau_{\text{epi}}$, Engine 07 emits **`ABSTAIN / HUMAN_REVIEW`**.

---

## Engine 08 — Portfolio & Systemic Risk Intelligence

### 8.1 Correlated Portfolio Default (Factor Copula)
Model latent obligor asset return $Z_i = \sqrt{\rho_i} M + \sqrt{1 - \rho_i} \epsilon_i$ (Gaussian or Student-$t$ factor copula), where default occurs iff $Z_i \le \Phi^{-1}(\text{PD}_i)$. Portfolio loss $L = \sum_{i=1}^N \text{EAD}_i \cdot \text{LGD}_i \cdot \mathbb{I}(Z_i \le \Phi^{-1}(\text{PD}_i))$.

### 8.2 Coherent Tail Risk Measures
At confidence level $\alpha \in (0, 1)$ (e.g., 99% or 99.9%):
$$\text{VaR}_\alpha(L) = \inf \{ l \in \mathbb{R} : P(L \le l) \ge \alpha \}, \qquad \text{ES}_\alpha(L) = \frac{1}{1 - \alpha} \int_\alpha^1 \text{VaR}_u(L)\, du$$

### 8.3 Network Risk Contagion
Model discrete-time risk propagation across weighted exposure matrix $\mathbf{A} = (A_{ij})$ and macro state $\mathbf{S}_t$:
$$R_i(t+1) = f\!\left(R_i(t), \sum_{j \neq i} A_{ij} \, g(R_j(t)), \mathbf{S}_t, \varepsilon_i(t)\right)$$
Instantiated via Eisenberg-Noe clearing payment vectors and DebtRank capital-erosion dynamics for systemic stress and reverse stress testing.

---

## Engine 09 — Intelligent Investigation & Decision Optimization

### 9.1 Budget-Constrained Expected Utility Maximization
Given candidate alert set $\mathcal{I} = \{1, \dots, N\}$, posterior fraud/distress distributions $p_i$, expected loss exposure $L_i$, uncertainty penalty $\lambda_u u_i$, customer friction cost $F_i$, investigation resource cost $c_i$, and total investigator budget $B$:
$$\max_{\pi \in \{0,1\}^N} \sum_{i=1}^N \pi_i \, \mathbb{E}\!\left[U_i(\pi_i) \mid \mathcal{F}_t\right] \quad \text{subject to} \quad \sum_{i=1}^N c_i \pi_i \le B, \quad \mathbf{A}_{\text{cap}} \boldsymbol{\pi} \le \mathbf{b}_{\text{cap}}$$
where $\mathbb{E}[U_i] = p_i \cdot \eta_i L_i - (1 - p_i) F_i - c_i - \lambda_u u_i$ (with recovery efficiency $\eta_i \in [0,1]$). Extended sequentially via constrained contextual bandits / active learning where investigator outcomes update posterior beliefs.

---

## Engine 10 — Explainable, Responsible & Regulated AI

- **Local Attribution:** Shapley value $\phi_j(f, x) = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!(|F|-|S|-1)!}{|F|!} \left[f_{S \cup \{j\}}(x) - f_S(x)\right]$ plus minimal-action counterfactual explanations $\arg\min_{x'} d(x, x') \text{ s.t. } f(x') \in \mathcal{Y}_{\text{target}}$ and subgraph evidence attribution.
- **Fairness Constraints:** Monitor demographic parity difference, equalized odds difference, and calibration-by-group $\max_g |\mathbb{E}[Y \mid \hat{p}=p, G=g] - p|$ across protected/monitored subgroups.
- **Tamper-Evident Audit Chain:** $h_k = \text{SHA256}(h_{k-1} \,\|\, \text{canonical\_json}(r_k))$ guaranteeing append-only provenance verification.

---

## Engine 11 — ASTRAEA Financial Foundation Model (AFFM)

Given multimodal entity inputs $(X_{\text{seq}}, \mathcal{G}_{\text{ego}}, X_{\text{tab}}, X_{\text{doc}})$, specialized encoders map into aligned latent space $\mathbf{z}_i(t) \in \mathbb{R}^d$:
$$\mathbf{z}_i(t) = \text{Fusion}\!\left(E_{\text{temp}}(X_{\text{seq}}), E_{\text{graph}}(\mathcal{G}_{\text{ego}}), E_{\text{tab}}(X_{\text{tab}}), E_{\text{doc}}(X_{\text{doc}})\right)$$
Trained in two stages: (1) self-supervised temporal next-event / masked-feature / contrastive neighborhood objectives $\mathcal{L}_{\text{SSL}}$, followed by (2) multi-task supervised fine-tuning with task-specific prediction heads $g_k(\mathbf{z}_i(t))$:
$$\mathcal{L}_{\text{AFFM}} = \mathcal{L}_{\text{SSL}} + \sum_{k \in \mathcal{T}} w_k \mathcal{L}_k(g_k(\mathbf{z}_i(t)), y_k) + \lambda_{\text{cal}} \mathcal{L}_{\text{uncertainty}}$$
Negative transfer between task $a$ and task $b$ is explicitly tracked via $\Delta_{a \leftarrow b} = M_a(\text{joint}_{a,b}) - M_a(\text{single}_a)$.

---

## Engine 12 — Financial Simulation & Experimentation Laboratory

Define discrete-time stochastic agent-based economy $(\mathcal{A}, \mathcal{W}_t, \mathcal{P})$ with agent sets $\mathcal{A} = \mathcal{A}_{\text{cust}} \cup \mathcal{A}_{\text{firm}} \cup \mathcal{A}_{\text{bank}} \cup \mathcal{A}_{\text{merch}} \cup \mathcal{A}_{\text{adv}} \cup \mathcal{A}_{\text{inv}}$. World state transitions:
$$\mathcal{W}_{t+1} \sim \mathcal{P}\!\left(\cdot \mid \mathcal{W}_t, \{a_{i,t}\}_{i \in \mathcal{A}}, \mathbf{S}_t, \omega_t\right)$$
with deterministic PRNG seed control $\omega_t$ enabling exact paired counterfactual replays ($\text{do}(\mathbf{S}_t = \mathbf{s}^*)$ or $\text{do}(\pi_{\text{inv}} = \pi^*)$) against known structural ground truth.

# Event-Driven Backtester for Quantitative Strategies
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An event-driven backtesting framework in Python for developing and testing quantitative trading strategies. The system is designed to be adaptive, with a core engine that adjusts its behavior based on changing market conditions.

---

### Core Components

-   **Multi-Factor Model:** Generates trading signals using a combination of four factors: `Reversal`, `Liquidity`, `Momentum`, and `Price`. The logic for each factor is adjusted based on the current market state (e.g., Bull, Bear, Crisis).

-   **Bayesian Learning Module:** Includes a module that attempts to predict the Expected Value (EV) of signals by learning from the outcomes of past trades.

-   **Risk Management:**
    -   **Market State Detection:** Uses statistical models like GARCH to classify the market into different states.
    -   **Dynamic Exposure:** Smoothly adjusts the total portfolio investment level based on how much the current market deviates from historical patterns.

-   **Walk-Forward Optimization (WFO):** Provides a framework to test and optimize the strategy's key parameters on out-of-sample data, aiming to ensure its robustness.

-   **Performance & Diagnostics:**
    -   **Parallel Processing:** Uses multiple CPU cores to speed up the calculation of alpha factors.
    -   **Data Caching:** Saves the results of time-consuming calculations to make subsequent runs faster.
    -   **Analysis Tools:** Generates performance reports, visualizations, and a detailed log of all trades (`ml_training_data.csv`) for further analysis.

---

### Technologies Used

Python | Pandas | NumPy | Statsmodels | Plotly | scikit-optimize | yfinance

---

### How to Run

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/your-repo-name.git
    cd your-repo-name
    ```

2.  **Set up the environment and install dependencies:**
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    ```

3.  **Configure API Key (Optional):**
    To fetch macroeconomic data from FRED, create a `.env` file with your API key:
    ```bash
    echo "FRED_API_KEY=your_api_key_here" > .env
    ```

4.  **Run the backtest:**
    ```bash
    python main.py
    ```

### Outputs

The generated files depend on the run mode set in `strategy_config.py`.

| Run Mode          | Output Files                      | Description                                                 |
| :---------------- | :-------------------------------- | :---------------------------------------------------------- |
| **Single Backtest** | `detailed_backtest_analysis.html` | An interactive dashboard of the backtest performance.       |
|                   | `equity_curve.png`                | A static plot of the strategy's equity curve.               |
| **WFO Run**       | `wfo_results_...csv`              | A summary of optimized parameters from each WFO fold.       |
|                   | `trade_details_wfo_run.csv`       | A complete list of trades from all out-of-sample periods.   |
| **All Runs**      | `ml_training_data.csv`            | A detailed log of all trade outcomes for analysis.          |

---

### Key Findings & Future Research Directions

This project serves as an active research platform for designing and testing adaptive trading systems. A series of controlled experiments were conducted to analyze the system's core components, leading to several key findings.

#### 1. Overall Strategy Performance

![Strategy Performance vs. SPY Benchmark](./docs/images/equity_curve.png)
*<p align="center">Figure 1: Comparison of the final strategy's equity curve against the SPY benchmark over the full backtest period. The system demonstrates a distinct risk-return profile, particularly during periods of high market stress like the 2008 and 2020 crises.</p>*

<br>

#### 2. Signal Quality Analysis: A 2x2 Experiment

To understand the source of predictive power, we conducted a 2x2 experiment analyzing the quality of alpha signals under different model configurations. The quality is measured by the Spearman rank correlation between the signal scores and subsequent returns.

<table align="center">
  <tr>
    <td align="center" width="50%"></td>
    <td align="center" width="50%"></td>
  </tr>
  <tr>
    <td align="center"><b>Figure 2a: Weak Prior, Learning Disabled</b></td>
    <td align="center"><b>Figure 2b: Weak Prior, Learning Enabled</b></td>
  </tr>
  <tr>
    <td><img src="docs/images/weakprior_factor_diagnose_without_ev.png" alt="Weak Prior, EV Off" width="95%"></td>
    <td><img src="docs/images/weakprior_factor_diagnose_with_ev.png" alt="Weak Prior, EV On" width="95%"></td>
  </tr>
  <tr>
    <td align="center"><b>Figure 2c: Base Prior, Learning Disabled</b></td>
    <td align="center"><b>Figure 2d: Base Prior, Learning Enabled</b></td>
  </tr>
  <tr>
    <td><img src="docs/images/baseprior_factor_diagnose_without_ev.png" alt="Base Prior, EV Off" width="95%"></td>
    <td><img src="docs/images/baseprior_factor_diagnose_with_ev.png" alt="Base Prior, EV On" width="95%"></td>
  </tr>
</table>

*<p align="center"><i><b>Figure 2</b>: Diagnostic plots showing the correlation between signal scores and returns. Each quadrant represents a different experimental setup.</i></p>*

#### 3. Interpretation of Experimental Results

The 2x2 experiment reveals several objective patterns:

1.  **Baseline Signal Power (Fig. 2a & 2c):** With the learning engine disabled, the raw alpha signals from the factors exhibit a weak but statistically positive correlation with future returns (Spearman's ρ ≈ 0.06-0.09). This forms the baseline predictive power.

2.  **Impact of the Learning Engine (Comparing Left vs. Right):** Enabling the Bayesian learning engine (`EV On`) significantly amplifies the predictive power of the signals, especially for the `Price` and `Reversal` factors. This effect is most pronounced in the **Weak Prior** setting (Fig. 2b), where the correlation for these factors **jumps to > 0.20**. This indicates the learning algorithm itself is effective at processing and enhancing noisy signals.

3.  **Impact of Prior Knowledge (Comparing Top vs. Bottom):** The model initialized with a **Weak Prior** (Fig. 2b) produces significantly stronger final signals than the model initialized with a handcrafted **Expert Prior** (Fig. 2d). This suggests that in this non-stationary environment, allowing the model to learn from data with minimal initial bias is a more effective approach than relying on fixed, historical "expert knowledge."

4.  **The Execution Bottleneck:** A key finding is that while the best model configuration (Fig. 2b) produces high-quality predictive signals, the final portfolio-level performance improvement is only marginal. This points to a bottleneck in the current portfolio construction and execution logic, where the value of superior signals is not being fully translated into returns.

---

## Future Research Directions

Current experiments have highlighted a critical limitation in static strategies: **Concept Drift**. Financial markets are inherently non-stationary; a model optimized for one regime (e.g., the 2019 Bull market) often suffers from "catastrophic forgetting" or "loss of plasticity" when the regime shifts (e.g., the 2020 Crisis).

To address this, the project is pivoting towards a novel, hierarchical framework named **U-TAFS (Uncertainty-Triggered Active Feature Selection)**.

### 1. Active Adaptation via Epistemic Uncertainty (U-TAFS)
* **The Challenge:** Standard adaptive strategies rely on "lagging indicators" like rolling loss or error rates to trigger retraining. By the time the error spikes, the portfolio has already suffered.
* **Hypothesis:** **Epistemic Uncertainty** (model ignorance) is a *leading indicator* of regime shifts. A model "knows" it is becoming unreliable before it actually fails.
* **Proposed Method:**
    * **Hierarchical Architecture:** Deploy a **Gaussian Process (GP)** as a meta-observer to monitor the performance stream of the base Reinforcement Learning (PPO) agent.
    * **Uncertainty Trigger:** Instead of monitoring expected returns, track the GP's **predictive variance**. A spike in variance signifies that the current market dynamics have drifted outside the RL agent's "knowledge zone."
    * **Action:** Use this variance signal to actively trigger an on-demand retraining process, effectively solving the "when to retrain" problem with a Bayesian signal rather than a fixed heuristic.

### 2. High-Fidelity State Representation via Path Signatures
* **The Challenge:** Standard technical indicators (RSI, MACD) are "snapshots" that lose the rich, path-dependent information of price trajectories.
* **Hypothesis:** The geometric and algebraic structure of price paths contains superior predictive signals regarding market regimes.
* **Proposed Method:**
    * **Rough Path Theory:** Replace the current `AlphaEngine` with a feature extractor based on **Path Signatures**.
    * **Efficiency:** Leverage the **Shuffle Product** property (Chen's Identity) to enable efficient, incremental caching and computation of high-order signatures.
    * **Goal:** Provide the RL agent with a robust, coordinate-free representation of market history that captures non-linear interactions (e.g., the "area" between price and volume paths) missed by traditional factors.

### 3. Offline-Online Hybrid Architecture
* **The Challenge:** Advanced methods like GPs and Path Signatures are computationally expensive, creating latency bottlenecks in live execution.
* **Proposed Method:**
    * **Offline Pre-computation:** Implement an EOD (End-of-Day) pipeline to pre-calculate high-order signatures and fit macro-regime models during market downtime.
    * **Online Calibration:** During trading hours, the agent performs lightweight "calibration" steps, measuring the deviation between real-time low-order signatures and the pre-computed baseline.
    * **Impact:** This architecture allows for the deployment of "heavy" mathematical models in a low-latency production environment.
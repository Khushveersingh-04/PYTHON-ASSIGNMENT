# Market Sentiment vs Trader Performance Analysis

This project explores the relationship between trader performance (via Hyperliquid historical data) and the Bitcoin Fear and Greed Index. The goal is to uncover hidden patterns and deliver actionable insights for smarter trading strategies.

## Overview
By merging and aligning over **177,000 trades** from 32 highly active accounts against daily market sentiment data (Fear vs. Greed), the analysis discovers how market conditions uniquely affect risk-taking behavior, win-rates, and profitability. 

## Key Insights Uncovered
- **Win Rates over Sentiment**: The average win-rate during "Fear" days was significantly higher (41.6%) compared to "Greed" days (36.9%).
- **Profitability Asymmetry**: The median daily PnL across active traders was overwhelmingly higher under fearful conditions (~$81K) vs greedy conditions (~$20K).
- **Behavioral Changes**: Analyzed shifts in position sizes and long/short biases when adapting to market extremes.
- **Predictability**: A Random Forest model successfully predicted next-day profitability with a **ROC-AUC of 0.786** using simple daily aggregated metrics.

## Setup & Running the Code

1. Ensure the required Python dependencies are installed:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

2. The data required to run the analysis lives in the `data/` directory:
   - `historical_data.csv`
   - `fear_greed_index.csv`

3. Execute the analysis pipeline:
   ```bash
   python analysis.py
   ```

This will aggregate the data, train the predictive models, and locally store behavioral analytics charts out to the `/charts/` directory.

## Visualizations
The analysis produces 8 distinct visualizations highlighting data relationships, variable distribution, and prediction importance. Review the cleanly produced charts in the `charts/` folder after runtime.

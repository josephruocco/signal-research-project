# Signal Research Project: Milestone 2

This project uses Binance Public Data monthly spot klines from `data.binance.vision`.

## Run the analysis

```bash
MPLCONFIGDIR=/tmp/milestone2_mpl /Users/josephruocco/miniconda3/envs/qfgb/bin/python signal_research_milestone2.py
```

The analysis reads the hourly research files created during Milestone 1 and writes tables, figures, and `summary.json` to `output/milestone2_analysis`.

## Research design

- Training: February through August 2024
- Validation: September through December 2024
- Evaluation: January through November 2025
- Primary markets: BTCUSDT and ETHUSDT
- Decision frequency: hourly
- Trading cost: five basis points one way

The validation search compares momentum and reversal directions, two feature sets, four Ridge penalties, four entry quantiles, two exit gaps, three confirmation periods, and four minimum holding periods.

## Main finding

The selected reversal gate improves the net Sharpe ratio and drawdown relative to the original momentum benchmark. The 2025 result remains negative after trading costs. The target forecast keeps a positive out-of-sample correlation, while high turnover prevents economic profitability.

## Deliverables

- `output/milestone2/Ruocco_An_Stallone_Signal_Research_Milestone_2_Paper.docx`
- `output/milestone2/Ruocco_An_Stallone_Signal_Research_Milestone_2_Paper.pdf`
- `output/milestone2/Ruocco_An_Stallone_Signal_Research_Presentation.pptx`

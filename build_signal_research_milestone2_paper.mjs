import fs from "node:fs";
import path from "node:path";
import {
  AlignmentType,
  BorderStyle,
  Document,
  Footer,
  HeadingLevel,
  ImageRun,
  LevelFormat,
  Packer,
  PageNumber,
  Paragraph,
  Table,
  TableCell,
  TableLayoutType,
  TableRow,
  TextRun,
  WidthType,
  ShadingType,
  VerticalAlign,
} from "docx";

const root = process.cwd();
const analysis = path.join(root, "output", "milestone2_analysis");
const outDir = path.join(root, "output", "milestone2");
fs.mkdirSync(outDir, { recursive: true });

const summary = JSON.parse(fs.readFileSync(path.join(analysis, "summary.json"), "utf8"));
const comparison = readCsv(path.join(analysis, "strategy_comparison.csv"));
const costs = readCsv(path.join(analysis, "cost_sensitivity.csv"));
const monthly = readCsv(path.join(analysis, "monthly_returns.csv"));

function readCsv(filename) {
  const lines = fs.readFileSync(filename, "utf8").trim().split(/\r?\n/);
  const headers = lines.shift().split(",");
  return lines.map((line) => {
    const values = line.split(",");
    return Object.fromEntries(headers.map((header, i) => [header, values[i]]));
  });
}

function pct(value, digits = 1) {
  return `${(100 * Number(value)).toFixed(digits)}%`;
}

function num(value, digits = 2) {
  return Number(value).toFixed(digits);
}

function text(content, options = {}) {
  return new TextRun({ text: content, font: "Arial", size: 22, color: "000000", ...options });
}

function para(content, options = {}) {
  const children = Array.isArray(content) ? content : [text(content)];
  return new Paragraph({
    children,
    spacing: { after: 140, line: 300 },
    ...options,
  });
}

function heading(content, level = HeadingLevel.HEADING_1) {
  return new Paragraph({
    heading: level,
    children: [text(content, { bold: true, size: level === HeadingLevel.HEADING_1 ? 26 : 23 })],
    spacing: { before: level === HeadingLevel.HEADING_1 ? 260 : 180, after: 100 },
    keepNext: true,
  });
}

function bullet(content) {
  return new Paragraph({
    children: [text(content)],
    numbering: { reference: "research-bullets", level: 0 },
    spacing: { after: 80, line: 280 },
  });
}

function image(filename, width, height, caption) {
  return [
    new Paragraph({
      children: [new ImageRun({ data: fs.readFileSync(path.join(analysis, filename)), transformation: { width, height }, type: "png" })],
      alignment: AlignmentType.CENTER,
      spacing: { before: 120, after: 60 },
    }),
    new Paragraph({
      children: [text(caption, { italics: true, size: 19, color: "444444" })],
      alignment: AlignmentType.CENTER,
      spacing: { after: 160 },
      keepNext: false,
    }),
  ];
}

function table(headers, rows, widths) {
  const tableWidth = 10440;
  const columnWidths = widths.map((value) => Math.round((tableWidth * value) / 100));
  columnWidths[columnWidths.length - 1] += tableWidth - columnWidths.reduce((sum, value) => sum + value, 0);
  const border = { style: BorderStyle.SINGLE, size: 3, color: "B7C3D0" };
  const makeCell = (value, index, header = false) => new TableCell({
    width: { size: columnWidths[index], type: WidthType.DXA },
    verticalAlign: VerticalAlign.CENTER,
    borders: { top: border, bottom: border, left: border, right: border },
    shading: { fill: header ? "D9E2F3" : "FFFFFF", type: ShadingType.CLEAR },
    margins: { top: 90, bottom: 90, left: 100, right: 100 },
    children: [new Paragraph({ children: [text(String(value), { bold: header, size: 19 })], spacing: { after: 0 } })],
  });
  return new Table({
    rows: [
      new TableRow({ children: headers.map((value, i) => makeCell(value, i, true)), tableHeader: true }),
      ...rows.map((row) => new TableRow({ children: row.map((value, i) => makeCell(value, i)) })),
    ],
    width: { size: tableWidth, type: WidthType.DXA },
    layout: TableLayoutType.FIXED,
    columnWidths,
  });
}

const selected = summary.selected_rule;
const result = summary.evaluation;
const ci = summary.bootstrap_95_percent_intervals;
const m2Row = comparison.find((row) => row.strategy === "Milestone 2 selected rule");

const children = [
  new Paragraph({
    children: [text("Signal Research Project: Milestone 2", { bold: true, size: 38 })],
    spacing: { after: 120 },
  }),
  para("Joseph Ruocco, Yuyang An, and Daniel Stallone", { spacing: { after: 30 }, children: [text("Joseph Ruocco, Yuyang An, and Daniel Stallone", { size: 23 })] }),
  para("Fall 2026 Blockchain, Cryptocurrency, and Algorithmic Trading (QFGB-890T-001)", { spacing: { after: 260 }, children: [text("Fall 2026 Blockchain, Cryptocurrency, and Algorithmic Trading (QFGB-890T-001)", { size: 21 })] }),

  heading("Abstract"),
  para(`This study tests whether a forecast of short-horizon return dependence can improve a BTC-ETH trading rule. Minute-level spot data come from Binance Public Data. The forecast uses eight price, volatility, cross-asset, volume, and order-flow features. Milestone 2 expands the trading layer through a validation search over signal direction, entry and exit thresholds, confirmation time, and minimum holding time. The selected rule improved the 2025 net Sharpe ratio from ${num(summary.benchmarks.always_on_momentum.sharpe)} for always-on momentum to ${num(result.sharpe)}. Its total net return was ${pct(result.total_return)} with a ${pct(result.max_drawdown)} maximum drawdown. The forecast retained a positive ${num(result.prediction_correlation, 3)} correlation with the future variance-ratio target. Trading performance remained negative, so the evidence supports further signal research rather than live use.`),

  heading("1. Research question"),
  para("The project asks whether observable market conditions help identify periods when a simple BTC-ETH directional rule has better net performance. The prediction target is the logarithm of the 15-minute variance ratio measured over the next 24 hours. A higher target represents stronger return dependence. The trading layer uses the predicted target as a regime gate around a 24-hour directional signal."),
  para("Milestone 1 established that the multivariate forecast carried more target information than the best standalone feature. Its trading rule still produced a negative out-of-sample return. Milestone 2 therefore treats the rule around the forecast as the main research object."),

  heading("2. Public Binance data"),
  para("The analysis uses monthly spot kline archives from data.binance.vision. BTCUSDT and ETHUSDT one-minute bars provide price, quote volume, and taker-buy quote volume. Five-minute BTCUSDT, ETHUSDT, SOLUSDT, DOGEUSDT, and XRPUSDT bars support the cross-market correlation feature. Hourly decision records are built from these public files. Milestone 1 used the course Binance archive, which includes order-book depth. The public files do not, so taker-buy share replaces the book-imbalance feature. The always-on momentum and Milestone 1 results in Section 5 are recomputed on these files and therefore differ from the values reported in Milestone 1."),
  table(
    ["Stage", "Dates", "Purpose"],
    [
      ["Training", "Feb 1 to Aug 31, 2024", "Fit Ridge forecasts"],
      ["Validation", "Sep 1 to Dec 31, 2024", "Select the trading rule"],
      ["Evaluation", "Jan 2 to Nov 28, 2025", "Measure out-of-sample performance"],
    ],
    [23, 35, 42],
  ),
  para("All timestamps use UTC. The evaluation window remains untouched during parameter selection. The public archive and the local script identify each file by symbol, interval, year, and month, which makes the sample reproducible."),

  heading("3. Target and feature set"),
  para("Let rₜ be the one-minute log return. For a 15-minute block, the variance ratio is VR(15) = Var(Σᵢ₌₁¹⁵ rₜ₊ᵢ) / [15 Var(rₜ)]. The model target is log VR(15) over the next 24 hours. The log transform keeps the target centered near zero and treats proportional changes on a common scale."),
  para("The forecast includes the lagged log variance ratio, one-minute autocorrelation, 24-hour realized volatility, trend strength, normalized MACD, average cross-market correlation, relative quote volume, and taker-buy share. Each feature is available before the hourly decision time."),
  ...image("../milestone1_analysis/feature_target_correlations.png", 610, 218, "Figure 1. Feature correlations with future variance-ratio targets in the 2024 research sample."),

  heading("4. Milestone 2 method"),
  para("A Ridge regression maps standardized features to the future log variance ratio. Separate models are estimated for BTCUSDT and ETHUSDT. The validation search compares the five-feature price-regime block with the full eight-feature model. Ridge penalties of 0.01, 0.1, 1, and 10 are considered."),
  para("The trading search varies the entry quantile from 0.50 to 0.80, places the exit quantile 0.10 or 0.20 below entry, requires one to four confirming hours, and allows minimum holds from zero to 24 hours. Both momentum and reversal directions are evaluated. Every candidate includes a five-basis-point one-way cost. The candidate with the highest 2024 validation Sharpe ratio is then refit on the full 2024 development sample."),
  para(`The selected specification uses the ${selected.feature_set} feature set, Ridge alpha ${selected.alpha}, a ${selected.direction} direction, entry at the ${Number(selected.entry_quantile).toFixed(2)} forecast quantile, exit at ${Number(selected.exit_quantile).toFixed(2)}, ${selected.confirmation_hours} confirming hour, and a ${selected.minimum_hold_hours}-hour minimum hold.`),
  ...image("validation_top_rules.png", 590, 440, "Figure 2. Highest-ranking rule specifications in the 2024 validation period."),

  heading("5. Out-of-sample results"),
  table(
    ["Strategy", "Net Sharpe", "Total return", "Maximum drawdown"],
    comparison.map((row) => [row.strategy, num(row.sharpe), pct(row.total_return), pct(row.max_drawdown)]),
    [37, 20, 21, 22],
  ),
  para(`The Milestone 2 rule produced a ${num(result.sharpe)} net Sharpe ratio, ${pct(result.total_return)} total return, and ${pct(result.max_drawdown)} maximum drawdown. It was active during ${pct(result.active_fraction)} of the hourly evaluation records. The annualized turnover estimate was ${num(result.annualized_turnover, 0)} times capital because directional changes and regime entries both create turnover.`),
  para(`The target forecast correlation averaged ${num(result.prediction_correlation, 3)} across BTC and ETH. BTC reached ${num(summary.prediction_correlations.BTCUSDT, 3)}, while ETH reached ${num(summary.prediction_correlations.ETHUSDT, 3)}. The forecasting relationship therefore survived the time split more clearly than the net trading performance.`),
  ...image("oos_equity_comparison.png", 620, 284, "Figure 3. Cumulative 2025 net returns for the benchmark, Milestone 1, and Milestone 2 rules."),
  ...image("monthly_returns.png", 620, 284, "Figure 4. Monthly net returns during the 2025 evaluation period."),

  heading("6. Trading-cost sensitivity"),
  para("The rule remains turnover-intensive. Cost sensitivity is measured without reselecting the parameters. This preserves the same positions while varying the one-way cost assumption."),
  table(
    ["Cost", "Net Sharpe", "Total return", "Maximum drawdown"],
    costs.filter((row) => [0, 5, 10, 15].includes(Number(row.cost_bps))).map((row) => [`${Number(row.cost_bps).toFixed(1)} bps`, num(row.sharpe), pct(row.total_return), pct(row.max_drawdown)]),
    [22, 25, 25, 28],
  ),
  ...image("cost_sensitivity.png", 620, 230, "Figure 5. Net performance under alternative one-way trading costs."),

  heading("7. Statistical uncertainty"),
  para(`A daily block bootstrap with 3,000 resamples gives a 95% interval of ${pct(ci.total_return[0])} to ${pct(ci.total_return[1])} for total return. The corresponding Sharpe interval is ${num(ci.sharpe[0])} to ${num(ci.sharpe[1])}. The interval spans profitable and unprofitable outcomes, while its center remains below zero. The sample does not establish a reliable positive trading edge.`),

  heading("8. Interpretation"),
  para("The experiment separates forecasting quality from strategy quality. The variance-ratio model predicts the target with positive out-of-sample correlation. A direction rule based on the sign of a 24-hour return does not convert that forecast into positive net returns. The selected reversal rule reduces loss and drawdown relative to the original benchmark, which shows that the forecast contains information about when the directional rule behaves differently."),
  para("The parameter search also reveals instability. The best validation Sharpe was modest, and the selected rule weakened in 2025. Turnover grew after refitting. These results point to a regime relationship whose economic sign and persistence change across time."),

  heading("9. Limitations and next research step"),
  bullet("The evaluation covers one market cycle from January through November 2025."),
  bullet("The current rule turns a continuous regime forecast into a binary gate."),
  bullet("Spot-bar data omit funding, spreads, order-book depth, and execution latency."),
  bullet("The BTC and ETH legs receive equal capital regardless of forecast uncertainty or volatility."),
  para("The next experiment should extend the public Binance history and use rolling walk-forward estimation. Position size can vary with forecast strength under a turnover cap. A strategy should advance only if its return remains positive under ten basis points of one-way cost and across multiple nonoverlapping evaluation windows."),

  heading("10. Reproducibility"),
  para("The project code downloads Binance monthly spot archives, parses the kline files, creates hourly features, performs the 2024 parameter search, evaluates the selected rule in 2025, and exports every table and figure used here. The analysis seed is fixed at 890 for the bootstrap. The script signal_research_milestone2.py regenerates the Milestone 2 result from the cached public files."),

  heading("References"),
  para("Binance. Binance Public Data. https://data.binance.vision/"),
  para("Hoerl, A. E., and Kennard, R. W. 1970. Ridge Regression: Biased Estimation for Nonorthogonal Problems. Technometrics 12(1): 55–67."),
  para("Lo, A. W., and MacKinlay, A. C. 1988. Stock Market Prices Do Not Follow Random Walks: Evidence from a Simple Specification Test. Review of Financial Studies 1(1): 41–66."),
];

const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 22, color: "000000" }, paragraph: { spacing: { line: 300 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Arial", size: 26, bold: true, color: "000000" }, paragraph: { spacing: { before: 260, after: 100 }, keepNext: true } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Arial", size: 23, bold: true, color: "000000" }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true } },
    ],
  },
  numbering: {
    config: [{ reference: "research-bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 180 } } } }] }],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 900, right: 900, bottom: 820, left: 900 },
      },
    },
    footers: { default: new Footer({ children: [new Paragraph({ children: [text("Signal Research Project | ", { size: 18, color: "666666" }), new TextRun({ children: [PageNumber.CURRENT], font: "Arial", size: 18, color: "666666" })], alignment: AlignmentType.RIGHT })] }) },
    children,
  }],
});

const filename = path.join(outDir, "Ruocco_An_Stallone_Signal_Research_Milestone_2_Paper.docx");
fs.writeFileSync(filename, await Packer.toBuffer(doc));
console.log(filename);

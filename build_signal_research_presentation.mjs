import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = process.cwd();
const analysisDir = path.join(workspaceDir, "output", "milestone2_analysis");
const outputDir = path.join(workspaceDir, "output", "milestone2");
const buildDir = path.join(workspaceDir, "tmp", "milestone2_deck_build");
const skillDir = "/Users/josephruocco/.codex/plugins/cache/openai-primary-runtime/presentations/26.1117.11355/skills/presentations";
const runtimePython = "/Users/josephruocco/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3";
await fs.mkdir(outputDir, { recursive: true });
await fs.mkdir(buildDir, { recursive: true });

const { finalizePresentation, applyPresentationChartFont } = await import(pathToFileURL(
  path.join(skillDir, "container_tools", "artifact_tool_utils.mjs"),
).href);

const summary = JSON.parse(await fs.readFile(path.join(analysisDir, "summary.json"), "utf8"));
const comparison = await readCsv(path.join(analysisDir, "strategy_comparison.csv"));
const costs = await readCsv(path.join(analysisDir, "cost_sensitivity.csv"));
const monthly = await readCsv(path.join(analysisDir, "monthly_returns.csv"));
const validationAll = await readCsv(path.join(analysisDir, "validation_parameter_sweep.csv"));
const seenValidationRules = new Set();
const validation = validationAll.filter((row) => {
  const key = [row.feature_set, row.entry_quantile, row.exit_quantile, row.confirmation_hours, row.minimum_hold_hours, row.direction].join("|");
  if (seenValidationRules.has(key)) return false;
  seenValidationRules.add(key);
  return true;
}).slice(0, 10);

async function readCsv(filename) {
  const lines = (await fs.readFile(filename, "utf8")).trim().split(/\r?\n/);
  const headers = lines.shift().split(",");
  return lines.map((line) => {
    const values = line.split(",");
    return Object.fromEntries(headers.map((header, i) => [header || "date", values[i]]));
  });
}

const W = 1280;
const H = 720;
const NAVY = "#17365D";
const BLUE = "#4472C4";
const RED = "#C0504D";
const GREEN = "#548235";
const GRAY = "#667085";
const LIGHT = "#F4F6F8";
const BORDER = "#D9E0E7";
const BLACK = "#111111";

const presentation = Presentation.create({ slideSize: { width: W, height: H } });

function addText(slide, value, left, top, width, height, style = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position: { left, top, width, height },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  shape.text = value;
  shape.text.style = {
    fontFamily: "Arial",
    fontSize: "20pt",
    color: BLACK,
    verticalAlignment: "middle",
    ...style,
  };
  return shape;
}

function addTitle(slide, title, number) {
  addText(slide, title, 66, 42, 1080, 56, { fontSize: "30pt", bold: true, color: BLACK });
  addText(slide, String(number).padStart(2, "0"), 1170, 46, 48, 30, { fontSize: "12pt", bold: true, color: GRAY, textAlign: "right" });
}

function addSource(slide, textValue) {
  addText(slide, textValue, 66, 680, 1148, 20, { fontSize: "9pt", color: "#707780" });
}

function addPanel(slide, left, top, width, height, fill = "#FFFFFF") {
  return slide.shapes.add({
    geometry: "roundRect",
    position: { left, top, width, height },
    fill,
    line: { style: "solid", fill: BORDER, width: 1 },
    borderRadius: "rounded-lg",
  });
}

function addKpi(slide, value, label, left, top, color = NAVY) {
  addPanel(slide, left, top, 240, 126, "#FFFFFF");
  addText(slide, value, left + 18, top + 15, 204, 60, { fontSize: "34pt", bold: true, color, textAlign: "center" });
  addText(slide, label, left + 18, top + 76, 204, 34, { fontSize: "12pt", color: GRAY, textAlign: "center" });
}

function addBullet(slide, value, left, top, width, accent = BLUE) {
  slide.shapes.add({ geometry: "ellipse", position: { left, top: top + 9, width: 10, height: 10 }, fill: accent, line: { style: "solid", fill: accent, width: 0 } });
  addText(slide, value, left + 22, top, width - 22, 54, { fontSize: "18pt", color: BLACK, verticalAlignment: "top" });
}

function finishSlide(slide, notes) {
  slide.speakerNotes.text = notes;
}

// 1. Cover
{
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  slide.shapes.add({ geometry: "rect", position: { left: 0, top: 0, width: 24, height: H }, fill: NAVY, line: { style: "solid", fill: NAVY, width: 0 } });
  addText(slide, "SIGNAL RESEARCH PROJECT", 88, 105, 460, 30, { fontSize: "13pt", bold: true, color: BLUE, letterSpacing: 1.5 });
  addText(slide, "Milestone 2", 88, 166, 720, 78, { fontSize: "48pt", bold: true });
  addText(slide, "A public Binance study of return-dependence forecasts and BTC-ETH trading rules", 88, 260, 760, 110, { fontSize: "23pt", color: GRAY, verticalAlignment: "top" });
  addText(slide, "Joseph Ruocco, Yuyang An, and Daniel Stallone", 88, 500, 680, 34, { fontSize: "17pt", bold: true });
  addText(slide, "Fall 2026 | Blockchain, Cryptocurrency, and Algorithmic Trading", 88, 542, 760, 34, { fontSize: "15pt", color: GRAY });
  addPanel(slide, 900, 150, 250, 250, "#F0F4FA");
  addText(slide, "BTC", 925, 183, 200, 80, { fontSize: "42pt", bold: true, color: NAVY, textAlign: "center" });
  addText(slide, "+", 925, 258, 200, 48, { fontSize: "30pt", color: BLUE, textAlign: "center" });
  addText(slide, "ETH", 925, 312, 200, 70, { fontSize: "42pt", bold: true, color: NAVY, textAlign: "center" });
  finishSlide(slide, "Data source: Binance Public Data monthly spot klines, https://data.binance.vision/");
}

// 2. Question and result
{
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  addTitle(slide, "The forecast survived; the trading edge did not", 2);
  addText(slide, "Can a forecast of short-horizon return dependence identify better periods for a BTC-ETH directional rule?", 68, 122, 1120, 75, { fontSize: "23pt", bold: true, color: NAVY });
  addKpi(slide, "0.092", "2025 target correlation", 95, 245, BLUE);
  addKpi(slide, "−1.32", "2025 net Sharpe", 365, 245, RED);
  addKpi(slide, "−35.1%", "2025 net return", 635, 245, RED);
  addKpi(slide, "−41.1%", "maximum drawdown", 905, 245, RED);
  addText(slide, "The rule reduced the original loss and drawdown. It still failed the deployment test after five-basis-point costs.", 130, 435, 1020, 82, { fontSize: "22pt", bold: true, textAlign: "center" });
  addSource(slide, "Source: Milestone 2 analysis generated from Binance Public Data.");
  finishSlide(slide, "The forecast correlation is positive out of sample. The economic result remains negative after transaction costs.");
}

// 3. Data and split
{
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  addTitle(slide, "Public Binance data and a fixed time split", 3);
  const blocks = [
    ["TRAIN", "Feb–Aug 2024", "Fit separate BTC and ETH Ridge models", 75, "#E9F0FA"],
    ["VALIDATE", "Sep–Dec 2024", "Select direction, thresholds, confirmation, and hold", 430, "#EEF4E8"],
    ["EVALUATE", "Jan–Nov 2025", "Freeze the rule and measure net performance", 785, "#FAECEA"],
  ];
  for (const [label, dates, body, left, fill] of blocks) {
    addPanel(slide, left, 180, 310, 245, fill);
    addText(slide, label, left + 22, 202, 266, 30, { fontSize: "12pt", bold: true, color: NAVY });
    addText(slide, dates, left + 22, 246, 266, 48, { fontSize: "24pt", bold: true });
    addText(slide, body, left + 22, 316, 266, 78, { fontSize: "16pt", color: GRAY, verticalAlignment: "top" });
  }
  addBullet(slide, "BTCUSDT and ETHUSDT one-minute spot bars drive the target and primary features.", 92, 485, 1050);
  addBullet(slide, "Five-symbol five-minute bars supply the cross-market correlation feature.", 92, 548, 1050);
  addSource(slide, "Source: https://data.binance.vision/data/spot/monthly/klines/");
  finishSlide(slide, "Every input file is a public Binance monthly spot archive.");
}

// 4. Target and features
{
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  addTitle(slide, "Forecast future return dependence, then gate a direction rule", 4);
  addPanel(slide, 74, 135, 420, 215, "#F7F8FA");
  addText(slide, "Target", 96, 155, 120, 28, { fontSize: "13pt", bold: true, color: BLUE });
  addText(slide, "log VR(15) over the next 24 hours", 96, 197, 360, 76, { fontSize: "26pt", bold: true, color: NAVY });
  addText(slide, "VR(15) compares 15-minute return variance with scaled one-minute variance.", 96, 291, 360, 40, { fontSize: "12pt", color: GRAY });
  addPanel(slide, 535, 135, 670, 405, "#FFFFFF");
  addText(slide, "Eight features available before each hourly decision", 562, 157, 610, 40, { fontSize: "20pt", bold: true });
  const features = [
    "Lagged log VR", "1m autocorrelation", "24h realized volatility", "Trend strength",
    "Normalized MACD", "Market correlation", "Relative quote volume", "Taker-buy share",
  ];
  features.forEach((feature, i) => {
    const col = i % 2;
    const row = Math.floor(i / 2);
    addPanel(slide, 562 + col * 305, 220 + row * 70, 280, 50, row % 2 === 0 ? "#F1F5FA" : "#F8FAFC");
    addText(slide, feature, 578 + col * 305, 226 + row * 70, 250, 36, { fontSize: "15pt", bold: true, color: NAVY });
  });
  addBullet(slide, "A Ridge forecast is estimated separately for BTC and ETH.", 90, 585, 1040);
  addSource(slide, "Method: Hoerl and Kennard (1970); variance-ratio target follows Lo and MacKinlay (1988).");
  finishSlide(slide, "Ridge controls collinearity among the eight standardized features.");
}

// 5. Milestone progression
{
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  addTitle(slide, "Milestone 2 changes the rule around the forecast", 5);
  addPanel(slide, 80, 145, 500, 390, "#F7F8FA");
  addText(slide, "Milestone 1", 110, 172, 220, 42, { fontSize: "24pt", bold: true, color: NAVY });
  addBullet(slide, "Eight-feature forecast", 110, 240, 420);
  addBullet(slide, "Momentum direction", 110, 304, 420);
  addBullet(slide, "Single entry threshold", 110, 368, 420);
  addBullet(slide, "Two-hour confirmation", 110, 432, 420);
  addPanel(slide, 700, 145, 500, 390, "#EEF4E8");
  addText(slide, "Milestone 2", 730, 172, 220, 42, { fontSize: "24pt", bold: true, color: GREEN });
  addBullet(slide, "Momentum and reversal directions", 730, 235, 420, GREEN);
  addBullet(slide, "Entry and exit hysteresis", 730, 299, 420, GREEN);
  addBullet(slide, "One- to four-hour confirmation", 730, 363, 420, GREEN);
  addBullet(slide, "Zero- to 24-hour minimum hold", 730, 427, 420, GREEN);
  addText(slide, "1,536 validation candidates across two feature sets", 340, 575, 600, 44, { fontSize: "20pt", bold: true, textAlign: "center", color: NAVY });
  addSource(slide, "Source: Milestone 2 validation_parameter_sweep.csv.");
  finishSlide(slide, "The second milestone expands the decision rule while preserving the same forecasting target.");
}

// 6. Validation search chart
{
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  addTitle(slide, "Validation selected a reversal gate", 6);
  const categories = validation.slice(0, 8).map((row, index) => `#${index + 1} ${row.direction.slice(0, 3)} q${Number(row.entry_quantile).toFixed(1)}/${Number(row.exit_quantile).toFixed(1)} c${row.confirmation_hours} h${row.minimum_hold_hours}`);
  const chart = slide.charts.add("bar", {
    position: { left: 70, top: 135, width: 760, height: 470 },
    categories,
    series: [{ name: "Validation Sharpe", values: validation.slice(0, 8).map((row) => Number(Number(row.sharpe).toFixed(3))), fill: RED }],
    barOptions: { direction: "bar", grouping: "clustered", gapWidth: 45 },
    hasLegend: false,
    xAxis: { majorGridlines: { style: "solid", fill: "#E3E7EB", width: 1 }, textStyle: { fontSize: 11, fill: GRAY } },
    yAxis: { title: { text: "2024 net Sharpe" }, textStyle: { fontSize: 10, fill: BLACK } },
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fontSize: 10, fill: BLACK, bold: true } },
  });
  applyPresentationChartFont(chart, { fontFamily: "Arial" });
  addPanel(slide, 875, 150, 320, 390, "#F7F8FA");
  addText(slide, "Selected rule", 900, 178, 270, 36, { fontSize: "20pt", bold: true, color: NAVY });
  addText(slide, "Full feature set\nRidge α = 10\nReversal direction\nEntry q = 0.70\nExit q = 0.60\nConfirmation = 1h\nMinimum hold = 0h", 900, 235, 270, 255, { fontSize: "17pt", color: BLACK, verticalAlignment: "top" });
  addSource(slide, "Source: 2024 validation parameter sweep; five-basis-point one-way cost.");
  finishSlide(slide, "The best validation Sharpe was 0.27, which is modest before the 2025 evaluation begins.");
}

// 7. Evaluation table
{
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  addTitle(slide, "The revised rule improved losses without reaching profitability", 7);
  const values = [
    ["Strategy", "Net Sharpe", "Total return", "Max drawdown"],
    ...comparison.map((row) => [row.strategy, Number(row.sharpe).toFixed(2), `${(100 * Number(row.total_return)).toFixed(1)}%`, `${(100 * Number(row.max_drawdown)).toFixed(1)}%`]),
  ];
  const tbl = slide.tables.add({ rows: values.length, columns: 4, left: 80, top: 155, width: 1120, height: 260, columnWidths: [420, 220, 230, 250], values });
  tbl.cells.block({ row: 0, column: 0, rowCount: 1, columnCount: 4 }).fill = "#D9E2F3";
  tbl.cells.block({ row: 0, column: 0, rowCount: 1, columnCount: 4 }).textStyle.bold = true;
  tbl.cells.block({ row: 0, column: 0, rowCount: values.length, columnCount: 4 }).textStyle.fontFamily = "Arial";
  tbl.cells.block({ row: 0, column: 0, rowCount: values.length, columnCount: 4 }).textStyle.fontSize = 18;
  tbl.cells.block({ row: 1, column: 0, rowCount: values.length - 1, columnCount: 4 }).borders = { style: "solid", fill: BORDER, width: 1 };
  addKpi(slide, "0.092", "forecast correlation", 145, 480, BLUE);
  addKpi(slide, "66.1%", "hours active", 520, 480, NAVY);
  addKpi(slide, "1,344×", "annualized turnover", 895, 480, RED);
  addSource(slide, "Always-on momentum and Milestone 1 rows are recomputed on public data and differ from the figures reported in Milestone 1.");
  finishSlide(slide, "The forecast remains informative. High turnover prevents the rule from producing a positive net return.");
}

// 8. Monthly returns
{
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  addTitle(slide, "Performance was unstable across months", 8);
  const categories = monthly.map((row) => new Date(row.open_time).toLocaleString("en-US", { month: "short", timeZone: "UTC" }));
  const chart = slide.charts.add("bar", {
    position: { left: 75, top: 135, width: 1120, height: 455 },
    categories,
    series: [
      { name: "Milestone 2", values: monthly.map((row) => Number((100 * Number(row["Milestone 2"])).toFixed(2))), fill: NAVY },
      { name: "Milestone 1", values: monthly.map((row) => Number((100 * Number(row["Milestone 1"])).toFixed(2))), fill: RED },
      { name: "Always-on", values: monthly.map((row) => Number((100 * Number(row["Always-on momentum"])).toFixed(2))), fill: "#A5A5A5" },
    ],
    barOptions: { direction: "column", grouping: "clustered", gapWidth: 55 },
    legend: { position: "bottom", overlay: false },
    yAxis: { title: { text: "Monthly net return (%)" }, majorGridlines: { style: "solid", fill: "#E3E7EB", width: 1 }, textStyle: { fontSize: 11, fill: GRAY } },
    xAxis: { tickLabelPosition: "low", textStyle: { fontSize: 11, fill: BLACK } },
  });
  applyPresentationChartFont(chart, { fontFamily: "Arial" });
  addSource(slide, "Source: monthly_returns.csv from the frozen 2025 evaluation.");
  finishSlide(slide, "Milestone 2 outperformed the benchmarks in several months while still ending the sample with a negative return.");
}

// 9. Cost sensitivity
{
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  addTitle(slide, "Transaction costs determine the economic conclusion", 9);
  const chart = slide.charts.add("line", {
    position: { left: 75, top: 150, width: 760, height: 420 },
    categories: costs.map((row) => `${Number(row.cost_bps).toFixed(1)}`),
    series: [{ name: "Total return", values: costs.map((row) => Number((100 * Number(row.total_return)).toFixed(2))), line: { style: "solid", fill: GREEN, width: 4 } }],
    hasLegend: false,
    yAxis: { title: { text: "2025 total return (%)" }, majorGridlines: { style: "solid", fill: "#E3E7EB", width: 1 }, textStyle: { fontSize: 11, fill: GRAY } },
    xAxis: { title: { text: "One-way cost (basis points)" }, tickLabelPosition: "low", textStyle: { fontSize: 11, fill: BLACK } },
    dataLabels: { showValue: true, position: "top", textStyle: { fontSize: 10, fill: BLACK } },
  });
  applyPresentationChartFont(chart, { fontFamily: "Arial" });
  addPanel(slide, 885, 165, 300, 350, "#F7F8FA");
  addText(slide, "Gross result", 910, 195, 250, 28, { fontSize: "13pt", bold: true, color: GRAY });
  addText(slide, "+19.4%", 910, 230, 250, 64, { fontSize: "38pt", bold: true, color: GREEN });
  addText(slide, "At 0 bps", 910, 291, 250, 30, { fontSize: "14pt", color: GRAY });
  addText(slide, "Five-basis-point result", 910, 355, 250, 28, { fontSize: "13pt", bold: true, color: GRAY });
  addText(slide, "−35.1%", 910, 390, 250, 64, { fontSize: "38pt", bold: true, color: RED });
  addText(slide, "The strategy trades too often.", 910, 462, 250, 35, { fontSize: "15pt", bold: true });
  addSource(slide, "Source: cost_sensitivity.csv; positions held fixed across cost assumptions.");
  finishSlide(slide, "At zero cost, the selected rule is profitable. The turnover burden removes that result under plausible costs.");
}

// 10. Uncertainty and limits
{
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  addTitle(slide, "Evidence does not establish a reliable positive edge", 10);
  addPanel(slide, 75, 145, 500, 235, "#F7F8FA");
  addText(slide, "Daily block bootstrap", 100, 170, 440, 35, { fontSize: "20pt", bold: true, color: NAVY });
  addText(slide, "95% total-return interval", 100, 230, 300, 28, { fontSize: "13pt", color: GRAY });
  addText(slide, "−66.3% to +19.6%", 100, 268, 430, 55, { fontSize: "31pt", bold: true });
  addText(slide, "95% Sharpe interval: −3.21 to +0.64", 100, 330, 430, 30, { fontSize: "15pt", color: GRAY });
  addText(slide, "Research limits", 660, 150, 440, 36, { fontSize: "22pt", bold: true, color: NAVY });
  addBullet(slide, "One 2025 evaluation window", 660, 210, 500, RED);
  addBullet(slide, "Binary gate around a continuous forecast", 660, 276, 500, RED);
  addBullet(slide, "Spot bars omit spread and depth", 660, 342, 500, RED);
  addBullet(slide, "Equal BTC and ETH capital", 660, 408, 500, RED);
  addText(slide, "The model predicts its statistical target. The current implementation cannot clear the economic test.", 130, 540, 1020, 64, { fontSize: "21pt", bold: true, textAlign: "center" });
  addSource(slide, "Source: 3,000 daily bootstrap resamples; seed 890.");
  finishSlide(slide, "The confidence intervals include positive outcomes, while the observed result and interval center remain negative.");
}

// 11. Conclusion
{
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  addTitle(slide, "Next research step: control turnover before adding complexity", 11);
  addPanel(slide, 95, 150, 1090, 330, "#F1F5FA");
  addText(slide, "Decision", 130, 185, 220, 35, { fontSize: "14pt", bold: true, color: BLUE });
  addText(slide, "Do not deploy the current rule.", 130, 232, 900, 56, { fontSize: "34pt", bold: true, color: NAVY });
  addBullet(slide, "Extend public Binance history and use rolling walk-forward estimation.", 135, 322, 940, GREEN);
  addBullet(slide, "Scale positions with forecast strength under an explicit turnover cap.", 135, 382, 940, GREEN);
  addText(slide, "Advance only after positive results at 10 bps across multiple evaluation windows.", 145, 540, 990, 52, { fontSize: "22pt", bold: true, textAlign: "center" });
  addSource(slide, "Project artifacts: signal_research_milestone2.py and the Milestone 2 research paper.");
  finishSlide(slide, "The next milestone should focus on economic efficiency, not a larger feature count.");
}

for (let i = 0; i < presentation.slides.items.length; i += 1) {
  const slide = presentation.slides.items[i];
  const png = await presentation.export({ slide, format: "png", scale: 1 });
  await fs.writeFile(path.join(buildDir, `slide-${String(i + 1).padStart(2, "0")}.png`), new Uint8Array(await png.arrayBuffer()));
}
const montage = await presentation.export({ format: "webp", montage: true });
await fs.writeFile(path.join(buildDir, "montage.webp"), new Uint8Array(await montage.arrayBuffer()));

const finalPath = path.join(outputDir, "Ruocco_An_Stallone_Signal_Research_Presentation.pptx");
const candidatePath = path.join(buildDir, "candidate.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);

const result = await finalizePresentation({
  explicitTotalSlideCount: 11,
  requiredNativeTableOwnerSlides: [7],
  requiredNativeChartOwnerSlides: [6, 8, 9],
  materializeLiteralChartWorkbooks: true,
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable: runtimePython,
  integrityValidatorPath: path.join(skillDir, "container_tools", "inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skillDir, "container_tools", "inspect_presentation_layout_geometry.py"),
  layoutArgs: [
    "--expected-slide-size-emu", "12192000,6858000",
    "--validate-bullet-geometry",
    "--validate-heading-fit",
    "--require-native-table-slide", "7",
  ],
  fontPolicy: { basis: "design", families: ["Arial"] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(buildDir, "presentation.validation.json"),
});

console.log(JSON.stringify(result, null, 2));
console.log(finalPath);

# 2026 Sports Analytics & ML Portfolio Project Guide

This guide organizes all major sports analytics, data engineering, machine learning, computer vision, and AI engineering projects by sport. It includes **verified 2026 free datasets**, **workarounds for broken/unavailable data sources**, and **practical tech stacks** ordered from easiest to most advanced.

---

## Part 1: Projects & Datasets Categorized by Sport

### 1. Cricket
Cricket offers massive ball-by-ball granularity and relatively low portfolio saturation for serious engineering projects (beyond basic IPL notebooks).

* **Project Ideas:**
  * **Zero-Server Browser OLAP Warehouse (Data Eng):** Build a DuckDB-Wasm + ZSTD Parquet star schema over 11.7M+ deliveries so users can run instant SQL queries in their browser.
  * **In-Game Valuation & Win Probability (ML/Quant):** Implement a backward-induction dynamic programming **WASP** (Winning and Score Predictor) model or ball-by-ball Expected Runs / EPA Impact Score.
  * **Pre-Game & Innings Predictor (MLOps):** Automated match/innings predictor with walk-forward validation.
  * **Constrained Optimization (OR):** Dream11 fantasy squad optimizer using Integer Linear Programming (`PuLP`) or IPL auction price regression.
  * **Evaluated Cricket MCP Server (AI Eng):** Wrap a DuckDB cricket warehouse in a typed Model Context Protocol (MCP) server with automated `pytest` evaluation harnesses (similar to [`cricket-mcp`](https://github.com/mavaali/cricket-mcp)).
* **Active Free Datasets (2026):**
  * **Cricsheet (JSON v1.3.0):** [cricsheet.org/matches](https://cricsheet.org/matches/) — 23,541+ matches (~11.7M+ deliveries) across Tests, ODIs, T20Is, IPL, BBL, PSL, WPL, and The Hundred (2001–present). Updated daily; ODC-By 1.0 license.
  * **Kaggle Ultimate Ball-by-Ball Dataset:** [Kaggle Link](https://www.kaggle.com/datasets/ariadaikalam/the-ultimate-ball-by-ball-cricket-dataset) — Combines Cricsheet with Cricinfo line, length, and wagon-wheel spatial data.
  * **`cricketdata` (R Package):** [GitHub](https://github.com/robjhyndman/cricketdata) — Includes 16,101+ rows of player metadata.
  * **CricketData.org (Live Scores):** [cricketdata.org](https://cricketdata.org/pricing/) — Free tier allows 100 API hits/day.
* **Unavailable Data, Traps & Alternatives:**
  * *Trap:* Cricsheet deprecated its YAML format—always use **JSON v1.3.0**.
  * *Missing Data:* Cricsheet withholds Afghanistan men's matches and APL (379 matches as of Oct 2026). **What to do:** Explicitly document this gap in your README and add missing-data warnings in your app/MCP server rather than silently returning zeros.
  * *Domain Bug Warning:* Never treat overs (e.g., `19.4`) as base-10 decimals, and separate wides/byes properly when calculating bowler economy vs. batter strike rate.

---

### 2. Soccer (Association Football)
Soccer has the richest open event-stream and computer vision ecosystems, though several legacy scraping tools broke in 2026.

* **Project Ideas:**
  * **Pre-Game Outcome & Calibration Pipeline (MLOps):** Time-weighted Dixon-Coles or Bivariate Poisson models blending goals and xG, benchmarked against bookmaker closing odds using Brier score and Ranked Probability Score (RPS).
  * **Spatial Action Valuation Engine (Quant/DS):** Convert event streams to SPADL format using `socceraction` to compute Expected Threat (`xT`) and `VAEP` (Valuing Actions by Estimating Probabilities).
  * **Broadcast Computer Vision to 2D Radar (CV/ML Eng):** Use `roboflow/sports` (32-keypoint YOLOv8-pose) + projective homography to map broadcast footage onto 2D tactical radars and Voronoi pitch-control maps.
  * **Constrained Squad Optimizer (OR):** Fantasy Premier League (FPL) multi-week transfer and chip optimizer using `PuLP` (Integer Linear Programming) vs. Genetic Algorithms.
  * **Passing Network Graphs (Graph/DS):** Directed weighted passing centrality networks using `NetworkX`.
* **Active Free Datasets (2026):**
  * **Hudl StatsBomb Open Data:** [github.com/hudl/open-data](https://github.com/hudl/open-data) — 3,000+ event and 360° matches (requires attribution & logo).
  * **SkillCorner Open Data:** [github.com/SkillCorner/opendata](https://github.com/SkillCorner/opendata) — 10 A-League matches with 10 fps broadcast tracking (2 with 29-joint 3D pose).
  * **`soccerdata` & `penaltyblog` (Python):** [soccerdata PyPI](https://pypi.org/project/soccerdata/) | [penaltyblog PyPI](https://pypi.org/project/penaltyblog/) — Clean wrappers for match results, odds (`football-data.co.uk` back to 1993), and Dixon-Coles modeling.
  * **Football-Charts CSV/Zenodo:** [football-charts.com](https://www.football-charts.com/csv-downloads) — 76,991 matches under CC BY 4.0.
  * **football-data.org API:** [API Docs](https://www.football-data.org/documentation/api) — Free tier (10 requests/min).
  * **Roboflow Sports CV:** [github.com/roboflow/sports](https://github.com/roboflow/sports) — Pitch calibration and CV utilities.
* **Unavailable Data, Traps & Alternatives:**
  * *Broken in 2026:* **FBref** lost its Opta license in Jan 2026 (halting live advanced-stat updates) and enforces strict 403/anti-bot blocks. **`worldfootballR`** is archived and unmaintained.
  * **What to do:** Replace FBref/worldfootballR with **StatsBomb Open Data** (for event-level modeling), **Understat** / **football-data.co.uk** (for odds and match results), and **SkillCorner** (for tracking).

---

### 3. Formula 1
F1 data behaves like industrial IoT sensor telemetry, making it one of the highest-signal, least-saturated domains for technical interviews.

* **Project Ideas:**
  * **Tire-Degradation & Monte Carlo Pit-Wall Simulator (Quant/OR):** Fit linear mixed-effects models (`statsmodels MixedLM`) to separate fuel burn, circuit fixed effects, and tire wear, then run vectorized Monte Carlo simulations for undercut/safety-car pit calls (inspired by [`Pranav1011/pitwall`](https://github.com/Pranav1011/pitwall)).
  * **Qualifying & Race Winner Predictor (MLOps):** XGBoost/LightGBM pipelines trained on FastF1 telemetry and historical standings.
  * **F1 Race-Engineer MCP Server (AI Eng):** Build a Claude/LLM MCP server wrapping FastF1/OpenF1 telemetry tools.
* **Active Free Datasets (2026):**
  * **FastF1 (Python 3.10+):** [github.com/theOehrly/Fast-F1](https://github.com/theOehrly/Fast-F1) — Timing and high-frequency car telemetry from 2018–present (MIT License).
  * **Jolpica-F1 API:** [Jolpica F1 API](https://www.buildstudio.com.ng/apis/jolpica-f1-api) — Historical results and standings from 1950–present (Apache-2.0; 4 req/s, 500 req/hr unauthenticated).
  * **OpenF1 API:** [openf1.org](https://openf1.org/) — 3.7 Hz telemetry, team radio, weather, and race control from 2023+ (CC BY-NC-SA).
* **Unavailable Data, Traps & Alternatives:**
  * *Deprecated:* The classic **Ergast API** shut down at the end of 2024. **Alternative:** Use **Jolpica-F1**, which is a drop-in replacement.
  * *Paywall/Throttling:* **OpenF1** live real-time data costs €9.90/mo, and **FastF1** throttles at 500 pulls/hr. **What to do:** Use OpenF1's free historical tier (3 req/s) for replay simulations, and always enable **FastF1 local disk caching** so you never re-download sessions.

---

### 4. NBA (Basketball)
NBA data is ideal for lineup attribution, probability calibration, and broadcast computer vision.

* **Project Ideas:**
  * **Calibration-First Moneyline Predictor (ML):** Walk-forward SVM/MLP/LightGBM models selected by Expected Calibration Error (ECE) rather than raw accuracy.
  * **Player Impact & Lineup Valuation (Quant/DS):** Ridge-regression Regularized Adjusted Plus-Minus (**RAPM**) and empirical-Bayes shot quality models (separating repeatable shot selection from noisy shot making).
  * **Broadcast Video Tracker to 2D Court Radar (CV/ML Eng):** Fine-tune YOLOv8/v11 + ByteTrack + SigLIP/CLIP team clustering + court homography (similar to [`BasketVision`](https://github.com/hetuvpatel/BasketVision)).
  * **Zero-Server NBA OLAP Warehouse (Data Eng):** DuckDB-Wasm browser explorer over 13M+ play-by-play rows.
* **Active Free Datasets (2026):**
  * **`sportsdataverse-py` / `hoopR`:** [SportsDataverse](https://www.sportsdataverse.org/blog/sportsdataverse-python-module) — Pre-scraped GitHub releases updated nightly (MIT License).
  * **Kaggle NBA SQLite Database (`wyattowalsh`):** [Kaggle Link](https://www.kaggle.com/datasets/wyattowalsh/basketball) — 65,000+ games and 13M+ play-by-play rows.
  * **Kaggle NBA Box Scores + Parquet PBP (`eoinamoore`):** [Kaggle Link](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) — Ready-to-query `PlaybyPlay.parquet` files.
  * **`nba_api` (Local Use Only):** [github.com/swar/nba_api](https://github.com/swar/nba_api) — Direct wrapper for NBA.com endpoints.
* **Unavailable Data, Traps & Alternatives:**
  * *Cloud Blocks:* `stats.nba.com` throttles loops and **blocks cloud IP ranges** (AWS, GCP, Azure, Colab, Render). **What to do:** Never call `nba_api` from a cloud server or GitHub Action; instead, pull from pre-scraped **Kaggle Parquet/SQLite archives** or **`sportsdataverse` GitHub releases**.
  * *Broken Endpoints:* `PlayByPlay`, `PlayByPlayV2`, and `BoxScore*V2` return empty `{}`. **Alternative:** Always use **V3 endpoints** (`PlayByPlayV3`, `BoxScoreAdvancedV3`).

---

### 5. NFL (American Football)
The gold standard for automated weekly MLOps pipelines and spatiotemporal deep learning.

* **Project Ideas:**
  * **Automated Weekly Walk-Forward Predictor (MLOps):** Fit on multi-season logs, refit weekly via GitHub Actions, log drift with Evidently, and publish a live calibration scoreboard vs. Las Vegas closing favorites.
  * **In-Game Expected Points (EP) & Win Probability (WP) (ML):** XGBoost models for EP, WP, CPOE (Completion Probability Over Expected), and xYAC.
  * **Spatiotemporal Tracking Deep Learning (DL/Quant):** Post-throw player trajectory prediction or pre-snap disguise classification using 1D CNNs + Transformers (NFL Big Data Bowl track).
* **Active Free Datasets (2026):**
  * **`nflreadpy` (Python 3.10+, Polars):** [nflreadpy.nflverse.com](https://nflreadpy.nflverse.com/) — Play-by-play, rosters, schedules, Combine, and NGS since 1999 (updated nightly; CC-BY 4.0).
  * **`nflfastR` (R):** [github.com/nflverse/nflfastR](https://github.com/nflverse/nflfastR) — Official R ecosystem.
  * **Kaggle NFL Big Data Bowl:** [Big Data Bowl](https://operations.nfl.com/platforms-initiatives/innovation/big-data-bowl) — 10 Hz spatial player tracking data.
* **Unavailable Data, Traps & Alternatives:**
  * *Deprecated:* **`nfl_data_py`** was archived and deprecated on Sept 25, 2025. **Alternative:** Use **`nflreadpy`** (which uses Polars under the hood and is actively maintained).

---

### 6. WWE (Pro Wrestling / Scripted Entertainment)
A unique wildcard for Product Analytics and Data Science roles—focusing on narrative networks, booking consistency, and streaming media economics rather than athletic chance.

* **Project Ideas:**
  * **Streaming Economics & Churn Model (Product DS):** Time-series intervention analysis of WWE Raw's weekly Netflix global viewership, controlling for major event spikes (WrestleMania, debuts).
  * **Rivalry Influence Graph (Graph/DS):** Directed weighted `NetworkX` PageRank graph mapping decades of wrestler rivalries and title lineage.
  * **Adjacent Combat CV (CV/ML Eng):** Action recognition on freestyle wrestling footage using the Open FSW dataset.
* **Active Free Datasets (2026):**
  * **Wrestlenomics & Netflix Tudum Top 10:** [Wrestlenomics Raw Ratings](https://wrestlenomics.com/wwe-raw-tv-ratings-on-netflix/) — Weekly global streaming views and hours since Jan 2025, plus 30,000+ historical attendance records.
  * **Kaggle ProFightDB SQLite (1963–2023):** [Kaggle Link](https://www.kaggle.com/datasets/alexdiresta/all-wwe-and-wwf-matches-from-4301979-to-92523) — 60+ years of match results.
  * **Kaggle WWE Champions:** [Kaggle Link](https://www.kaggle.com/datasets/mdabbert/professional-wrestling-champions-wwewwf)
  * **Open FSW Dataset (MIT License):** [github.com/milad67/Freestyle-Wrestling-Dataset](https://github.com/milad67/Freestyle-Wrestling-Dataset) — Adjacent grappling computer vision benchmark.
* **Unavailable Data, Traps & Alternatives:**
  * *No Official API & Anti-Bot Blocks:* There is no official WWE API, and **Cagematch.net** enforces strict anti-bot blocking after DDoS attacks. **What to do:** Never run aggressive scrapers against Cagematch; rely on static **Kaggle SQLite snapshots**, **Wikipedia tables**, and **Wrestlenomics/Netflix Tudum** public weekly releases.

---

## Part 2: Most Useful Tech Stacks & Easiest Ways to Learn Them

In 2026, free backend hosting has shrunk drastically (Render cut free bandwidth to 5 GB/mo and deletes free Postgres DBs after 30 days; Hugging Face paywalled Docker/Gradio compute Spaces; Supabase pauses DBs after 7 days). The stacks below are **100% free ($0)**, modern, and recruiter-friendly.

### Tier 1: Easiest to Learn & Fastest to Ship (Beginner → Intermediate)
*Best for: Walk-Forward Predictors (NFL/Soccer/Cricket) & WWE Analytics*
* **Stack:** `Python` + `Polars` (or `pandas`) + `LightGBM` / `scikit-learn` + `GitHub Actions` + `GitHub Pages`
* **Why it's useful:** Teaches tabular ML, preventing temporal data leakage (`shift(1)`), probability calibration (Brier/ECE), and automated CI/CD retraining.
* **Easiest way to learn:**
  1. Start with a local Python script pulling data via `nflreadpy` or `Cricsheet` JSON.
  2. Learn `Polars` basics (it's faster and uses far less RAM than pandas).
  3. Build a simple chronological train/test split and plot a calibration curve in `scikit-learn`.
  4. Automate the script with a 20-line `.github/workflows/update.yml` cron job that outputs a static HTML/JSON scoreboard to **GitHub Pages** (zero cold starts, 100 GB free bandwidth).

### Tier 2: High-Signal Data & Analytics Engineering (Intermediate)
*Best for: Zero-Server OLAP Warehouses (Cricket / NBA) & F1 Simulators*
* **Stack (Data Eng):** `Python` + `dbt Core` + `DuckDB` + `ZSTD Parquet` + `DuckDB-Wasm` + `GitHub Pages` / `Cloudflare Pages`
* **Stack (Quant/Sim):** `Python` + `statsmodels (MixedLM)` + `NumPy` + `pytest` + `Streamlit Community Cloud` (or `Posit Connect Cloud` for 4 GB free RAM)
* **Why it's useful:** Proves you can model 10M+ row star schemas, write SQL window functions, test mathematical invariants, and build sub-50ms browser analytics with $0 server costs.
* **Easiest way to learn:**
  1. Load a Kaggle Parquet or Cricsheet JSON file into **local DuckDB** and practice SQL (`LAG`, `LEAD`, `QUALIFY`).
  2. Add **dbt Core** locally to structure staging/mart tables and add 3–5 automated data-quality tests (`unique`, `not_null`).
  3. Export compressed Parquet files and connect them to a lightweight **DuckDB-Wasm** static frontend on GitHub Pages.
  4. For Streamlit apps, always use `Polars`/`DuckDB` and downcast floats to stay safely under Streamlit's 690 MB guaranteed RAM floor.

### Tier 3: Modern AI Engineering & Computer Vision (Intermediate → Advanced)
*Best for: Evaluated Sports MCP Servers (Cricket/F1) & Broadcast 2D Tactical Radars (Soccer/NBA)*
* **Stack (AI Eng):** `Python/TypeScript MCP SDK` + `DuckDB` + `pytest` (Golden Q&A eval harness)
* **Stack (CV):** `Google Colab / Kaggle Free GPUs` + `YOLOv8/v11` + `ByteTrack` + `OpenCV (Homography)` + `ONNX Runtime`
* **Why it's useful:** Separates you from generic "LLM wrapper" portfolios by proving you can build typed AI tools with measured accuracy, or real-time edge-accelerated video pipelines.
* **Easiest way to learn:**
  1. *For MCP:* Reuse your Tier 2 DuckDB sports database, wrap 5–10 SQL queries as typed MCP tools, and write a `pytest` suite of 15–20 "golden questions" to automatically verify tool-call accuracy and missing-data warnings.
  2. *For CV:* Don't train from scratch—start with pre-trained `YOLOv8` weights and `roboflow/sports` notebooks on Kaggle's free T4 GPUs, then export to ONNX and host pre-rendered demo clips on a static site.

---

## Part 3: Recommended 90-Day Starting Plan

To avoid building 10 half-finished notebooks, aim for **2 to 3 deeply engineered repositories**:

1. **Project 1 (Days 1–30 — Foundation):** Pick **Cricket** or **NBA** and build a **Zero-Server DuckDB-Wasm OLAP Warehouse** (Tier 2) *OR* pick **NFL/Soccer/IPL** and build an **Automated Walk-Forward Predictor** (Tier 1).
2. **Project 2 (Days 31–60 — Statistical Rigor):** Build the **F1 Tire-Degradation & Monte Carlo Simulator** using `FastF1` + `MixedLM` + `pytest` invariant tests.
3. **Project 3 (Days 61–90 — Role Specialization):**
   * Targeting **AI Engineer**? Build an **Evaluated Cricket/F1 MCP Server** on top of Project 1.
   * Targeting **CV / ML Engineer**? Build a **Soccer/NBA Broadcast-to-2D-Radar Tracker**.
   * Targeting **Product DS**? Build the **WWE Netflix Viewership & PageRank Rivalry Lab**.
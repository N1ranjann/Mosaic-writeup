# 🗺️ Mosaic: Privacy-First High-Precision Retail Analytics Platform

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Framework: Electron](https://img.shields.io/badge/Framework-Electron-brightgreen.svg)](https://www.electronjs.org/)
[![Backend: Flask](https://img.shields.io/badge/Backend-Flask-lightgrey.svg)](https://flask.palletsprojects.com/)
[![ML: Scikit--Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![LLM: Llama--3.3](https://img.shields.io/badge/LLM-Llama--3.3--70b-blueviolet.svg)](https://llama.meta.com/)

Mosaic is an elite, production-grade **privacy-first retail analytics platform** designed to transform physical store telemetry into high-precision, actionable business intelligence. Unlike invasive optical camera-based tracking systems, Mosaic leverages high-frequency **Ultra-Wideband (UWB)** radio telemetry to track anonymous customer trajectories at centimeter-level accuracy, fully safeguarding shopper privacy. 

By combining **unsupervised machine learning (K-Means spatial clustering)** with **Point-of-Sale (POS) transaction logs**, Mosaic maps consumer spatial flow, evaluates department dwell-time distributions, calculates zone purchase conversion rates, and triggers real-time, LLM-generated operational tactics to optimize physical layout and staffing.

---

## 📸 Interface Showcase

### 1. Unified Retail Dashboard & Heatmap Visualization
The central dashboard merges dynamic spatial tracking maps with real-time conversion KPIs, illustrating hot zones, transaction frequencies, and shopper densities across store departments.
![Mosaic Dashboard Overview](./assets/Screenshot%202026-04-18%20151352.png)

### 2. Department Dwell-Time & Analytics Breakdown
An interactive view mapping historical telemetry parameters, visitor counts, average dwell times, and physical store revenue.
![Mosaic Dwell Time and Analytics Breakdown](./assets/Screenshot%202026-04-18%20151657.png)

### 3. AI-Driven Actionable Strategy Control Panel
The LLM intelligence panel parses raw department analytics and context-aware consumer psychology rules to generate concrete, high-impact retail directives.
![Mosaic AI Strategy Recommendations Panel](./assets/Screenshot%202026-04-18%20151836.png)

---

## 🛡️ Privacy-First Philosophy: UWB vs. Optical Video Surveillance

Modern brick-and-mortar retail analytics typically rely on optical camera surveillance. This setup suffers from several critical bottlenecks:
* **Privacy Violations**: Cameras record facial features, biological identities, and emotional tracking, making compliance with GDPR, CCPA, and regional privacy regulations highly complex.
* **Line-of-Sight Occlusions**: Physical shelves, support columns, and high crowd densities block camera views, creating large blind spots.
* **High Computational Cost**: Running real-time computer vision models (YOLO, DeepSORT) on dozens of raw camera feeds requires expensive local GPU servers.

### The Mosaic UWB Alternative
Mosaic shifts the tracking paradigm to **anonymous RF positioning**:
1. Shoppers carry a lightweight, completely anonymous RF tag (built into the handle of shopping carts or shopping baskets).
2. Localized **Ultra-Wideband (UWB) Anchors** mounted on store ceilings perform high-frequency radio-triangulation at centimeter-level accuracy.
3. The server receives *only* raw spatial coordinate coordinates: `[person_id, x, y, timestamp]`.
4. **No biometric markers, no facial images, and no identity-revealing parameters are ever recorded, cached, or processed.**

---

## 🗺️ Architectural System Data Flow

Mosaic operates a robust, multi-tier data processing pipeline, bridging physical RF sensors, local spatial machine learning models, relational transaction databases, and low-latency desktop client visualizers:

```
  +--------------------------------------------------------+
  |              PHYSICAL STORE ENVIRONMENT                |
  |  [UWB Anchors] --- (Centimeter RF Tracking) ---> [Tags] |
  +--------------------------------------------------------+
                             |
                             v (Continuous Real-Time Output)
  +--------------------------------------------------------+
  |               SPATIAL DATA INGESTION                   |
  |  - Raw CSV Coordinates: person_id, x, y, timestamp      |
  +--------------------------------------------------------+
                             |
                             v (Batch Spatial Analysis)
  +--------------------------------------------------------+
  |                  ANALYTICS ENGINE                      |
  |  - zoning_engine: KMeans spatial boundary fitting       |
  |  - kpi_engine: Multi-modal fusion of UWB coordinates   |
  |    and POS Sales transaction databases                 |
  +--------------------------------------------------------+
                             |
                             v (CSV cache update & model export)
  +--------------------------------------------------------+
  |                 LOCAL DATA WAREHOUSE                   |
  |  - zone_model.pkl, historical_analytics.csv,            |
  |    zone_analytics.csv (Live cache)                     |
  +--------------------------------------------------------+
                             |
                             v (Local Flask HTTP Server)
  +--------------------------------------------------------+
  |                   FLASK BACKEND                        |
  |  - app.py: Routes data feeds, serves dashboard UI,    |
  |    calculates Golden Hour peak ops metrics, triggers   |
  |    intelligence runs via REST API                      |
  +--------------------------------------------------------+
         |                                           ^
         | (Localhost HTTP Loopback)                 | (Groq JSON API)
         v                                           v
  +--------------------+                     +--------------------+
  |  ELECTRON WRAPPER  |                     |  LLM INSIGHTS COM  |
  |  - main.js: App    |                     |  - Llama-3.3-70b   |
  |    lifecycle, sub- |                     |    structured JSON |
  |    process spawning|                     |    retail strategy |
  +--------------------+                     +--------------------+
```

---

## 🧬 Unsupervised ML: Dynamic Space Partitioning

A major challenge in physical retail analytics is **dynamic shelf layout management**. Store layouts change constantly due to seasonal displays, promotional updates, and interior design shifts. Creating static, hardcoded coordinate maps of store departments becomes obsolete in a matter of weeks.

Mosaic solves this using **Unsupervised Machine Learning**:

### 1. Dynamic Boundary Fitting
Instead of relying on a rigid pixel map, Mosaic's `zoning_engine.py` processes raw coordinate point-clouds over a historical time-frame, drops duplicate static coordinates to filter noise, and trains a **K-Means Clustering** model ($N=4$) initialized with `k-means++` to fit organic department boundaries based on actual customer density:

```python
# Extract coordinate point-cloud and remove duplicate static points to reduce bias
unique_coords = df_combined.drop_duplicates()

# Fit K-Means to identify 4 natural shopper density clusters (departments)
kmeans = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)
kmeans.fit(unique_coords)

# Serialize model to maintain identical coordinate boundaries across the pipeline
with open('zone_model.pkl', 'wb') as f:
    pickle.dump(kmeans, f)
```

### 2. The Quadrant Sorting Algorithm
K-Means clustering outputs arbitrary, non-deterministic cluster indices (`0, 1, 2, 3`) depending on random seeds. To reliably map these mathematical clusters to business-meaningful store zones, Mosaic implements a deterministic **Spatial Quadrant Sorting Algorithm**:

```
                 [ Y - HIGH ]
       Top-Left                Top-Right
     Electronics               Groceries
 (Cluster Y: Top 2, X: Min) (Cluster Y: Top 2, X: Max)
[ X - MIN ] -------------------------- [ X - MAX ]
     Bottom-Left               Bottom-Right
        Home                     Beauty
 (Cluster Y: Bot 2, X: Min) (Cluster Y: Bot 2, X: Max)
                 [ Y - LOW ]
```

The algorithm systematically sorts the cluster centroids to map them into four geographic quadrants:
```python
def assign_zone_names_dynamically(kmeans_model):
    centers = kmeans_model.cluster_centers_
    mapping = {}

    # Extract coordinates as (cluster_id, x, y)
    points = [(i, c[0], c[1]) for i, c in enumerate(centers)]
    
    # 1. Sort all 4 centroids by Y-coordinate descending (Highest to Lowest Y)
    points.sort(key=lambda p: p[2], reverse=True)
    
    # 2. Partition into Top 2 and Bottom 2
    top_two = points[:2]
    bottom_two = points[2:]
    
    # 3. Sort Top Two by X-coordinate ascending (Left to Right)
    top_two.sort(key=lambda p: p[1])
    mapping[top_two[0][0]] = 'Electronics' # Top-Left
    mapping[top_two[1][0]] = 'Groceries'   # Top-Right
    
    # 4. Sort Bottom Two by X-coordinate ascending (Left to Right)
    bottom_two.sort(key=lambda p: p[1])
    mapping[bottom_two[0][0]] = 'Home'     # Bottom-Left
    mapping[bottom_two[1][0]] = 'Beauty'   # Bottom-Right
    
    return mapping
```

---

## 📊 Sensor-Sales Data Fusion & KPI Formulation

Once anonymous coordinate data points are dynamically classified into departments (`Electronics`, `Groceries`, `Home`, `Beauty`), the `kpi_engine.py` joins raw telemetry with Point-of-Sale (POS) sales transaction logs to calculate critical physical retail KPIs:

### 1. Person-Level Dwell Time
Averaging raw coordinate frequencies directly introduces device ping frequency bias (e.g. if one sensor pings twice as fast as another). To ensure absolute accuracy, dwell times are calculated **individually per customer ID** by summing the durations of their individual continuous visit sessions in each department:

$$\text{Dwell Time}_{\text{person}} = \sum_{j} (t_{\text{session}_j,\text{max}} - t_{\text{session}_j,\text{min}})$$

$$\text{Avg Dwell Time}_{\text{zone}} = \frac{1}{N} \sum_{i=1}^{N} \text{Dwell Time}_{\text{person}_i}$$

### 2. Purchase Conversion Rate
The platform fuses spatial counts with actual transactions in that department to determine layout and shelf engagement effectiveness:

$$\text{Conversion Rate} = \left( \frac{\text{Total Transactions}}{\text{Total Visitors}} \right) \times 100$$

To protect against mathematical division-by-zero errors in empty departments, a conditional boundary check is evaluated:
```python
daily_df['Conversion_Rate'] = np.where(
    daily_df['Visitors'] > 0, 
    (daily_df['Transactions'] / daily_df['Visitors']) * 100, 
    0
)
```

---

## 🧠 LLM Intelligence Engine & Context-Aware Prompting

Beyond charts, Mosaic features a local **LLM Intelligence Engine** powered by Groq and `llama-3.3-70b-versatile`. This engine analyzes daily spatial-sales analytics and translates raw metrics into concrete, store-level commands.

### 1. Category-Specific Retail Axioms
The engine merges physical KPIs with category-specific consumer psychology mappings:
* **Electronics (High-Ticket)**: Expected high dwell time. If conversion is low, customers are likely confused or require physical sales associate assistance to close the purchase.
* **Groceries (Fast-Moving)**: High dwell time is *bad* (indicates poor shelf layouts or hard-to-find staples). Low conversion reveals inventory stockouts or pricing resistance.
* **Home (Furniture & Decor)**: Moderate dwell time is expected for visualization. Low conversion indicates that static displays lack visual inspiration.
* **Beauty (Impulse & Testing)**: High dwell time combined with low conversion indicates that customers are heavily using testers but rejecting the product price.

### 2. Structured JSON Mode Schema
The engine enforces low-temperature (`0.3`) generation and a strict JSON-object return schema. This guarantees that AI recommendations can be parsed and rendered on the client dashboard dynamically without breaking layout grids:

```json
{
  "strategies": [
    {
      "zone_name": "Electronics",
      "category": "Staffing | Inventory | Marketing | Layout",
      "priority": "High | Medium | Low",
      "diagnosis": "Dwell time is high (14.2 min) but conversion is extremely low (3.1%), indicating friction at final purchase consideration.",
      "action_plan": "Deploy a dedicated sales associate to the main demo table.",
      "detailed_report": "Shoppers are spending extensive time interacting with the smart home displays but leaving without completing a transaction. This indicates technical confusion or lack of immediate sales closing assistance. Placing a dedicated associate in this zone during peak hours will address customer questions and drive immediate conversion.",
      "expected_outcome": "Projected 12% conversion uplift within 48 hours."
    }
  ]
}
```

### 3. Robust Offline-Fallback Pattern
To guard against network timeouts, API outages, or token exhaustion, Mosaic implements a robust **Offline Fallback Pattern**. If the API request fails, the engine intercepts the error and calls `generate_offline_strategies(df)` to maintain stable visual states on the client frontend:

```python
def generate_offline_strategies(df):
    print("\n[WARNING] External API Connection Failure. Switching to Offline Intelligence...")
    insights = []
    for index, row in df.iterrows():
        entry = {
            "zone": row['Zone_Name'],
            "metrics_snapshot": {
                "visitors": int(row['Visitors']),
                "conversion": float(row['Conversion_Rate']),
                "dwell_time": float(row['Avg_Dwell_Time']),
                "revenue": float(row['Revenue'])
            },
            "ai_analysis": {
                "category": "System Diagnostics", 
                "priority": "Low",
                "diagnosis": "Offline Mode Active due to network timeout.", 
                "action_plan": "Verify network connectivity & Groq API key configuration.",
                "detailed_report": "The local LLM Intelligence Engine could not connect to the cloud endpoint. Verify internet connectivity, local firewall settings, or Groq API token credentials in the system settings.",
                "expected_outcome": "N/A"
            }
        }
        insights.append(entry)
    return insights
```

---

## 🔌 Robust Hybrid Desktop Architecture

Mosaic is built inside a **Hybrid Desktop Shell** wrapping a high-performance Python analytics engine in an Electron wrapper. To ensure flawless production stability on consumer hardware, several architectural safeguards are implemented:

```
  +--------------------------+
  |   ELECTRON MAIN PROCESS  |
  |  - main.js (Node.js)     |
  +--------------------------+
       |
       | 1. spawn() with PYTHONUTF8=1
       v
  +--------------------------+
  |    FLASK CHILD PROCESS   |
  |  - app.py (Python venv)  |
  +--------------------------+
       |
       | 2. Programmatically hijack stdout/stderr
       v
  +--------------------------+
  |  UTF-8 ENCODING WRAPPER  |
  |  - Prevents Windows crash|
  +--------------------------+
```

### 1. Solving Windows Unicode piping crashes
Windows command consoles use region-specific legacy ANSI code pages (like `cp1252`). When Python print statements output modern web content, emojis, or currency symbols (such as `₹`), standard I/O pipes crash with a fatal `UnicodeEncodeError`. 

Mosaic solves this at both the **Process Spawn** and **Runtime Entry** levels:
* **Spawn-Time Environment Injector**: In `main.js`, specific environment flags force Node and Python streams to communicate purely in UTF-8:
  ```javascript
  flaskProcess = spawn(backendExecutable, args, { 
      cwd: workingDir,
      env: { 
          ...process.env, 
          PYTHONUNBUFFERED: "1",     // Disables output buffering for instant logging
          PYTHONUTF8: "1",           // Forces Python 3.7+ to use UTF-8 standard streams
          PYTHONIOENCODING: "utf-8"  // Legacy fallback override
      }
  });
  ```
* **Runtime Hijack Wrapper**: At the very beginning of `app.py`, standard streams are programmatically intercepted and wrapped before any other modules are imported:
  ```python
  import sys, io
  try:
      if hasattr(sys.stdout, 'reconfigure'):
          sys.stdout.reconfigure(encoding='utf-8', errors='replace')
      elif hasattr(sys.stdout, 'buffer'):
          sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
  except Exception:
      pass
  ```

### 2. Sniffing Stdout Streams to Avoid Blank Screens
Instead of launching the Electron window immediately—which can lead to a blank screen or a `502 Connection Refused` error while the Flask server completes heavy library imports—the Electron main process sniff-sniffs stdout/stderr. It only loads the URL `http://127.0.0.1:5000` when the backend prints that the port is bound and active:

```javascript
flaskProcess.stdout.on('data', (data) => {
    const output = data.toString();
    if (output.includes('Running on http://127.0.0.1:5000') || output.includes('Listening at: http://127.0.0.1:5000')) {
        createMainWindow();
    }
});
```

### 3. Orphaned Process Prevention
If a user closes the Electron desktop window, the spawned Flask child process can stay alive in the background, locking network port `5000` and breaking subsequent application launches. 

Mosaic actively terminates the Python subprocess when Electron triggers its shutdown lifecycle hook:
```javascript
app.on('will-quit', () => {
  if (flaskProcess) {
    flaskProcess.kill();
  }
});
```

---

## 🛠️ Local Installation & Development

To set up a local developer copy of Mosaic:

### Prerequisites
* **Node.js**: v18.0+ & npm
* **Python**: v3.8+
* **Groq Cloud API Key**: (Optional, for active LLM intelligence updates)

### Steps
1. **Clone the repository:**
   ```bash
   git clone https://github.com/N1ranjann/Mosaic-writeup.git
   cd Mosaic-writeup
   ```
2. **Install frontend dependencies:**
   ```bash
   npm install
   ```
3. **Set up the Python Backend:**
   Create a virtual environment and install scikit-learn, pandas, numpy, and flask:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate

   pip install -r requirements.txt
   ```
4. **Launch Developer Mode:**
   ```bash
   npm run dev
   ```

---

*Designed and engineered as a high-end portfolio project showcasing real-time spatial analytics, unsupervised machine learning, and robust full-stack desktop architectures.*

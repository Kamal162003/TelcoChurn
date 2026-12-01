(() => {
  const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:4173" : "";

  const PRESETS = {
    "high-risk": {
      gender: "Female",
      SeniorCitizen: 0,
      Partner: "No",
      Dependents: "No",
      tenure: 2,
      PhoneService: "Yes",
      MultipleLines: "No",
      InternetService: "Fiber optic",
      OnlineSecurity: "No",
      OnlineBackup: "No",
      DeviceProtection: "No",
      TechSupport: "No",
      StreamingTV: "Yes",
      StreamingMovies: "No",
      Contract: "Month-to-month",
      PaperlessBilling: "Yes",
      PaymentMethod: "Electronic check",
      MonthlyCharges: 85.0,
      TotalCharges: 170.0,
    },
    loyal: {
      gender: "Male",
      SeniorCitizen: 0,
      Partner: "Yes",
      Dependents: "Yes",
      tenure: 58,
      PhoneService: "Yes",
      MultipleLines: "Yes",
      InternetService: "DSL",
      OnlineSecurity: "Yes",
      OnlineBackup: "Yes",
      DeviceProtection: "Yes",
      TechSupport: "Yes",
      StreamingTV: "No",
      StreamingMovies: "No",
      Contract: "Two year",
      PaperlessBilling: "No",
      PaymentMethod: "Bank transfer (automatic)",
      MonthlyCharges: 64.5,
      TotalCharges: 3741.0,
    },
    senior: {
      gender: "Male",
      SeniorCitizen: 1,
      Partner: "No",
      Dependents: "No",
      tenure: 8,
      PhoneService: "Yes",
      MultipleLines: "Yes",
      InternetService: "Fiber optic",
      OnlineSecurity: "No",
      OnlineBackup: "No",
      DeviceProtection: "Yes",
      TechSupport: "No",
      StreamingTV: "Yes",
      StreamingMovies: "Yes",
      Contract: "Month-to-month",
      PaperlessBilling: "Yes",
      PaymentMethod: "Electronic check",
      MonthlyCharges: 99.5,
      TotalCharges: 796.0,
    },
    "phone-only": {
      gender: "Female",
      SeniorCitizen: 0,
      Partner: "Yes",
      Dependents: "No",
      tenure: 24,
      PhoneService: "Yes",
      MultipleLines: "No",
      InternetService: "No",
      OnlineSecurity: "No internet service",
      OnlineBackup: "No internet service",
      DeviceProtection: "No internet service",
      TechSupport: "No internet service",
      StreamingTV: "No internet service",
      StreamingMovies: "No internet service",
      Contract: "One year",
      PaperlessBilling: "No",
      PaymentMethod: "Mailed check",
      MonthlyCharges: 20.0,
      TotalCharges: 480.0,
    },
  };

  const COLORS = {
    navy: "#1D3557",
    coral: "#E76F51",
    teal: "#2A9D8F",
    amber: "#E08A3C",
    grey: "#ADB5BD",
    grid: "rgba(29, 53, 87, 0.08)",
  };

  // DOM refs
  const statusPill = document.getElementById("server-status");
  const navTabs = Array.from(document.querySelectorAll(".nav-tab"));
  const tabPanels = Array.from(document.querySelectorAll(".tab-panel"));
  const form = document.getElementById("predict-form");
  const tenureRange = document.getElementById("r-tenure");
  const tenureInput = document.getElementById("f-tenure");
  const tenureLabel = document.getElementById("val-tenure");
  const monthlyRange = document.getElementById("r-MonthlyCharges");
  const monthlyInput = document.getElementById("f-MonthlyCharges");
  const monthlyLabel = document.getElementById("val-monthly");
  const totalInput = document.getElementById("f-TotalCharges");
  const autoTotalCheck = document.getElementById("auto-total");
  const internetSelect = document.getElementById("f-InternetService");
  const phoneSelect = document.getElementById("f-PhoneService");
  const multipleLinesSelect = document.getElementById("f-MultipleLines");
  const internetAddons = Array.from(document.querySelectorAll("[data-internet-addon]"));

  let predictTimer = null;
  let insightsLoaded = false;
  let explorerLoaded = false;
  let expOffset = 0;
  const expLimit = 18;
  let expFilter = "all";
  let lastBatchRows = [];

  // Helpers
  function riskBadgeClass(tier) {
    if (tier === "High Risk") return "badge badge--high";
    if (tier === "Moderate Risk") return "badge badge--moderate";
    return "badge badge--low";
  }

  function riskColor(prob) {
    if (prob >= 65) return COLORS.coral;
    if (prob >= 40) return COLORS.amber;
    return COLORS.teal;
  }

  function switchTab(tabName) {
    navTabs.forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    tabPanels.forEach((panel) => {
      const active = panel.id === `tab-${tabName}`;
      panel.hidden = !active;
      panel.classList.toggle("is-active", active);
    });

    if (tabName === "explorer" && !explorerLoaded) {
      explorerLoaded = true;
      loadExplorer();
    }
    if (tabName === "insights" && !insightsLoaded) {
      insightsLoaded = true;
      loadInsights();
    }
  }

  navTabs.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Form synchronization
  function syncDependentFields() {
    const noInternet = internetSelect.value === "No";
    internetAddons.forEach((sel) => {
      if (noInternet) {
        sel.value = "No internet service";
        sel.disabled = true;
      } else {
        if (sel.value === "No internet service") sel.value = "No";
        sel.disabled = false;
      }
    });

    const noPhone = phoneSelect.value === "No";
    if (noPhone) {
      multipleLinesSelect.value = "No phone service";
      multipleLinesSelect.disabled = true;
    } else {
      if (multipleLinesSelect.value === "No phone service") {
        multipleLinesSelect.value = "No";
      }
      multipleLinesSelect.disabled = false;
    }
  }

  function updateNumericLabels() {
    const t = Number(tenureInput.value || 0);
    const m = Number(monthlyInput.value || 0);
    tenureRange.value = String(Math.min(72, Math.max(0, t)));
    monthlyRange.value = String(Math.min(120, Math.max(18, m)));
    tenureLabel.textContent = `${t} mo`;
    monthlyLabel.textContent = `$${m.toFixed(2)}`;
    if (autoTotalCheck.checked) {
      totalInput.value = (t * m).toFixed(1);
    }
  }

  function getFormPayload() {
    const payload = {};
    const fields = form.querySelectorAll("select[name], input[name]");
    fields.forEach((el) => {
      if (el.type === "number") {
        payload[el.name] = Number(el.value || 0);
      } else if (el.name === "SeniorCitizen") {
        payload[el.name] = Number(el.value);
      } else {
        payload[el.name] = el.value;
      }
    });
    return payload;
  }

  function applyCustomerToForm(features) {
    Object.entries(features).forEach(([key, val]) => {
      const el = document.getElementById(`f-${key}`);
      if (!el) return;
      el.value = String(val);
    });
    autoTotalCheck.checked = false;
    syncDependentFields();
    updateNumericLabels();
    runPrediction();
  }

  // Prediction rendering
  async function runPrediction() {
    const payload = getFormPayload();
    try {
      const res = await fetch(`${API_BASE}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      renderPrediction(data);
    } catch (err) {
      document.getElementById("pred-summary").textContent = `Prediction failed: ${err.message}`;
    }
  }

  function schedulePrediction() {
    clearTimeout(predictTimer);
    predictTimer = setTimeout(runPrediction, 110);
  }

  function renderPrediction(data) {
    const prob = data.lrBalanced.probability;
    const tier = data.riskTier;

    document.getElementById("pred-prob").textContent = `${prob.toFixed(1)}%`;
    const tierEl = document.getElementById("pred-tier");
    tierEl.textContent = tier;
    tierEl.className = riskBadgeClass(tier);

    const predLabelEl = document.getElementById("pred-label");
    predLabelEl.textContent = data.lrBalanced.prediction;
    predLabelEl.style.color = data.lrBalanced.prediction === "Churn" ? COLORS.coral : COLORS.teal;

    const meter = document.getElementById("pred-meter");
    meter.style.width = `${Math.min(100, Math.max(0, prob))}%`;
    meter.style.background = riskColor(prob);

    document.getElementById("pred-summary").textContent =
      data.lrBalanced.prediction === "Churn"
        ? "Flagged for proactive retention outreach by the balanced model."
        : "Customer appears likely to stay under current settings.";

    document.getElementById("cmp-lr-bal").textContent = `${data.lrBalanced.probability}% (${data.lrBalanced.prediction})`;
    document.getElementById("cmp-dt-bal").textContent = `${data.dtBalanced.probability}% (${data.dtBalanced.prediction})`;
    document.getElementById("cmp-lr-unb").textContent = `${data.lrUnbalanced.probability}% (${data.lrUnbalanced.prediction})`;
    document.getElementById("cmp-dt-unb").textContent = `${data.dtUnbalanced.probability}% (${data.dtUnbalanced.prediction})`;

    // Drivers
    const driversHost = document.getElementById("drivers-list");
    const maxAbs = Math.max(0.25, ...data.drivers.map((d) => Math.abs(d.contribution)));
    driversHost.innerHTML = data.drivers
      .map((d) => {
        const pct = Math.round((Math.abs(d.contribution) / maxAbs) * 100);
        const isRisk = d.direction === "risk";
        const sign = d.contribution >= 0 ? "+" : "";
        return `
          <div class="driver-row">
            <span class="driver-label" title="${d.label}">${d.label}</span>
            <div class="driver-bar-track">
              <div class="driver-bar-fill" style="width:${pct}%;background:${isRisk ? COLORS.coral : COLORS.teal}"></div>
            </div>
            <span class="driver-val ${isRisk ? "driver-val--risk" : "driver-val--retain"}">${sign}${d.contribution.toFixed(2)}</span>
          </div>
        `;
      })
      .join("");

    // Decision tree path
    const treeHost = document.getElementById("tree-path");
    treeHost.innerHTML = data.dtBalanced.path
      .map((step, idx) => {
        if (step.type === "leaf") {
          const cls = step.prediction === "Churn" ? "tree-step--leaf-churn" : "tree-step--leaf-stay";
          return `
            <div class="tree-step ${cls}">
              <span>Leaf Prediction: <strong>${step.prediction}</strong></span>
              <span>${step.leafChurnShare}% churn share (${step.samples} weighted samples)</span>
            </div>
          `;
        }
        return `
          <div class="tree-step">
            <span><strong>${idx + 1}.</strong> ${step.rule}</span>
            <span class="muted small">Actual: ${step.actual}</span>
          </div>
        `;
      })
      .join("");

    // Recommendations
    const recsHost = document.getElementById("recs-list");
    recsHost.innerHTML = data.recommendations
      .map(
        (rec) => `
          <div class="rec-item rec-item--${rec.priority}">
            <h4>${rec.title}</h4>
            <p>${rec.detail}</p>
          </div>
        `
      )
      .join("");
  }

  // Form listeners
  tenureRange.addEventListener("input", () => {
    tenureInput.value = tenureRange.value;
    updateNumericLabels();
    schedulePrediction();
  });
  tenureInput.addEventListener("input", () => {
    updateNumericLabels();
    schedulePrediction();
  });
  monthlyRange.addEventListener("input", () => {
    monthlyInput.value = monthlyRange.value;
    updateNumericLabels();
    schedulePrediction();
  });
  monthlyInput.addEventListener("input", () => {
    updateNumericLabels();
    schedulePrediction();
  });
  autoTotalCheck.addEventListener("change", () => {
    updateNumericLabels();
    schedulePrediction();
  });
  totalInput.addEventListener("input", () => {
    autoTotalCheck.checked = false;
    schedulePrediction();
  });

  form.querySelectorAll("select").forEach((sel) => {
    sel.addEventListener("change", () => {
      syncDependentFields();
      schedulePrediction();
    });
  });

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = PRESETS[btn.dataset.preset];
      if (preset) applyCustomerToForm(preset);
    });
  });

  // Batch CSV Scoring
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("csv-file-input");

  document.getElementById("btn-choose-file").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) readAndScoreFile(file);
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("is-dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) readAndScoreFile(file);
  });

  function readAndScoreFile(file) {
    const reader = new FileReader();
    reader.onload = () => scoreCsvText(String(reader.result || ""));
    reader.readAsText(file);
  }

  document.getElementById("btn-score-sample").addEventListener("click", async () => {
    const res = await fetch(`${API_BASE}/api/sample-csv`);
    const text = await res.text();
    scoreCsvText(text);
  });

  async function scoreCsvText(csvText) {
    const res = await fetch(`${API_BASE}/api/predict-csv`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ csv: csvText }),
    });
    const data = await res.json();
    if (!res.ok) {
      alert(data.error || "Failed to score CSV.");
      return;
    }

    lastBatchRows = data.rows;
    document.getElementById("batch-results").hidden = false;
    document.getElementById("b-total").textContent = data.summary.totalRows;
    document.getElementById("b-flagged").textContent = `${data.summary.predictedChurners} (${data.summary.predictedChurnRate}%)`;
    document.getElementById("b-high").textContent = data.summary.highRisk;
    document.getElementById("b-mod").textContent = data.summary.moderateRisk;
    document.getElementById("b-low").textContent = data.summary.lowRisk;
    document.getElementById("b-avg").textContent = `${data.summary.avgProbability}%`;

    const hasActual = data.rows.length > 0 && "actualChurn" in data.rows[0];
    document.getElementById("b-actual-col").hidden = !hasActual;

    const tbody = document.getElementById("batch-tbody");
    tbody.innerHTML = data.rows
      .slice(0, 250)
      .map(
        (r) => `
          <tr>
            <td><code>${r.customerID}</code></td>
            <td>${r.contract}</td>
            <td>${r.tenure} mo</td>
            <td>$${r.monthlyCharges.toFixed(2)}</td>
            <td>${r.internetService}</td>
            <td><strong>${r.lrProbability}%</strong></td>
            <td>${r.lrPrediction}</td>
            <td>${r.dtPrediction}</td>
            <td><span class="${riskBadgeClass(r.riskTier)}">${r.riskTier}</span></td>
            ${hasActual ? `<td>${r.actualChurn}</td>` : ""}
          </tr>
        `
      )
      .join("");
  }

  document.getElementById("btn-export-csv").addEventListener("click", () => {
    if (!lastBatchRows.length) return;
    const headers = Object.keys(lastBatchRows[0]);
    const lines = [
      headers.join(","),
      ...lastBatchRows.map((row) =>
        headers.map((h) => `"${String(row[h] ?? "").replace(/"/g, '""')}"`).join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "telco_churn_scored.csv";
    a.click();
    URL.revokeObjectURL(url);
  });

  // Customer Explorer
  const expSearch = document.getElementById("exp-search");
  const expFilters = Array.from(document.querySelectorAll("[data-filter]"));
  let expSearchTimer = null;

  expSearch.addEventListener("input", () => {
    clearTimeout(expSearchTimer);
    expSearchTimer = setTimeout(() => {
      expOffset = 0;
      loadExplorer();
    }, 180);
  });

  expFilters.forEach((btn) => {
    btn.addEventListener("click", () => {
      expFilters.forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      expFilter = btn.dataset.filter;
      expOffset = 0;
      loadExplorer();
    });
  });

  document.getElementById("exp-prev").addEventListener("click", () => {
    expOffset = Math.max(0, expOffset - expLimit);
    loadExplorer();
  });
  document.getElementById("exp-next").addEventListener("click", () => {
    expOffset += expLimit;
    loadExplorer();
  });

  async function loadExplorer() {
    const q = encodeURIComponent(expSearch.value.trim());
    const res = await fetch(
      `${API_BASE}/api/customers?search=${q}&filter=${expFilter}&limit=${expLimit}&offset=${expOffset}`
    );
    const data = await res.json();

    const start = data.total === 0 ? 0 : data.offset + 1;
    const end = Math.min(data.total, data.offset + data.customers.length);
    document.getElementById("exp-count").textContent = `Showing ${start}–${end} of ${data.total} customers`;
    document.getElementById("exp-prev").disabled = data.offset === 0;
    document.getElementById("exp-next").disabled = end >= data.total;

    const tbody = document.getElementById("exp-tbody");
    tbody.innerHTML = data.customers
      .map(
        (c, idx) => `
          <tr>
            <td><code>${c.customerID}</code></td>
            <td>${c.features.Contract}</td>
            <td>${c.features.tenure} mo</td>
            <td>$${c.features.MonthlyCharges.toFixed(2)}</td>
            <td>${c.features.InternetService}</td>
            <td><span class="${riskBadgeClass(c.riskTier)}">${c.lrProbability}%</span></td>
            <td>${c.lrPredicted}</td>
            <td>${c.dtPredicted}</td>
            <td><strong>${c.actualChurn}</strong></td>
            <td><button type="button" class="btn btn-ghost btn-sm" data-load-idx="${idx}">Load in Predictor</button></td>
          </tr>
        `
      )
      .join("");

    tbody.querySelectorAll("[data-load-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cust = data.customers[Number(btn.dataset.loadIdx)];
        if (!cust) return;
        applyCustomerToForm(cust.features);
        switchTab("predictor");
      });
    });
  }

  // Model & Data Insights
  function renderConfusionMatrix(host, grid) {
    const [[tn, fp], [fn, tp]] = grid;
    const maxVal = Math.max(tn, fp, fn, tp, 1);
    const tone = (val) => {
      const rNorm = Math.min(1, val / maxVal);
      const r = Math.round(235 - rNorm * (235 - 29));
      const g = Math.round(242 - rNorm * (242 - 79));
      const b = Math.round(248 - rNorm * (248 - 122));
      return { bg: `rgb(${r},${g},${b})`, fg: rNorm > 0.45 ? "#FFFFFF" : COLORS.navy };
    };
    const cTN = tone(tn), cFP = tone(fp), cFN = tone(fn), cTP = tone(tp);
    host.innerHTML = `
      <table class="cm-table">
        <thead><tr><th></th><th>Pred Stay</th><th>Pred Churn</th></tr></thead>
        <tbody>
          <tr>
            <th>Act Stay</th>
            <td style="background:${cTN.bg};color:${cTN.fg}">${tn}</td>
            <td style="background:${cFP.bg};color:${cFP.fg}">${fp}</td>
          </tr>
          <tr>
            <th>Act Churn</th>
            <td style="background:${cFN.bg};color:${cFN.fg}">${fn}</td>
            <td style="background:${cTP.bg};color:${cTP.fg}">${tp}</td>
          </tr>
        </tbody>
      </table>
    `;
  }

  function makeSegmentChart(canvasId, items) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || typeof Chart === "undefined") return;
    new Chart(canvas, {
      type: "bar",
      data: {
        labels: items.map((i) => i.label),
        datasets: [
          {
            label: "Churn rate (%)",
            data: items.map((i) => i.churnRate),
            backgroundColor: COLORS.coral,
            borderRadius: 6,
            maxBarThickness: 46,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false }, ticks: { color: COLORS.navy, font: { size: 11 } } },
          y: {
            beginAtZero: true,
            max: 65,
            grid: { color: COLORS.grid },
            ticks: { color: COLORS.navy, callback: (v) => `${v}%` },
          },
        },
      },
    });
  }

  async function loadInsights() {
    const res = await fetch(`${API_BASE}/api/overview`);
    const data = await res.json();

    document.getElementById("ins-total").textContent = data.dataset.totalCustomers.toLocaleString();
    document.getElementById("ins-split").textContent = `${data.dataset.trainSize.toLocaleString()} / ${data.dataset.testSize.toLocaleString()}`;
    document.getElementById("ins-churn-rate").textContent = `${data.dataset.churnRate}%`;
    document.getElementById("ins-features").textContent = data.dataset.featureCount;
    document.getElementById("ins-tree-text").textContent = data.treeText;

    document.getElementById("ins-metrics-tbody").innerHTML = data.metrics
      .map(
        (m) => `
          <tr>
            <td><strong>${m.model}</strong></td>
            <td>${m.setting}</td>
            <td>${(m.accuracy * 100).toFixed(1)}%</td>
            <td>${(m.precision * 100).toFixed(1)}%</td>
            <td><strong>${(m.recall * 100).toFixed(1)}%</strong></td>
            <td>${(m.f1 * 100).toFixed(1)}%</td>
          </tr>
        `
      )
      .join("");

    Object.entries(data.confusionMatrices).forEach(([key, grid]) => {
      const host = document.querySelector(`[data-cm="${key}"]`);
      if (host) renderConfusionMatrix(host, grid);
    });

    if (typeof Chart !== "undefined") {
      const lrBefore = data.metrics.find((m) => m.model === "Logistic Regression" && m.setting === "Before");
      const lrAfter = data.metrics.find((m) => m.model === "Logistic Regression" && m.setting === "After (balanced)");
      const dtBefore = data.metrics.find((m) => m.model === "Decision Tree" && m.setting === "Before");
      const dtAfter = data.metrics.find((m) => m.model === "Decision Tree" && m.setting === "After (balanced)");

      new Chart(document.getElementById("chart-ins-recall"), {
        type: "bar",
        data: {
          labels: ["Logistic Regression", "Decision Tree"],
          datasets: [
            {
              label: "Before",
              data: [lrBefore.recall * 100, dtBefore.recall * 100].map((v) => Number(v.toFixed(1))),
              backgroundColor: COLORS.grey,
              borderRadius: 6,
            },
            {
              label: "After (balanced)",
              data: [lrAfter.recall * 100, dtAfter.recall * 100].map((v) => Number(v.toFixed(1))),
              backgroundColor: COLORS.coral,
              borderRadius: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: { grid: { display: false } },
            y: { beginAtZero: true, max: 100, ticks: { callback: (v) => `${v}%` } },
          },
        },
      });

      new Chart(document.getElementById("chart-ins-coef"), {
        type: "bar",
        data: {
          labels: data.coefficients.map((c) => c.label),
          datasets: [
            {
              label: "Coefficient",
              data: data.coefficients.map((c) => c.coefficient),
              backgroundColor: data.coefficients.map((c) =>
                c.coefficient < 0 ? COLORS.teal : COLORS.coral
              ),
              borderRadius: 5,
            },
          ],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { grid: { color: COLORS.grid } },
            y: { grid: { display: false }, ticks: { color: COLORS.navy, font: { size: 11 } } },
          },
        },
      });

      makeSegmentChart("chart-seg-contract", data.segments.contract);
      makeSegmentChart("chart-seg-tenure", data.segments.tenure);
      makeSegmentChart("chart-seg-charges", data.segments.charges);
      makeSegmentChart("chart-seg-support", data.segments.techSupport);
      makeSegmentChart("chart-seg-internet", data.segments.internetService);
      makeSegmentChart("chart-seg-payment", data.segments.paymentMethod);
    }
  }

  // Initial boot
  async function init() {
    syncDependentFields();
    updateNumericLabels();
    try {
      const res = await fetch(`${API_BASE}/api/health`);
      const data = await res.json();
      statusPill.textContent = `ML Ready • ${data.rowsLoaded.toLocaleString()} rows`;
      statusPill.className = "status-pill status-pill--ok";
      runPrediction();
    } catch {
      statusPill.textContent = "Server Offline";
      statusPill.className = "status-pill status-pill--err";
    }
  }

  init();
})();

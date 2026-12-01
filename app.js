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

  // Pure-JS ML inference engine backed by model_artifact.json (used on static hosts like Vercel)
  class ClientML {
    constructor(artifact) {
      this.artifact = artifact;
      this.numIdx = artifact.numericCols.map((c) => artifact.featureColumns.indexOf(c));
    }

    static parseYesNo(val) {
      if (typeof val === "number") return val > 0 ? 1 : 0;
      const s = String(val ?? "").trim().toLowerCase();
      return s === "yes" || s === "1" || s === "true" || s === "y" ? 1 : 0;
    }

    static riskTier(prob) {
      if (prob >= 0.65) return "High Risk";
      if (prob >= 0.40) return "Moderate Risk";
      return "Low Risk";
    }

    static sigmoid(z) {
      if (z >= 0) {
        const ez = Math.exp(-z);
        return 1 / (1 + ez);
      }
      const ez = Math.exp(z);
      return ez / (1 + ez);
    }

    normalizeCustomer(payload) {
      const merged = { ...this.artifact.defaultCustomer, ...payload };
      const tenureRaw = Number(merged.tenure);
      merged.tenure = Number.isFinite(tenureRaw) ? Math.max(0, tenureRaw) : 0;
      const monthlyRaw = Number(merged.MonthlyCharges);
      merged.MonthlyCharges = Number.isFinite(monthlyRaw)
        ? monthlyRaw
        : this.artifact.defaultCustomer.MonthlyCharges;
      const totalRaw = Number(merged.TotalCharges);
      merged.TotalCharges = Number.isFinite(totalRaw) ? totalRaw : 0;

      if (String(merged.InternetService).trim().toLowerCase() === "no") {
        [
          "OnlineSecurity",
          "OnlineBackup",
          "DeviceProtection",
          "TechSupport",
          "StreamingTV",
          "StreamingMovies",
        ].forEach((col) => {
          merged[col] = "No internet service";
        });
      }
      if (ClientML.parseYesNo(merged.PhoneService) === 0) {
        merged.MultipleLines = "No phone service";
      }
      return merged;
    }

    encodeRow(merged) {
      const { featureColumns, yesNoCols, numericCols, multiCatCols, scaler } = this.artifact;
      const rawVec = featureColumns.map((col) => {
        if (col === "gender") {
          const g = String(merged.gender ?? "").trim().toLowerCase();
          return g === "male" || g === "1" || g === "m" ? 1 : 0;
        }
        if (col === "SeniorCitizen" || yesNoCols.includes(col)) {
          return ClientML.parseYesNo(merged[col]);
        }
        if (numericCols.includes(col)) {
          return Number(merged[col] || 0);
        }
        for (const base of multiCatCols) {
          const prefix = `${base}_`;
          if (col.startsWith(prefix)) {
            const cat = col.slice(prefix.length);
            return String(merged[base] ?? "").trim() === cat ? 1 : 0;
          }
        }
        return 0;
      });

      const scaledVec = rawVec.slice();
      this.numIdx.forEach((featIdx, i) => {
        scaledVec[featIdx] = (rawVec[featIdx] - scaler.mean[i]) / scaler.scale[i];
      });
      return { rawVec, scaledVec };
    }

    predictLogistic(model, scaledVec) {
      let z = model.intercept;
      for (let i = 0; i < scaledVec.length; i++) {
        z += model.coef[i] * scaledVec[i];
      }
      const prob = ClientML.sigmoid(z);
      return { prob, pred: prob >= 0.5 ? 1 : 0 };
    }

    predictTree(tree, rawVec, includePath = false) {
      let nodeId = 0;
      const path = [];
      const { featureColumns, featureLabels, numericCols } = this.artifact;

      while (tree.childrenLeft[nodeId] !== -1) {
        const featIdx = tree.feature[nodeId];
        const featName = featureColumns[featIdx];
        const threshold = tree.threshold[nodeId];
        const val = rawVec[featIdx];
        const wentLeft = val <= threshold;

        if (includePath) {
          const label = featureLabels[featName] || featName;
          let rule;
          let actual;
          if (numericCols.includes(featName)) {
            const op = wentLeft ? "<=" : ">";
            rule = `${label} ${op} ${threshold.toFixed(2)}`;
            actual = featName === "tenure" ? `${Math.round(val)} months` : `$${val.toFixed(2)}`;
          } else {
            rule = `${label} = ${wentLeft ? "No" : "Yes"}`;
            actual = val > 0.5 ? "Yes" : "No";
          }
          path.push({ type: "split", feature: featName, rule, actual });
        }

        nodeId = wentLeft ? tree.childrenLeft[nodeId] : tree.childrenRight[nodeId];
      }

      const counts = tree.value[nodeId];
      const total = counts[0] + counts[1];
      const prob = total > 0 ? counts[1] / total : 0;
      const pred = prob >= 0.5 ? 1 : 0;

      if (includePath) {
        path.push({
          type: "leaf",
          prediction: pred === 1 ? "Churn" : "Stay",
          leafChurnShare: Number((prob * 100).toFixed(1)),
          samples: tree.nNodeSamples[nodeId],
        });
      }
      return { prob, pred, path };
    }

    buildRecommendations(customer, prob) {
      const recs = [];
      const contract = String(customer.Contract || "");
      const internet = String(customer.InternetService || "");
      const techSupport = String(customer.TechSupport || "");
      const onlineSec = String(customer.OnlineSecurity || "");
      const payment = String(customer.PaymentMethod || "");
      const tenure = Number(customer.tenure || 0);
      const monthly = Number(customer.MonthlyCharges || 0);

      if (contract === "Month-to-month") {
        recs.push({
          title: "Offer 1-Year / 2-Year Contract Upgrade",
          detail:
            "Month-to-month customers churn at 42.7% vs. 11.3% (1-yr) and 2.8% (2-yr). Pitch a 10–15% loyalty discount for locking in an annual plan.",
          priority: "high",
        });
      }
      if (internet === "Fiber optic" && techSupport === "No") {
        recs.push({
          title: "Bundle Free Tech Support Trial",
          detail:
            "Fiber customers without Tech Support show elevated churn (41.6% overall without support). Include 2–3 months of complimentary priority support.",
          priority: "high",
        });
      }
      if (tenure <= 6) {
        recs.push({
          title: "Early-Tenure Onboarding Check-In",
          detail:
            "Customers in months 0–6 have the highest churn rate (52.9%). Trigger a proactive onboarding call and billing clarity check.",
          priority: "high",
        });
      }
      if (internet !== "No" && onlineSec === "No") {
        recs.push({
          title: "Add Online Security Bundle",
          detail: "Security add-ons strengthen stickiness and reduce churn risk in Logistic Regression.",
          priority: "medium",
        });
      }
      if (payment === "Electronic check") {
        recs.push({
          title: "Incentivize Auto-Pay Migration",
          detail:
            "Electronic check correlates with higher churn. Offer a one-time $10 bill credit for switching to automatic card or bank transfer.",
          priority: "medium",
        });
      }
      if (monthly >= 70 && prob >= 0.4) {
        recs.push({
          title: "Targeted Bill-Relief Credit",
          detail:
            "Monthly charges >= $70 carry 32.8%–37.8% churn. With ~50% balanced precision, cap incentives below expected LTV loss.",
          priority: "medium",
        });
      }
      if (recs.length === 0) {
        recs.push({
          title: "No Immediate Intervention Needed",
          detail:
            "Customer profile shows strong retention signals. Keep on standard loyalty communications without discounting margin.",
          priority: "low",
        });
      }
      return recs;
    }

    predictSingle(payload) {
      const merged = this.normalizeCustomer(payload);
      const { rawVec, scaledVec } = this.encodeRow(merged);
      const { featureColumns, featureLabels, numericCols, lrBalanced, lrUnbalanced, dtBalanced, dtUnbalanced } =
        this.artifact;

      const lrBal = this.predictLogistic(lrBalanced, scaledVec);
      const lrUnb = this.predictLogistic(lrUnbalanced, scaledVec);
      const dtBal = this.predictTree(dtBalanced, rawVec, true);
      const dtUnb = this.predictTree(dtUnbalanced, rawVec, false);

      const drivers = [];
      for (let i = 0; i < featureColumns.length; i++) {
        const feat = featureColumns[i];
        if (!numericCols.includes(feat) && rawVec[i] === 0) continue;
        const contrib = lrBalanced.coef[i] * scaledVec[i];
        drivers.push({
          feature: feat,
          label: featureLabels[feat] || feat,
          contribution: Number(contrib.toFixed(3)),
          direction: contrib >= 0 ? "risk" : "retain",
        });
      }
      drivers.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

      return {
        riskTier: ClientML.riskTier(lrBal.prob),
        lrBalanced: {
          probability: Number((lrBal.prob * 100).toFixed(1)),
          prediction: lrBal.pred === 1 ? "Churn" : "Stay",
        },
        lrUnbalanced: {
          probability: Number((lrUnb.prob * 100).toFixed(1)),
          prediction: lrUnb.pred === 1 ? "Churn" : "Stay",
        },
        dtBalanced: {
          probability: Number((dtBal.prob * 100).toFixed(1)),
          prediction: dtBal.pred === 1 ? "Churn" : "Stay",
          path: dtBal.path,
        },
        dtUnbalanced: {
          probability: Number((dtUnb.prob * 100).toFixed(1)),
          prediction: dtUnb.pred === 1 ? "Churn" : "Stay",
        },
        drivers: drivers.slice(0, 10),
        recommendations: this.buildRecommendations(merged, lrBal.prob),
      };
    }

    static parseCsv(text) {
      const rows = [];
      let row = [];
      let field = "";
      let inQuotes = false;

      for (let i = 0; i < text.length; i++) {
        const ch = text[i];
        if (inQuotes) {
          if (ch === '"' && text[i + 1] === '"') {
            field += '"';
            i++;
          } else if (ch === '"') {
            inQuotes = false;
          } else {
            field += ch;
          }
        } else if (ch === '"') {
          inQuotes = true;
        } else if (ch === ",") {
          row.push(field);
          field = "";
        } else if (ch === "\n" || ch === "\r") {
          if (ch === "\r" && text[i + 1] === "\n") i++;
          row.push(field);
          field = "";
          if (row.some((c) => c.trim() !== "")) rows.push(row);
          row = [];
        } else {
          field += ch;
        }
      }
      if (field.length > 0 || row.length > 0) {
        row.push(field);
        if (row.some((c) => c.trim() !== "")) rows.push(row);
      }
      return rows;
    }

    predictCsv(csvText) {
      const parsed = ClientML.parseCsv(csvText);
      if (parsed.length < 2) {
        throw new Error("Uploaded CSV contains no data rows.");
      }
      const headers = parsed[0].map((h) => h.trim());
      const dataRows = parsed.slice(1);
      if (dataRows.length > 10000) {
        throw new Error("CSV exceeds maximum 10,000 rows per request.");
      }

      const hasId = headers.includes("customerID");
      const hasChurn = headers.includes("Churn");
      const outRows = [];
      let high = 0;
      let mod = 0;
      let low = 0;
      let flagged = 0;
      let probSum = 0;

      dataRows.forEach((cols, idx) => {
        const rec = {};
        headers.forEach((h, colIdx) => {
          rec[h] = cols[colIdx] ?? "";
        });

        const merged = this.normalizeCustomer(rec);
        const { rawVec, scaledVec } = this.encodeRow(merged);
        const lr = this.predictLogistic(this.artifact.lrBalanced, scaledVec);
        const dt = this.predictTree(this.artifact.dtBalanced, rawVec, false);
        const tier = ClientML.riskTier(lr.prob);

        if (tier === "High Risk") high++;
        else if (tier === "Moderate Risk") mod++;
        else low++;
        if (lr.pred === 1) flagged++;
        probSum += lr.prob;

        const item = {
          customerID: hasId && rec.customerID ? String(rec.customerID) : `Row-${idx + 1}`,
          contract: String(merged.Contract),
          tenure: Math.round(merged.tenure),
          monthlyCharges: Number(merged.MonthlyCharges.toFixed(2)),
          internetService: String(merged.InternetService),
          lrProbability: Number((lr.prob * 100).toFixed(1)),
          lrPrediction: lr.pred === 1 ? "Churn" : "Stay",
          dtPrediction: dt.pred === 1 ? "Churn" : "Stay",
          riskTier: tier,
        };
        if (hasChurn) item.actualChurn = String(rec.Churn ?? "");
        outRows.push(item);
      });

      outRows.sort((a, b) => b.lrProbability - a.lrProbability);
      return {
        summary: {
          totalRows: outRows.length,
          predictedChurners: flagged,
          predictedChurnRate: Number(((flagged / outRows.length) * 100).toFixed(1)),
          highRisk: high,
          moderateRisk: mod,
          lowRisk: low,
          avgProbability: Number(((probSum / outRows.length) * 100).toFixed(1)),
        },
        rows: outRows,
      };
    }

    queryCustomers(search, filterMode, limit, offset) {
      let items = this.artifact.testRecords;
      const q = search.trim().toLowerCase();
      if (q) {
        items = items.filter(
          (r) =>
            r.customerID.toLowerCase().includes(q) ||
            r.features.Contract.toLowerCase().includes(q) ||
            r.features.InternetService.toLowerCase().includes(q) ||
            r.features.PaymentMethod.toLowerCase().includes(q)
        );
      }
      if (filterMode === "high_risk") {
        items = items.filter((r) => r.riskTier === "High Risk");
      } else if (filterMode === "actual_churn") {
        items = items.filter((r) => r.actualChurn === "Yes");
      } else if (filterMode === "actual_stay") {
        items = items.filter((r) => r.actualChurn === "No");
      } else if (filterMode === "caught") {
        items = items.filter((r) => r.actualChurn === "Yes" && r.lrPredicted === "Yes");
      } else if (filterMode === "missed") {
        items = items.filter((r) => r.actualChurn === "Yes" && r.lrPredicted === "No");
      }

      return {
        total: items.length,
        offset,
        limit,
        customers: items.slice(offset, offset + limit),
      };
    }
  }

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

  let backendMode = "loading"; // "api" | "static"
  let clientEngine = null;
  let predictTimer = null;
  let insightsLoaded = false;
  let explorerLoaded = false;
  let expOffset = 0;
  const expLimit = 18;
  let expFilter = "all";
  let lastBatchRows = [];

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
      if (el.type === "number" || el.name === "SeniorCitizen") {
        payload[el.name] = Number(el.value || 0);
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

  async function runPrediction() {
    const payload = getFormPayload();
    try {
      let data;
      if (backendMode === "api") {
        const res = await fetch(`${API_BASE}/api/predict`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        data = await res.json();
      } else if (clientEngine) {
        data = clientEngine.predictSingle(payload);
      } else {
        return;
      }
      renderPrediction(data);
    } catch (err) {
      document.getElementById("pred-summary").textContent = `Prediction failed: ${err.message}`;
    }
  }

  function schedulePrediction() {
    clearTimeout(predictTimer);
    predictTimer = setTimeout(runPrediction, 100);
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

  async function getSampleCsvText() {
    if (backendMode === "api") {
      const res = await fetch(`${API_BASE}/api/sample-csv`);
      return res.text();
    }
    return clientEngine ? clientEngine.artifact.sampleCsv : "";
  }

  document.getElementById("btn-score-sample").addEventListener("click", async () => {
    const text = await getSampleCsvText();
    if (text) scoreCsvText(text);
  });

  document.getElementById("btn-download-sample").addEventListener("click", async () => {
    const text = await getSampleCsvText();
    if (!text) return;
    const blob = new Blob([text], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "telco_sample_25.csv";
    a.click();
    URL.revokeObjectURL(url);
  });

  async function scoreCsvText(csvText) {
    let data;
    try {
      if (backendMode === "api") {
        const res = await fetch(`${API_BASE}/api/predict-csv`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ csv: csvText }),
        });
        data = await res.json();
        if (!res.ok) throw new Error(data.error || "Failed to score CSV.");
      } else if (clientEngine) {
        data = clientEngine.predictCsv(csvText);
      } else {
        return;
      }
    } catch (err) {
      alert(err.message || "Failed to score CSV.");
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
    let data;
    if (backendMode === "api") {
      const q = encodeURIComponent(expSearch.value.trim());
      const res = await fetch(
        `${API_BASE}/api/customers?search=${q}&filter=${expFilter}&limit=${expLimit}&offset=${expOffset}`
      );
      data = await res.json();
    } else if (clientEngine) {
      data = clientEngine.queryCustomers(expSearch.value, expFilter, expLimit, expOffset);
    } else {
      return;
    }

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
    let data;
    if (backendMode === "api") {
      const res = await fetch(`${API_BASE}/api/overview`);
      data = await res.json();
    } else if (clientEngine) {
      data = clientEngine.artifact.overview;
    } else {
      return;
    }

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

  // Initial boot: prefer local Python API when available, otherwise use model_artifact.json
  async function init() {
    syncDependentFields();
    updateNumericLabels();

    if (window.location.protocol !== "file:") {
      try {
        const res = await fetch(`${API_BASE}/api/health`);
        if (res.ok) {
          const data = await res.json();
          if (data && data.status === "ok") {
            backendMode = "api";
            statusPill.textContent = `ML Ready • ${data.rowsLoaded.toLocaleString()} rows`;
            statusPill.className = "status-pill status-pill--ok";
            runPrediction();
            return;
          }
        }
      } catch {
        // Fall through to static model artifact
      }
    }

    try {
      const res = await fetch("model_artifact.json");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const artifact = await res.json();
      clientEngine = new ClientML(artifact);
      backendMode = "static";
      statusPill.textContent = `ML Ready (Browser) • ${artifact.overview.dataset.totalCustomers.toLocaleString()} rows`;
      statusPill.className = "status-pill status-pill--ok";
      runPrediction();
    } catch {
      statusPill.textContent = "Model Load Failed";
      statusPill.className = "status-pill status-pill--err";
    }
  }

  init();
})();

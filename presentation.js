(() => {
  const slides = Array.from(document.querySelectorAll(".slide"));
  const totalSlides = slides.length;
  const topBar = document.getElementById("top-gradient-bar");
  const btnPrev = document.getElementById("btn-prev");
  const btnNext = document.getElementById("btn-next");
  const dotsContainer = document.getElementById("slide-dots");
  const counterEl = document.getElementById("slide-counter");

  let currentIndex = 0;
  let slide7Initialized = false;
  let slide8Initialized = false;

  const COLORS = {
    navy: "#1D3557",
    coral: "#E76F51",
    teal: "#2A9D8F",
    amber: "#F4A261",
    grey: "#ADB5BD",
    steel: "#457B9D",
    grid: "rgba(29, 53, 87, 0.08)",
  };

  // Build pagination dots
  const dots = slides.map((_, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "slide-dot";
    btn.setAttribute("role", "tab");
    btn.setAttribute("aria-label", `Go to slide ${idx + 1} of ${totalSlides}`);
    btn.addEventListener("click", () => goToSlide(idx));
    dotsContainer.appendChild(btn);
    return btn;
  });

  function readInitialSlideFromHash() {
    const match = window.location.hash.match(/^#slide-(\d+)$/);
    if (!match) return 0;
    const num = Number.parseInt(match[1], 10);
    if (Number.isNaN(num) || num < 1 || num > totalSlides) return 0;
    return num - 1;
  }

  function goToSlide(nextIndex, updateHash = true) {
    const clamped = Math.max(0, Math.min(totalSlides - 1, nextIndex));

    slides.forEach((slide, idx) => {
      const active = idx === clamped;
      if (active) {
        slide.hidden = false;
        // Trigger transition on next animation frame
        requestAnimationFrame(() => slide.classList.add("is-active"));
      } else {
        slide.classList.remove("is-active");
        slide.hidden = true;
      }
    });

    currentIndex = clamped;
    topBar.classList.toggle("is-hidden", currentIndex === 0);

    btnPrev.disabled = currentIndex === 0;
    btnNext.disabled = currentIndex === totalSlides - 1;
    counterEl.textContent = `${currentIndex + 1} / ${totalSlides}`;

    dots.forEach((dot, idx) => {
      const isCurrent = idx === currentIndex;
      dot.classList.toggle("is-active", isCurrent);
      dot.setAttribute("aria-selected", String(isCurrent));
    });

    if (updateHash) {
      history.replaceState(null, "", `#slide-${currentIndex + 1}`);
    }

    if (currentIndex === 6 && !slide7Initialized) {
      slide7Initialized = true;
      requestAnimationFrame(() => {
        renderConfusionMatrices();
        renderRecallChart();
      });
    }

    if (currentIndex === 7 && !slide8Initialized) {
      slide8Initialized = true;
      requestAnimationFrame(() => {
        renderInsightCharts();
      });
    }
  }

  // Inline Chart.js plugin to draw value labels cleanly above bars
  const barValueLabelPlugin = {
    id: "barValueLabels",
    afterDatasetsDraw(chart) {
      const { ctx } = chart;
      ctx.save();
      ctx.font = "600 13px Inter, system-ui, sans-serif";
      ctx.fillStyle = COLORS.navy;
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";

      chart.data.datasets.forEach((dataset, datasetIdx) => {
        const meta = chart.getDatasetMeta(datasetIdx);
        meta.data.forEach((bar, index) => {
          const val = dataset.data[index];
          ctx.fillText(`${val}%`, bar.x, bar.y - 4);
        });
      });
      ctx.restore();
    },
  };

  function renderRecallChart() {
    const canvas = document.getElementById("chart-recall");
    if (!canvas || typeof Chart === "undefined") return;

    new Chart(canvas, {
      type: "bar",
      data: {
        labels: ["Logistic Regression", "Decision Tree"],
        datasets: [
          {
            label: "Before",
            data: [55.9, 51.3],
            backgroundColor: COLORS.grey,
            borderRadius: 6,
            barPercentage: 0.72,
          },
          {
            label: "After (balanced)",
            data: [78.3, 78.3],
            backgroundColor: COLORS.coral,
            borderRadius: 6,
            barPercentage: 0.72,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 300 },
        layout: { padding: { top: 20 } },
        plugins: {
          legend: {
            position: "bottom",
            labels: {
              color: COLORS.navy,
              boxWidth: 14,
              font: { family: "Inter", size: 13, weight: "600" },
            },
          },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y}%`,
            },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: { color: COLORS.navy, font: { family: "Inter", size: 13, weight: "600" } },
          },
          y: {
            beginAtZero: true,
            max: 100,
            grid: { color: COLORS.grid },
            ticks: {
              color: COLORS.navy,
              font: { family: "Inter", size: 12 },
              callback: (v) => `${v}%`,
            },
          },
        },
      },
      plugins: [barValueLabelPlugin],
    });
  }

  function renderConfusionMatrices() {
    // Exact 2x2 matrices from IBM Telco test split (n = 1,409): [[TN, FP], [FN, TP]]
    const matrices = {
      "lr-before": [[927, 108], [165, 209]],
      "lr-after": [[747, 288], [81, 293]],
      "dt-before": [[929, 106], [182, 192]],
      "dt-after": [[758, 277], [81, 293]],
    };

    const maxVal = 929;

    function steelColor(val) {
      const ratio = Math.min(1, val / maxVal);
      // Light steel tint -> deep steel-navy
      const r = Math.round(235 - ratio * (235 - 29));
      const g = Math.round(242 - ratio * (242 - 79));
      const b = Math.round(248 - ratio * (248 - 122));
      const textColor = ratio > 0.45 ? "#FFFFFF" : COLORS.navy;
      return { bg: `rgb(${r}, ${g}, ${b})`, fg: textColor };
    }

    Object.entries(matrices).forEach(([key, grid]) => {
      const host = document.querySelector(`[data-cm="${key}"]`);
      if (!host) return;

      const [[tn, fp], [fn, tp]] = grid;
      const cTN = steelColor(tn);
      const cFP = steelColor(fp);
      const cFN = steelColor(fn);
      const cTP = steelColor(tp);

      host.innerHTML = `
        <table class="cm-table" aria-label="${key} confusion matrix: True Stay ${tn}, False Churn ${fp}, False Stay ${fn}, True Churn ${tp}">
          <thead>
            <tr>
              <th></th>
              <th>Pred Stay</th>
              <th>Pred Churn</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row" class="cm-row-label">Act Stay</th>
              <td style="background:${cTN.bg};color:${cTN.fg}">${tn}</td>
              <td style="background:${cFP.bg};color:${cFP.fg}">${fp}</td>
            </tr>
            <tr>
              <th scope="row" class="cm-row-label">Act Churn</th>
              <td style="background:${cFN.bg};color:${cFN.fg}">${fn}</td>
              <td style="background:${cTP.bg};color:${cTP.fg}">${tp}</td>
            </tr>
          </tbody>
        </table>
      `;
    });
  }

  function makeCoralBarChart(canvasId, labels, values, yMax = 65) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || typeof Chart === "undefined") return;

    new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Churn rate (%)",
            data: values,
            backgroundColor: COLORS.coral,
            borderRadius: 6,
            maxBarThickness: 54,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 300 },
        layout: { padding: { top: 22 } },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `Churn rate: ${ctx.parsed.y}%`,
            },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: { color: COLORS.navy, font: { family: "Inter", size: 13, weight: "600" } },
          },
          y: {
            beginAtZero: true,
            max: yMax,
            grid: { color: COLORS.grid },
            ticks: {
              color: COLORS.navy,
              font: { family: "Inter", size: 12 },
              callback: (v) => `${v}%`,
            },
          },
        },
      },
      plugins: [barValueLabelPlugin],
    });
  }

  function renderInsightCharts() {
    makeCoralBarChart(
      "chart-contract",
      ["Month-to-month", "One year", "Two year"],
      [42.7, 11.3, 2.8],
      55
    );
    makeCoralBarChart(
      "chart-tenure",
      ["0-6 mo", "7-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"],
      [52.9, 35.9, 28.7, 20.4, 9.5],
      65
    );
    makeCoralBarChart(
      "chart-charges",
      ["<$35", "$35-70", "$70-90", "$90+"],
      [10.9, 23.9, 37.8, 32.8],
      50
    );
    makeCoralBarChart(
      "chart-support",
      ["No", "Yes", "No internet"],
      [41.6, 15.2, 7.4],
      55
    );
  }

  // Event listeners
  btnPrev.addEventListener("click", () => goToSlide(currentIndex - 1));
  btnNext.addEventListener("click", () => goToSlide(currentIndex + 1));

  document.addEventListener("keydown", (event) => {
    const tag = event.target && event.target.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

    if (event.key === "ArrowRight" || event.key === "PageDown") {
      event.preventDefault();
      goToSlide(currentIndex + 1);
    } else if (event.key === "ArrowLeft" || event.key === "PageUp") {
      event.preventDefault();
      goToSlide(currentIndex - 1);
    } else if (event.key === "Home") {
      event.preventDefault();
      goToSlide(0);
    } else if (event.key === "End") {
      event.preventDefault();
      goToSlide(totalSlides - 1);
    }
  });

  window.addEventListener("hashchange", () => {
    goToSlide(readInitialSlideFromHash(), false);
  });

  goToSlide(readInitialSlideFromHash(), false);
})();

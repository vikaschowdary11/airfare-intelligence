/**
 * Chart.js visualization builders for verified Phase 5 /insights analytics.
 * Ensures existing Chart instances are destroyed before re-rendering.
 */

const chartRegistry = new Map();

function destroyExistingChart(canvasId) {
  const existing = chartRegistry.get(canvasId);
  if (existing) {
    existing.destroy();
    chartRegistry.delete(canvasId);
  }
}

function formatInrTick(value) {
  return `₹${Number(value).toLocaleString("en-IN")}`;
}

function createOrReplaceChart(canvasId, config) {
  if (typeof window.Chart !== "function") {
    throw new Error("Chart.js library failed to load.");
  }
  const canvas = document.getElementById(canvasId);
  if (!canvas) {
    return null;
  }
  destroyExistingChart(canvasId);
  const instance = new window.Chart(canvas, config);
  chartRegistry.set(canvasId, instance);
  return instance;
}

function shortModelName(label) {
  return String(label)
    .replace("Phase 4 Tuned Random Forest (Frozen)", "P4 Tuned RF")
    .replace("Phase 3 Baseline Random Forest", "P3 Baseline RF")
    .replace("Phase 4 Tuned Decision Tree", "P4 Tuned DT")
    .replace("Phase 3 Baseline Decision Tree", "P3 Baseline DT");
}

export function renderAllInsightsCharts(insights) {
  const models = Array.isArray(insights.model_comparison) ? insights.model_comparison : [];
  const modelLabels = models.map((m) => shortModelName(m.model_label));

  // 1. Baseline vs Tuned Grouped Comparison (MAE & RMSE)
  createOrReplaceChart("chartBaselineVsTuned", {
    type: "bar",
    data: {
      labels: modelLabels,
      datasets: [
        {
          label: "Test MAE (INR)",
          data: models.map((m) => Number(m.mae_inr)),
          backgroundColor: "#0284c7",
          borderRadius: 6,
        },
        {
          label: "Test RMSE (INR)",
          data: models.map((m) => Number(m.rmse_inr)),
          backgroundColor: "#0f766e",
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "top" },
        tooltip: {
          callbacks: {
            label: (ctx) => `${ctx.dataset.label}: ${formatInrTick(ctx.parsed.y)}`,
          },
        },
      },
      scales: {
        y: { beginAtZero: true, ticks: { callback: formatInrTick } },
      },
    },
  });

  // 2. MAE Comparison
  createOrReplaceChart("chartMae", {
    type: "bar",
    data: {
      labels: modelLabels,
      datasets: [
        {
          label: "Test MAE (INR)",
          data: models.map((m) => Number(m.mae_inr)),
          backgroundColor: ["#0f766e", "#0284c7", "#7c3aed", "#64748b"],
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (ctx) => `MAE: ₹${ctx.parsed.y.toFixed(2)}` } },
      },
      scales: {
        y: { beginAtZero: true, ticks: { callback: formatInrTick } },
      },
    },
  });

  // 3. RMSE Comparison
  createOrReplaceChart("chartRmse", {
    type: "bar",
    data: {
      labels: modelLabels,
      datasets: [
        {
          label: "Test RMSE (INR)",
          data: models.map((m) => Number(m.rmse_inr)),
          backgroundColor: ["#0f766e", "#0284c7", "#7c3aed", "#64748b"],
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (ctx) => `RMSE: ₹${ctx.parsed.y.toFixed(2)}` } },
      },
      scales: {
        y: { beginAtZero: true, ticks: { callback: formatInrTick } },
      },
    },
  });

  // 4. R2 Comparison
  const r2Vals = models.map((m) => Number(m.r2));
  const minR2 = r2Vals.length ? Math.max(0.9, Math.min(...r2Vals) - 0.01) : 0.95;
  createOrReplaceChart("chartR2", {
    type: "bar",
    data: {
      labels: modelLabels,
      datasets: [
        {
          label: "Test R²",
          data: r2Vals,
          backgroundColor: ["#0f766e", "#0284c7", "#7c3aed", "#64748b"],
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (ctx) => `R²: ${ctx.parsed.y.toFixed(6)}` } },
      },
      scales: {
        y: { min: Number(minR2.toFixed(3)), max: 1.0 },
      },
    },
  });

  // 5. Top 10 Feature Importances (Horizontal Bar)
  const top10 = (insights.top_feature_importance || []).slice(0, 10);
  createOrReplaceChart("chartFeatureImportance", {
    type: "bar",
    data: {
      labels: top10.map((f) => String(f.transformed_feature)),
      datasets: [
        {
          label: "Validation RMSE Increase (INR)",
          data: top10.map((f) => Number(f.importance_rmse_increase)),
          backgroundColor: top10.map((f) =>
            f.feature_origin === "engineered" ? "#f59e0b" : "#0284c7"
          ),
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const row = top10[ctx.dataIndex];
              return `${row.feature_origin} (${row.encoding_type}): +${formatInrTick(
                ctx.parsed.x.toFixed(2)
              )} RMSE`;
            },
          },
        },
      },
      scales: {
        x: { beginAtZero: true, ticks: { callback: formatInrTick } },
      },
    },
  });

  // 6. Cabin-Class Error Comparison
  const cabinRows = insights.cabin_class_errors || [];
  createOrReplaceChart("chartCabinErrors", {
    type: "bar",
    data: {
      labels: cabinRows.map((r) => String(r.segment_value)),
      datasets: [
        {
          label: "MAE (INR)",
          data: cabinRows.map((r) => Number(r.mae_inr)),
          backgroundColor: "#0ea5e9",
          borderRadius: 6,
        },
        {
          label: "RMSE (INR)",
          data: cabinRows.map((r) => Number(r.rmse_inr)),
          backgroundColor: "#0f766e",
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        tooltip: {
          callbacks: { label: (ctx) => `${ctx.dataset.label}: ${formatInrTick(ctx.parsed.y)}` },
        },
      },
      scales: { y: { beginAtZero: true, ticks: { callback: formatInrTick } } },
    },
  });

  // 7. Airline-Level Error Comparison
  const airlineRows = insights.airline_errors || [];
  createOrReplaceChart("chartAirlineErrors", {
    type: "bar",
    data: {
      labels: airlineRows.map((r) => String(r.segment_value)),
      datasets: [
        {
          label: "MAE (INR)",
          data: airlineRows.map((r) => Number(r.mae_inr)),
          backgroundColor: "#0ea5e9",
          borderRadius: 6,
        },
        {
          label: "RMSE (INR)",
          data: airlineRows.map((r) => Number(r.rmse_inr)),
          backgroundColor: "#0f766e",
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        tooltip: {
          callbacks: { label: (ctx) => `${ctx.dataset.label}: ${formatInrTick(ctx.parsed.y)}` },
        },
      },
      scales: { y: { beginAtZero: true, ticks: { callback: formatInrTick } } },
    },
  });

  // 8. Fare-Bracket Error Analysis
  const bracketRows = insights.fare_bracket_errors || [];
  createOrReplaceChart("chartFareBrackets", {
    type: "bar",
    data: {
      labels: bracketRows.map((r) => `₹${r.segment_value}`),
      datasets: [
        {
          label: "MAE (INR)",
          data: bracketRows.map((r) => Number(r.mae_inr)),
          backgroundColor: "#0284c7",
          borderRadius: 6,
        },
        {
          label: "RMSE (INR)",
          data: bracketRows.map((r) => Number(r.rmse_inr)),
          backgroundColor: "#b45309",
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        tooltip: {
          callbacks: { label: (ctx) => `${ctx.dataset.label}: ${formatInrTick(ctx.parsed.y)}` },
        },
      },
      scales: { y: { beginAtZero: true, ticks: { callback: formatInrTick } } },
    },
  });
}

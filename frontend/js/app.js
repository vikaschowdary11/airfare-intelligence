import {
  API_BASE_URL,
  fetchHealth,
  fetchInsights,
  fetchMetadata,
  predictBatchFares,
  predictSingleFare,
} from "./api.js";
import { renderAllInsightsCharts } from "./charts.js";

const STOP_LABELS = {
  zero: "Non-stop (zero)",
  one: "1 Stop (one)",
  two_or_more: "2+ Stops (two_or_more)",
};

const state = {
  metadata: null,
  insights: null,
  isPredicting: false,
  isBatchRunning: false,
  batchQueue: [],
};

const els = {
  navToggle: document.getElementById("navToggle"),
  navMenu: document.getElementById("navMenu"),
  apiStatusPill: document.getElementById("apiStatusPill"),
  apiStatusText: document.getElementById("apiStatusText"),
  globalBanner: document.getElementById("globalBanner"),

  heroModelTag: document.getElementById("heroModelTag"),
  heroMae: document.getElementById("heroMae"),
  heroRmse: document.getElementById("heroRmse"),
  heroR2: document.getElementById("heroR2"),
  heroSamples: document.getElementById("heroSamples"),

  form: document.getElementById("predictionForm"),
  airline: document.getElementById("airline"),
  travelClass: document.getElementById("travelClass"),
  sourceCity: document.getElementById("sourceCity"),
  destinationCity: document.getElementById("destinationCity"),
  departureTime: document.getElementById("departureTime"),
  arrivalTime: document.getElementById("arrivalTime"),
  stops: document.getElementById("stops"),
  duration: document.getElementById("duration"),
  daysLeft: document.getElementById("daysLeft"),
  durationHint: document.getElementById("durationHint"),
  daysLeftHint: document.getElementById("daysLeftHint"),
  swapCitiesBtn: document.getElementById("swapCitiesBtn"),
  presetEconomyBtn: document.getElementById("presetEconomyBtn"),
  presetBusinessBtn: document.getElementById("presetBusinessBtn"),
  predictBtn: document.getElementById("predictBtn"),
  predictSpinner: document.getElementById("predictSpinner"),
  predictBtnText: document.getElementById("predictBtnText"),
  addToBatchBtn: document.getElementById("addToBatchBtn"),
  resetFormBtn: document.getElementById("resetFormBtn"),

  resultEmpty: document.getElementById("resultEmpty"),
  resultLoading: document.getElementById("resultLoading"),
  resultError: document.getElementById("resultError"),
  resultErrorText: document.getElementById("resultErrorText"),
  resultContent: document.getElementById("resultContent"),
  resStatusBadge: document.getElementById("resStatusBadge"),
  resModelVersion: document.getElementById("resModelVersion"),
  resPrice: document.getElementById("resPrice"),
  resAirline: document.getElementById("resAirline"),
  resRoute: document.getElementById("resRoute"),
  resClass: document.getElementById("resClass"),
  resStops: document.getElementById("resStops"),
  resDuration: document.getElementById("resDuration"),
  resBooking: document.getElementById("resBooking"),
  resAdvisoryBox: document.getElementById("resAdvisoryBox"),
  resAdvisoryTitle: document.getElementById("resAdvisoryTitle"),
  resAdvisoryText: document.getElementById("resAdvisoryText"),

  loadSampleBatchBtn: document.getElementById("loadSampleBatchBtn"),
  clearBatchBtn: document.getElementById("clearBatchBtn"),
  runBatchBtn: document.getElementById("runBatchBtn"),
  batchSpinner: document.getElementById("batchSpinner"),
  batchQueueCount: document.getElementById("batchQueueCount"),
  batchSummaryBar: document.getElementById("batchSummaryBar"),
  batchTableBody: document.getElementById("batchTableBody"),

  refreshInsightsBtn: document.getElementById("refreshInsightsBtn"),
  analyticsFallback: document.getElementById("analyticsFallback"),
  kpiMae: document.getElementById("kpiMae"),
  kpiRmse: document.getElementById("kpiRmse"),
  kpiR2: document.getElementById("kpiR2"),
  kpiSamples: document.getElementById("kpiSamples"),

  specModelType: document.getElementById("specModelType"),
  specEstimators: document.getElementById("specEstimators"),
  specMaxDepth: document.getElementById("specMaxDepth"),
  specMinSplit: document.getElementById("specMinSplit"),
  specMinLeaf: document.getElementById("specMinLeaf"),
  specMaxFeatures: document.getElementById("specMaxFeatures"),
  specDurationConv: document.getElementById("specDurationConv"),
  specLastMinute: document.getElementById("specLastMinute"),
  specSizeMb: document.getElementById("specSizeMb"),
  specEvalSummary: document.getElementById("specEvalSummary"),
};

function formatInr(amount) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(Number(amount));
}

function showBanner(message, isError = false) {
  els.globalBanner.textContent = message;
  els.globalBanner.classList.remove("hidden", "error");
  if (isError) {
    els.globalBanner.classList.add("error");
  }
}

function hideBanner() {
  els.globalBanner.classList.add("hidden");
  els.globalBanner.textContent = "";
}

function populateSelect(selectEl, options, labelMap = null, placeholder = "Select an option") {
  const fragment = document.createDocumentFragment();
  const placeholderOpt = document.createElement("option");
  placeholderOpt.value = "";
  placeholderOpt.textContent = placeholder;
  fragment.appendChild(placeholderOpt);

  options.forEach((optVal) => {
    const opt = document.createElement("option");
    opt.value = optVal;
    opt.textContent = labelMap && labelMap[optVal] ? labelMap[optVal] : optVal.replace(/_/g, " ");
    fragment.appendChild(opt);
  });
  selectEl.replaceChildren(fragment);
}

function setFieldError(fieldName, message) {
  const errEl = document.getElementById(`err-${fieldName}`);
  const inputEl = els.form.querySelector(`[name="${fieldName}"]`);
  const wrapper = inputEl ? inputEl.closest(".field") : null;
  if (errEl) {
    errEl.textContent = message || "";
  }
  if (wrapper) {
    wrapper.classList.toggle("has-error", Boolean(message));
  }
}

function clearAllFieldErrors() {
  [
    "airline",
    "class",
    "source_city",
    "destination_city",
    "departure_time",
    "arrival_time",
    "stops",
    "duration",
    "days_left",
  ].forEach((name) => setFieldError(name, ""));
}

function readFormPayload() {
  return {
    airline: els.airline.value.trim(),
    source_city: els.sourceCity.value.trim(),
    departure_time: els.departureTime.value.trim(),
    stops: els.stops.value.trim(),
    arrival_time: els.arrivalTime.value.trim(),
    destination_city: els.destinationCity.value.trim(),
    class: els.travelClass.value.trim(),
    duration: Number(els.duration.value),
    days_left: Number(els.daysLeft.value),
  };
}

function validatePayload(payload) {
  clearAllFieldErrors();
  let valid = true;

  const meta = state.metadata;
  const checkCategory = (key, val, allowed, label) => {
    if (!val) {
      setFieldError(key, `${label} is required.`);
      valid = false;
      return;
    }
    if (Array.isArray(allowed) && allowed.length && !allowed.includes(val)) {
      setFieldError(key, `Selected ${label.toLowerCase()} is not supported.`);
      valid = false;
    }
  };

  checkCategory("airline", payload.airline, meta?.supported_airlines, "Airline");
  checkCategory("class", payload.class, meta?.supported_travel_classes, "Travel class");
  checkCategory("source_city", payload.source_city, meta?.supported_cities, "Source city");
  checkCategory("destination_city", payload.destination_city, meta?.supported_cities, "Destination city");
  checkCategory("departure_time", payload.departure_time, meta?.departure_time_categories, "Departure time");
  checkCategory("arrival_time", payload.arrival_time, meta?.arrival_time_categories, "Arrival time");
  checkCategory("stops", payload.stops, meta?.supported_stops, "Stops");

  if (payload.source_city && payload.destination_city && payload.source_city === payload.destination_city) {
    setFieldError("destination_city", "Destination city must differ from source city.");
    valid = false;
  }

  if (!els.duration.value.trim() || !Number.isFinite(payload.duration) || payload.duration <= 0 || payload.duration > 72) {
    setFieldError("duration", "Enter a duration between 0.01 and 72.0 decimal hours.");
    valid = false;
  }

  if (
    !els.daysLeft.value.trim() ||
    !Number.isInteger(payload.days_left) ||
    payload.days_left < 1 ||
    payload.days_left > 365
  ) {
    setFieldError("days_left", "Enter a whole number of days from 1 to 365.");
    valid = false;
  }

  return valid;
}

function updateLiveInputHints() {
  const durVal = Number(els.duration.value);
  if (Number.isFinite(durVal) && durVal > 0) {
    const mins = (durVal * 60).toFixed(1);
    els.durationHint.textContent = `Converted inside pipeline: ${mins} minutes (training range 0.83–47.75h)`;
  } else {
    els.durationHint.textContent = "Training range: 0.83–47.75 hrs";
  }

  const daysVal = Number(els.daysLeft.value);
  if (Number.isInteger(daysVal) && daysVal >= 1) {
    els.daysLeftHint.textContent =
      daysVal <= 7
        ? `Last-minute window (≤ 7 days): ${daysVal} day(s) before departure`
        : `Standard booking window: ${daysVal} days before departure`;
  } else {
    els.daysLeftHint.textContent = "Training range: 1–49 days (≤ 7d = last-minute)";
  }
}

function setResultView(mode) {
  [els.resultEmpty, els.resultLoading, els.resultError, els.resultContent].forEach((node) =>
    node.classList.add("hidden")
  );
  if (mode === "empty") els.resultEmpty.classList.remove("hidden");
  if (mode === "loading") els.resultLoading.classList.remove("hidden");
  if (mode === "error") els.resultError.classList.remove("hidden");
  if (mode === "content") els.resultContent.classList.remove("hidden");
}

function renderPredictionResult(payload, response) {
  els.resStatusBadge.textContent = response.status;
  els.resModelVersion.textContent = response.model_version;
  els.resPrice.textContent = formatInr(response.predicted_price_inr);
  els.resAirline.textContent = payload.airline.replace(/_/g, " ");
  els.resRoute.textContent = `${payload.source_city} → ${payload.destination_city}`;
  els.resClass.textContent = payload.class;
  els.resStops.textContent = STOP_LABELS[payload.stops] || payload.stops;
  els.resDuration.textContent = `${payload.duration} hrs (${response.duration_minutes} min)`;
  els.resBooking.textContent =
    payload.days_left <= 7
      ? `${payload.days_left} day(s) · Last-Minute`
      : `${payload.days_left} days left`;

  const price = Number(response.predicted_price_inr);
  if (price >= 70000) {
    els.resAdvisoryTitle.textContent = "High-Fare Uncertainty Advisory (> ₹70,000)";
    els.resAdvisoryText.textContent =
      "Historical fares above ₹70,000 show substantially higher dispersion due to sparse upper-tail observations and dynamic airline pricing buckets. Treat this estimate with caution.";
    els.resAdvisoryBox.classList.remove("hidden");
  } else if (payload.class === "Business" && payload.airline === "Vistara") {
    els.resAdvisoryTitle.textContent = "Business-Class Dispersion Note (Vistara Business)";
    els.resAdvisoryText.textContent =
      "Vistara Business itineraries carry wider historical fare dispersion than Economy routes because dynamic cabin fare-bucket jumps are not captured by coarse time bins.";
    els.resAdvisoryBox.classList.remove("hidden");
  } else if (payload.class === "Business") {
    els.resAdvisoryTitle.textContent = "Business-Class Dispersion Note";
    els.resAdvisoryText.textContent =
      "Business-class estimates reflect wider historical price ranges than Economy fares.";
    els.resAdvisoryBox.classList.remove("hidden");
  } else {
    els.resAdvisoryBox.classList.add("hidden");
  }

  setResultView("content");
}

function renderBatchTable(apiResults = null) {
  const queue = state.batchQueue;
  els.batchQueueCount.textContent = String(queue.length);
  els.runBatchBtn.disabled = queue.length === 0 || state.isBatchRunning;

  if (queue.length === 0) {
    const emptyTr = document.createElement("tr");
    emptyTr.className = "empty-row";
    const td = document.createElement("td");
    td.colSpan = 6;
    td.textContent =
      "No scenarios queued yet. Use Add to Batch Queue above or click Load Sample Batch.";
    emptyTr.appendChild(td);
    els.batchTableBody.replaceChildren(emptyTr);
    els.batchSummaryBar.classList.add("hidden");
    return;
  }

  const fragment = document.createDocumentFragment();
  queue.forEach((record, index) => {
    const resItem = apiResults ? apiResults[index] : null;
    const tr = document.createElement("tr");

    const tdIdx = document.createElement("td");
    tdIdx.textContent = String(index + 1);

    const tdDetails = document.createElement("td");
    tdDetails.textContent = `${record.airline || "?"} · ${record.source_city || "?"} → ${
      record.destination_city || "?"
    } · ${record.class || "?"} · ${record.stops || "?"} · ${record.duration ?? "?"}h · ${
      record.days_left ?? "?"
    }d`;

    const tdFare = document.createElement("td");
    tdFare.textContent =
      resItem && resItem.predicted_price_inr !== null && resItem.predicted_price_inr !== undefined
        ? formatInr(resItem.predicted_price_inr)
        : "—";

    const tdStatus = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = "badge-pill";
    if (!resItem) {
      badge.classList.add("badge-queued");
      badge.textContent = "queued";
    } else if (resItem.status === "success") {
      badge.classList.add("badge-success");
      badge.textContent = "success";
    } else {
      badge.classList.add("badge-error");
      badge.textContent = "error";
    }
    tdStatus.appendChild(badge);

    const tdErr = document.createElement("td");
    tdErr.textContent = resItem && resItem.error ? resItem.error : "—";

    const tdAction = document.createElement("td");
    const rmBtn = document.createElement("button");
    rmBtn.type = "button";
    rmBtn.className = "btn btn-ghost btn-sm";
    rmBtn.textContent = "Remove";
    rmBtn.addEventListener("click", () => {
      state.batchQueue.splice(index, 1);
      renderBatchTable(null);
    });
    tdAction.appendChild(rmBtn);

    tr.append(tdIdx, tdDetails, tdFare, tdStatus, tdErr, tdAction);
    fragment.appendChild(tr);
  });

  els.batchTableBody.replaceChildren(fragment);
}

function populateModelInformation(meta, insights) {
  if (meta) {
    const cfg = meta.model_configuration || {};
    const params = cfg.estimator_params || {};
    els.heroModelTag.textContent = meta.model_version;
    els.specModelType.textContent = meta.model_type || "RandomForestRegressor";
    els.specEstimators.textContent = String(params.n_estimators ?? "—");
    els.specMaxDepth.textContent = String(params.max_depth ?? "—");
    els.specMinSplit.textContent = String(params.min_samples_split ?? "—");
    els.specMinLeaf.textContent = String(params.min_samples_leaf ?? "—");
    els.specMaxFeatures.textContent = String(params.max_features ?? "—");
    els.specDurationConv.textContent = cfg.convert_duration_to_minutes ? "Enabled (hrs → min)" : "Disabled";
    els.specLastMinute.textContent = `${cfg.last_minute_threshold_days ?? "—"} days`;
    els.specSizeMb.textContent = cfg.saved_size_mb ? `${cfg.saved_size_mb} MiB` : "—";
  }

  if (insights) {
    els.specEvalSummary.textContent = `Evaluated on ${Number(insights.test_rows).toLocaleString(
      "en-IN"
    )} held-out rows: MAE ${formatInr(insights.test_mae_inr)}, RMSE ${formatInr(
      insights.test_rmse_inr
    )}, R² ${Number(insights.test_r2).toFixed(6)}.`;
  }
}

function populateInsightsUI(insights) {
  const maeText = formatInr(insights.test_mae_inr);
  const rmseText = formatInr(insights.test_rmse_inr);
  const r2Text = Number(insights.test_r2).toFixed(6);
  const samplesText = Number(insights.test_rows).toLocaleString("en-IN");

  els.heroMae.textContent = maeText;
  els.heroRmse.textContent = rmseText;
  els.heroR2.textContent = r2Text;
  els.heroSamples.textContent = samplesText;

  els.kpiMae.textContent = maeText;
  els.kpiRmse.textContent = rmseText;
  els.kpiR2.textContent = r2Text;
  els.kpiSamples.textContent = samplesText;

  try {
    renderAllInsightsCharts(insights);
    els.analyticsFallback.classList.add("hidden");
  } catch (err) {
    els.analyticsFallback.textContent = `Chart rendering failed: ${err.message}`;
    els.analyticsFallback.classList.remove("hidden");
  }
}

function applyPreset(preset) {
  els.airline.value = preset.airline;
  els.travelClass.value = preset.class;
  els.sourceCity.value = preset.source_city;
  els.destinationCity.value = preset.destination_city;
  els.departureTime.value = preset.departure_time;
  els.arrivalTime.value = preset.arrival_time;
  els.stops.value = preset.stops;
  els.duration.value = String(preset.duration);
  els.daysLeft.value = String(preset.days_left);
  clearAllFieldErrors();
  updateLiveInputHints();
}

async function refreshHealth() {
  els.apiStatusPill.classList.remove("status-online", "status-degraded", "status-offline");
  els.apiStatusPill.classList.add("status-checking");
  els.apiStatusText.textContent = "Checking API...";

  try {
    const health = await fetchHealth();
    els.apiStatusPill.classList.remove("status-checking");
    if (health.status === "healthy" && health.model_loaded) {
      els.apiStatusPill.classList.add("status-online");
      els.apiStatusText.textContent = `API Online · ${health.estimator_class || "Ready"}`;
    } else {
      els.apiStatusPill.classList.add("status-degraded");
      els.apiStatusText.textContent = "API Degraded · Model Unavailable";
    }
    return health;
  } catch (err) {
    els.apiStatusPill.classList.remove("status-checking");
    els.apiStatusPill.classList.add("status-offline");
    els.apiStatusText.textContent = "API Offline";
    showBanner(`Backend connection warning (${API_BASE_URL}): ${err.message}`, true);
    return null;
  }
}

async function loadInitialData() {
  hideBanner();
  await refreshHealth();

  try {
    const meta = await fetchMetadata();
    state.metadata = meta;
    populateSelect(els.airline, meta.supported_airlines, null, "Select airline");
    populateSelect(els.travelClass, meta.supported_travel_classes, null, "Select class");
    populateSelect(els.sourceCity, meta.supported_cities, null, "Select source city");
    populateSelect(els.destinationCity, meta.supported_cities, null, "Select destination city");
    populateSelect(els.departureTime, meta.departure_time_categories, null, "Select departure bin");
    populateSelect(els.arrivalTime, meta.arrival_time_categories, null, "Select arrival bin");
    populateSelect(els.stops, meta.supported_stops, STOP_LABELS, "Select stops");

    applyPreset({
      airline: meta.supported_airlines.includes("Vistara") ? "Vistara" : meta.supported_airlines[0],
      source_city: meta.supported_cities.includes("Delhi") ? "Delhi" : meta.supported_cities[0],
      destination_city: meta.supported_cities.includes("Mumbai") ? "Mumbai" : meta.supported_cities[1],
      departure_time: "Morning",
      arrival_time: "Afternoon",
      stops: "zero",
      class: "Economy",
      duration: 2.25,
      days_left: 7,
    });
  } catch (err) {
    showBanner(`Could not load metadata from ${API_BASE_URL}/metadata: ${err.message}`, true);
  }

  try {
    const insights = await fetchInsights();
    state.insights = insights;
    populateInsightsUI(insights);
  } catch (err) {
    els.analyticsFallback.textContent = `Could not load verified analytics from /insights: ${err.message}`;
    els.analyticsFallback.classList.remove("hidden");
  }

  populateModelInformation(state.metadata, state.insights);
}

function wireEvents() {
  els.navToggle.addEventListener("click", () => {
    const isOpen = els.navMenu.classList.toggle("open");
    els.navToggle.setAttribute("aria-expanded", String(isOpen));
  });

  els.navMenu.querySelectorAll(".nav-link").forEach((link) => {
    link.addEventListener("click", () => {
      els.navMenu.querySelectorAll(".nav-link").forEach((item) => item.classList.remove("active"));
      link.classList.add("active");
      els.navMenu.classList.remove("open");
      els.navToggle.setAttribute("aria-expanded", "false");
    });
  });

  els.apiStatusPill.addEventListener("click", () => {
    loadInitialData();
  });

  els.duration.addEventListener("input", updateLiveInputHints);
  els.daysLeft.addEventListener("input", updateLiveInputHints);

  els.swapCitiesBtn.addEventListener("click", () => {
    const src = els.sourceCity.value;
    els.sourceCity.value = els.destinationCity.value;
    els.destinationCity.value = src;
    setFieldError("source_city", "");
    setFieldError("destination_city", "");
  });

  els.presetEconomyBtn.addEventListener("click", () => {
    applyPreset({
      airline: "Vistara",
      source_city: "Delhi",
      destination_city: "Mumbai",
      departure_time: "Morning",
      arrival_time: "Afternoon",
      stops: "zero",
      class: "Economy",
      duration: 2.25,
      days_left: 7,
    });
  });

  els.presetBusinessBtn.addEventListener("click", () => {
    applyPreset({
      airline: "Vistara",
      source_city: "Kolkata",
      destination_city: "Delhi",
      departure_time: "Morning",
      arrival_time: "Night",
      stops: "one",
      class: "Business",
      duration: 13.5,
      days_left: 3,
    });
  });

  els.resetFormBtn.addEventListener("click", () => {
    els.form.reset();
    clearAllFieldErrors();
    updateLiveInputHints();
    setResultView("empty");
  });

  els.form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (state.isPredicting) return;

    const payload = readFormPayload();
    if (!validatePayload(payload)) {
      return;
    }

    state.isPredicting = true;
    els.predictBtn.disabled = true;
    els.predictSpinner.classList.remove("hidden");
    els.predictBtnText.textContent = "Predicting...";
    setResultView("loading");

    try {
      const response = await predictSingleFare(payload);
      renderPredictionResult(payload, response);
    } catch (err) {
      els.resultErrorText.textContent = err.message;
      setResultView("error");
    } finally {
      state.isPredicting = false;
      els.predictBtn.disabled = false;
      els.predictSpinner.classList.add("hidden");
      els.predictBtnText.textContent = "Predict Airfare";
    }
  });

  els.addToBatchBtn.addEventListener("click", () => {
    const payload = readFormPayload();
    if (!validatePayload(payload)) {
      return;
    }
    state.batchQueue.push(payload);
    renderBatchTable(null);
  });

  els.loadSampleBatchBtn.addEventListener("click", () => {
    state.batchQueue = [
      {
        airline: "Indigo",
        source_city: "Delhi",
        departure_time: "Morning",
        stops: "zero",
        arrival_time: "Afternoon",
        destination_city: "Mumbai",
        class: "Economy",
        duration: 2.17,
        days_left: 15,
      },
      {
        airline: "Air_India",
        source_city: "Chennai",
        departure_time: "Early_Morning",
        stops: "one",
        arrival_time: "Night",
        destination_city: "Bangalore",
        class: "Business",
        duration: 14.0,
        days_left: 5,
      },
      {
        airline: "Vistara",
        source_city: "Kolkata",
        departure_time: "Morning",
        stops: "one",
        arrival_time: "Night",
        destination_city: "Delhi",
        class: "Business",
        duration: 13.5,
        days_left: 3,
      },
      {
        airline: "InvalidCarrier",
        source_city: "Delhi",
        departure_time: "Morning",
        stops: "zero",
        arrival_time: "Afternoon",
        destination_city: "Delhi",
        class: "Economy",
        duration: -1,
        days_left: 0,
      },
    ];
    renderBatchTable(null);
  });

  els.clearBatchBtn.addEventListener("click", () => {
    state.batchQueue = [];
    renderBatchTable(null);
  });

  els.runBatchBtn.addEventListener("click", async () => {
    if (state.isBatchRunning || state.batchQueue.length === 0) return;

    state.isBatchRunning = true;
    els.runBatchBtn.disabled = true;
    els.batchSpinner.classList.remove("hidden");

    try {
      const response = await predictBatchFares(state.batchQueue);
      renderBatchTable(response.results);
      els.batchSummaryBar.textContent = `Total: ${response.total_records} | Succeeded: ${response.succeeded} | Failed: ${response.failed} | Processing time: ${response.processing_time_ms} ms | Model: ${response.model_version}`;
      els.batchSummaryBar.classList.remove("hidden");
    } catch (err) {
      showBanner(`Batch prediction failed: ${err.message}`, true);
    } finally {
      state.isBatchRunning = false;
      els.batchSpinner.classList.add("hidden");
      els.runBatchBtn.disabled = state.batchQueue.length === 0;
    }
  });

  els.refreshInsightsBtn.addEventListener("click", async () => {
    try {
      const insights = await fetchInsights();
      state.insights = insights;
      populateInsightsUI(insights);
      populateModelInformation(state.metadata, insights);
    } catch (err) {
      showBanner(`Failed to refresh insights: ${err.message}`, true);
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  wireEvents();
  loadInitialData();
});

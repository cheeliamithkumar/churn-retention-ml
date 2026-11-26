// Scores a customer in the browser using the weights exported by churn/export_web.py.
// Mirrors the Python pipeline: ChurnFeatures -> linear model per fold -> sigmoid calibration -> average.

const ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"];
const BINARY = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"];

export function buildFeatures(c) {
  const f = { ...c };
  f.tenure = Number(c.tenure);
  f.MonthlyCharges = Number(c.MonthlyCharges);
  f.TotalCharges = Number(c.TotalCharges);
  f.SeniorCitizen = Number(c.SeniorCitizen);
  for (const b of BINARY) f[b] = c[b] === "Yes" ? 1 : 0;
  f.n_addon_services = ADDONS.filter((a) => c[a] === "Yes").length;
  f.avg_monthly_spend = f.TotalCharges / Math.max(f.tenure, 1);
  f.charge_drift = f.MonthlyCharges - f.avg_monthly_spend;
  f.is_new_customer = f.tenure <= 6 ? 1 : 0;
  f.auto_payment = String(c.PaymentMethod).includes("automatic") ? 1 : 0;
  f.has_fiber_no_support = c.InternetService === "Fiber optic" && c.TechSupport === "No" ? 1 : 0;
  return f;
}

function linear(parts, f) {
  let z = parts.intercept;
  for (const [k, w] of Object.entries(parts.numeric)) z += w * f[k];
  for (const [col, weights] of Object.entries(parts.categorical)) z += weights[f[col]] ?? 0;
  return z;
}

export function predict(model, customer) {
  const f = buildFeatures(customer);
  const probs = model.folds.map((fold) => 1 / (1 + Math.exp(fold.cal_a * linear(fold, f) + fold.cal_b)));
  return probs.reduce((a, b) => a + b, 0) / probs.length;
}

// Per-input contributions to the log-odds (linear SHAP against the training background),
// with one-hot columns grouped back under the original field.
export function explain(model, customer) {
  const f = buildFeatures(customer);
  const e = model.explain;
  const out = {};
  for (const [k, w] of Object.entries(e.numeric)) out[k] = w * (f[k] - e.numeric_mean[k]);
  for (const [col, weights] of Object.entries(e.categorical)) {
    const expected = Object.entries(e.categorical_freq[col]).reduce((s, [cat, p]) => s + p * (weights[cat] ?? 0), 0);
    out[col] = (weights[f[col]] ?? 0) - expected;
  }
  return out;
}

export function decide(model, p, monthlyCharges) {
  const { offer_cost, offer_success_rate, clv_months } = model.economics;
  const value = p * offer_success_rate * clv_months * monthlyCharges - offer_cost;
  const tier = p >= Math.max(0.5, model.threshold) ? "high" : p >= model.threshold ? "medium" : "low";
  return { target: p >= model.threshold, value, tier };
}

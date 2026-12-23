import React, { useEffect, useState } from "react";

const fields = [
  ["city", "City"], ["make", "Brand"], ["model", "Model"], ["year", "Manufacturing year"],
  ["engine", "Engine capacity (cc)"], ["mileage", "Mileage (km)"], ["body", "Body type"],
  ["assembly", "Assembly"], ["transmission", "Transmission"], ["fuel", "Fuel"],
  ["color", "Color"], ["registered", "Registered in"]
];
const initial = { city: "", make: "", model: "", year: "2015", engine: "1500", mileage: "95000",
  body: "", assembly: "", transmission: "", fuel: "", color: "", registered: "" };
const numeric = ["year", "engine", "mileage"];
const money = value => `Rs. ${Math.round(Number(value)).toLocaleString("en-PK")}`;
const preferred = { city: "Islamabad", make: "Toyota", model: "Corolla", body: "Sedan",
  assembly: "Unknown", transmission: "Automatic", fuel: "Petrol", color: "White", registered: "Islamabad" };

async function request(path, body, signal) {
  const response = await fetch(`/api${path}`, { signal, ...(body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
  } : {}) });
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Check the entered vehicle details.");
  return data;
}

function Range({ interval, price, asking }) {
  if (!interval) return <p>Price range unavailable until the model is calibrated.</p>;
  const marker = asking ?? price;
  const low = Math.min(interval.lower, marker), high = Math.max(interval.upper, marker);
  const pos = n => high === low ? 50 : 100 * (n - low) / (high - low);
  return <section className="range"><h3>Estimated price range</h3>
    <div className="track" aria-hidden="true"><span style={{ left: `${pos(interval.lower)}%`,
      width: `${pos(interval.upper) - pos(interval.lower)}%` }} /><i style={{ left: `${pos(marker)}%` }} /></div>
    <p>{money(interval.lower)} – {money(interval.upper)} · {asking == null ? "Estimate" : "Asking"} {money(marker)}</p>
    <details><summary>How to read this range</summary><p>The green band shows the calibrated range. The marker shows the estimate or asking price.</p></details>
  </section>;
}

function Contributions({ data }) {
  const max = Math.max(1, ...data.contributions.map(item => Math.abs(item.contribution)));
  return <section><h3>SHAP contributions</h3><p>Model baseline {money(data.baseline)}. Contributions add to the estimate, subject to rounding.</p>
    <div className="contributions">{data.contributions.map(item => <div className="contribution" key={item.feature}>
      <span>{item.feature}</span><div className="bar-track" aria-hidden="true"><i className={item.contribution < 0 ? "negative" : "positive"}
        style={{ width: `${Math.abs(item.contribution) / max * 48}%` }} /></div>
      <strong>{item.contribution > 0 ? "+" : item.contribution < 0 ? "−" : ""}{money(Math.abs(item.contribution))}</strong>
    </div>)}</div>
    <details><summary>How to read this chart</summary><p>Positive contributions raise the prediction from the baseline. Negative contributions lower it. These describe the model and do not establish causation.</p></details>
  </section>;
}

export default function App() {
  const [form, setForm] = useState(initial);
  const [options, setOptions] = useState({});
  const [models, setModels] = useState([]);
  const [mode, setMode] = useState("predict");
  const [asking, setAsking] = useState("");
  const [result, setResult] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    request("/options", null, controller.signal).then(data => {
      setOptions(data);
      setForm(current => ({ ...current, ...Object.fromEntries(Object.keys(preferred).filter(key => data[key]?.length)
        .map(key => [key, data[key].includes(preferred[key]) ? preferred[key] : data[key][0]])) }));
    }).catch(err => { if (err.name !== "AbortError") setError(err.message || "Start the valuation API first."); });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!form.make) return;
    const controller = new AbortController();
    request(`/options?make=${encodeURIComponent(form.make)}`, null, controller.signal).then(data => {
      setModels(data.model || []);
      setForm(current => ({ ...current, model: data.model.includes(current.model) ? current.model :
        data.model.includes(preferred.model) ? preferred.model : data.model[0] || "" }));
    }).catch(err => { if (err.name !== "AbortError") setError(err.message); });
    return () => controller.abort();
  }, [form.make]);

  function change(event) {
    const { name, value } = event.target;
    setForm(current => ({ ...current, [name]: value, ...(name === "make" ? { model: "" } : {}) }));
    setResult(null); setExplanation(null); setError("");
  }
  const payload = () => ({ ...form, ...Object.fromEntries(numeric.map(key => [key, Number(form[key])])) });
  async function submit(event) {
    event.preventDefault(); setBusy(true); setError(""); setResult(null); setExplanation(null);
    try {
      const data = mode === "predict" ? await request("/predict", payload()) :
        await request("/evaluate", { car: payload(), asking_price: Number(asking) });
      setResult(data);
    } catch (err) { setError(err.message); } finally { setBusy(false); }
  }
  async function explain() {
    setBusy(true); setError("");
    try { setExplanation(await request("/explain", payload())); }
    catch (err) { setError(err.message); } finally { setBusy(false); }
  }
  function switchMode(next) { setMode(next); setResult(null); setExplanation(null); setError(""); }
  return <main>
    <header><div className="eyebrow">AUTOSENSE · VEHICLE INTELLIGENCE</div><h1>Car valuation</h1>
      <p>Estimate a listing price and explore the model's explanation.</p></header>
    <nav aria-label="Valuation tools"><button className={mode === "predict" ? "selected" : ""} disabled={busy} onClick={() => switchMode("predict")}>Price prediction</button>
      <button className={mode === "seller" ? "selected" : ""} disabled={busy} onClick={() => switchMode("seller")}>Seller evaluation</button></nav>
    <form onSubmit={submit}><h2>Vehicle details</h2><fieldset disabled={busy}><div className="grid">
      {fields.map(([name, label]) => <label key={name}>{label}
        {numeric.includes(name) ? <input name={name} type="number" required value={form[name]} onChange={change}
          min={name === "year" ? 1900 : name === "engine" ? 1 : 0} max={name === "year" ? 2026 : name === "engine" ? 8000 : 899999} /> :
          <select name={name} required value={form[name]} onChange={change}>
            <option value="">Select {label}</option>{(name === "model" ? models : options[name] || []).map(value => <option key={value}>{value}</option>)}
          </select>}
      </label>)}
      {mode === "seller" && <label>Asking price (PKR)<input type="number" min="1" required value={asking} onChange={e => { setAsking(e.target.value); setResult(null); }} /></label>}
    </div><button className="primary" type="submit">{busy ? "Calculating…" : mode === "predict" ? "Estimate price" : "Evaluate asking price"}</button></fieldset></form>
    {error && <p role="alert" className="error">{error}</p>}
    {result && <article><div className="eyebrow">VALUATION RESULT</div><h2>{money(result.predicted_price)}</h2>
      {mode === "seller" ? <><h3>{result.verdict}</h3><p>{result.explanation}</p><p>Difference {money(result.difference)} ({result.difference_percent}%)</p></> :
        result.data_support && <section><h3>Historical data support · {result.data_support.level}</h3>
          <p>{result.data_support.comparable_count.toLocaleString()} comparable listings, {result.data_support.same_city_count.toLocaleString()} in the same city.</p>
          <details><summary>How support is calculated</summary><p>{result.data_support.method} {result.data_support.note}</p></details></section>}
      <Range interval={result.interval} price={result.predicted_price} asking={mode === "seller" ? result.asking_price : undefined} />
      {mode === "predict" && result.interval_coverage_target != null && <p className="muted">Target coverage {Math.round(result.interval_coverage_target * 100)}% on comparable data.</p>}
      {mode === "predict" && <button disabled={busy} onClick={explain}>{busy ? "Working…" : "Explain with SHAP"}</button>}
      {explanation && <Contributions data={explanation} />}
      <p className="muted">Estimates use historical asking prices. Vehicle condition and current demand can affect the final sale price.</p>
    </article>}
  </main>;
}

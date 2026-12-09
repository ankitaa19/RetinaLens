"use client";

import { useEffect, useState } from "react";

const API = process.env.NEXT_PUBLIC_RETINA_API ?? "http://127.0.0.1:8000";
const hosted = API.startsWith("https://");
const grades = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"];
const sections = [
  ["overview", "Overview"], ["screening", "Patient Screening"], ["explainability", "Explainability"],
  ["features", "Feature Engineering"], ["comparison", "Model Comparison"],
  ["evaluation", "Evaluation Dashboard"], ["errors", "Error Analysis"], ["mlops", "MLOps Pipeline"],
  ["governance", "Governance and Compliance"], ["audit", "Audit Logs"],
] as const;
type Section = typeof sections[number][0];
type Payload = Record<string, unknown>;
type DataState = { status: string; data: unknown; message?: string };
type Sample = { id_code: string; age: number | null; hba1c: number | null };
type Quality = { brightness: number; contrast: number; blur: number; flags: string[]; review: boolean };
type Prediction = {
  id: string; model_version: string; grade: number; probabilities: number[]; confidence: number;
  status: string; priority: string; quality: Quality; model_type: string; missing_features: string[];
  explanation_methods: string[];
};

async function request<T>(endpoint: string, body?: FormData): Promise<T> {
  const response = await fetch(API + endpoint, body ? { method: "POST", body } : undefined);
  if (!response.ok) {
    const error = await response.json().catch(() => ({})) as { detail?: string };
    throw new Error(typeof error.detail === "string" ? error.detail : `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

function useArtifact(endpoint: string) {
  const [state, setState] = useState<DataState>({ status: "loading", data: null });
  useEffect(() => {
    let live = true;
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 10_000);
    fetch(API + endpoint, { signal: controller.signal }).then(async (response) => {
      if (!response.ok) throw new Error(`Request failed (${response.status})`);
      return response.json() as Promise<DataState>;
    }).then((value) => { if (live) setState(value); })
      .catch((issue: Error) => {
        if (live) setState({ status: "offline", data: null,
          message: issue.name === "AbortError" ? "The screening API did not respond within 10 seconds; it may be waking up." : "The screening API is unreachable." });
      }).finally(() => window.clearTimeout(timeout));
    return () => { live = false; window.clearTimeout(timeout); controller.abort(); };
  }, [endpoint]);
  return state;
}

function Panel({ title, children }: { title: string; children: React.ReactNode }) {
  return <section className="panel"><h2>{title}</h2>{children}</section>;
}

function Pending({ state, text }: { state: DataState; text: string }) {
  if (state.status === "loading") return <p role="status">Loading verified research evidence…</p>;
  if (state.status === "offline") return <p role="alert">{state.message} Refresh shortly, or verify the configured API service.</p>;
  return <p role="status">{text}</p>;
}

function Bars({ values, labels, percentage = false }: { values: number[]; labels: string[]; percentage?: boolean }) {
  const max = percentage ? 1 : Math.max(1, ...values);
  return <>{values.map((value, index) => <div className="row" key={labels[index]}>
    <span>{labels[index]}</span><div className="track"><div className="fill" style={{ width: `${100 * value / max}%` }} /></div>
    <span>{percentage ? `${(value*100).toFixed(1)}%` : value.toLocaleString()}</span></div>)}</>;
}

const labels: Record<string, string> = {
  qwk: "Quadratic weighted kappa", macro_recall: "Macro recall", macro_f1: "Macro F1",
  weighted_f1: "Weighted F1", referable_recall: "Referable DR recall", ece: "Expected calibration error",
  brier: "Brier score", nll: "Negative log likelihood", model_bytes: "Model size",
  cpu_median_ms: "Candidate CPU median", cpu_p95_ms: "Candidate CPU P95", accuracy: "Accuracy",
  severe_recall: "Severe-grade recall", referable_auc: "Referable DR ROC-AUC", macro_ovr_auc: "Macro ROC-AUC",
  confidence_coverage: "Confidence-only coverage", abstention_rate: "Abstention rate",
  global_mean_absolute_shap: "Mean absolute SHAP contribution", clinical_missing: "Missing simulated values",
};
const percentages = new Set(["accuracy", "macro_recall", "macro_f1", "weighted_f1", "referable_recall", "specificity", "ece", "severe_recall", "referable_auc", "macro_ovr_auc", "confidence_coverage", "abstention_rate", "coverage"]);

function display(value: unknown, key = "") {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") {
    if (key === "model_bytes") return `${(value / 1_000_000).toFixed(1)} MB`;
    if (key.endsWith("_ms")) return `${value.toFixed(2)} ms`;
    if (percentages.has(key)) return `${(value * 100).toFixed(2)}%`;
    return Number.isInteger(value) ? value.toLocaleString() : Math.abs(value) < .001 && value !== 0 ? value.toExponential(2) : value.toFixed(3);
  }
  if (typeof value === "object") return Array.isArray(value) ? `${value.length} values (see chart or advanced evidence)` : "Available in advanced scientific details";
  return String(value);
}

function Details({ data, keys }: { data: Payload; keys: string[] }) {
  return <dl>{keys.map((key) => <div key={key} className="contents"><dt>{labels[key] ?? key.replaceAll("_", " ")}</dt><dd>{display(data[key], key)}</dd></div>)}</dl>;
}

function Table({ rows, columns }: { rows: Payload[]; columns: string[] }) {
  return <div className="table-wrap"><table><thead><tr>{columns.map((key) => <th scope="col" key={key}>{key.replaceAll("_", " ")}</th>)}</tr></thead>
    <tbody>{rows.map((row, index) => <tr key={index}>{columns.map((key) => <td key={key}>{display(row[key], key)}</td>)}</tr>)}</tbody></table></div>;
}

function DataPanel({ endpoint, title, children }: { endpoint: string; title: string; children: (data: unknown) => React.ReactNode }) {
  const state = useArtifact(endpoint);
  return <Panel title={title}>{state.data !== null ? children(state.data) : <Pending state={state} text="Verified research evidence is not included in this environment." />}</Panel>;
}

export default function Page() {
  const [section, setSection] = useState<Section>("overview");
  const dataset = useArtifact("/dataset");
  const model = useArtifact("/model");
  const samples = useArtifact("/samples");
  const [file, setFile] = useState<File>();
  const [preview, setPreview] = useState("");
  const [age, setAge] = useState("");
  const [hba1c, setHba1c] = useState("");
  const [result, setResult] = useState<Prediction>();
  const [quality, setQuality] = useState<Quality>();
  const [explanation, setExplanation] = useState<Payload>();
  const [target, setTarget] = useState(0);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [auditRefresh, setAuditRefresh] = useState(0);
  const [category, setCategory] = useState("");
  const [failureExplanation, setFailureExplanation] = useState<Payload>();

  useEffect(() => {
    const sync = () => {
      const hash = location.hash.slice(1);
      setSection(sections.find(([key]) => key === hash)?.[0] ?? "overview");
    };
    sync();
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, []);

  useEffect(() => {
    if (!file) { setPreview(""); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function clearResult() {
    setResult(undefined);
    setExplanation(undefined);
    setError("");
  }

  function changeImage(next?: File) {
    clearResult();
    setQuality(undefined);
    setFile(next);
  }

  function resetScreening() {
    changeImage(undefined);
    setAge("");
    setHba1c("");
  }

  async function chooseSample(id: string) {
    const row = (samples.data as Sample[] | null)?.find((item) => item.id_code === id);
    if (!row) return;
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${API}/samples/${encodeURIComponent(id)}`);
      if (!response.ok) throw new Error("Validation sample is unavailable.");
      changeImage(new File([await response.blob()], `${id}.png`, { type: "image/png" }));
      setAge(row.age?.toString() ?? "");
      setHba1c(row.hba1c?.toString() ?? "");
    } catch (issue) { setError((issue as Error).message); }
    finally { setBusy(false); }
  }

  async function action(endpoint: string) {
    if (!file) return;
    setBusy(true);
    setError("");
    const body = new FormData();
    body.set("image", file);
    if (age) body.set("age", age);
    if (hba1c) body.set("hba1c", hba1c);
    try {
      if (endpoint === "/quality") setQuality(await request<Quality>(endpoint, body));
      else if (endpoint === "/predict") {
        const screening = await request<Prediction>(endpoint, body);
        setResult(screening);
        setQuality(screening.quality);
        setTarget(screening.grade);
      } else if (result) {
        body.set("grade", String(target));
        body.set("prediction_id", result.id);
        body.set("version", result.model_version);
        setExplanation(await request<Payload>(endpoint, body));
      }
    } catch (issue) { setError((issue as Error).message); }
    finally { setBusy(false); }
  }

  async function recordReview(id: string, status: string) {
    setError("");
    try {
      const response = await fetch(`${API}/audit/${id}/review`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ status }),
      });
      if (!response.ok) throw new Error("Unable to save the review status.");
      setAuditRefresh((value) => value + 1);
    } catch (issue) { setError((issue as Error).message); }
  }

  const stats = dataset.data as Payload | null;
  const counts = stats?.class_counts as Record<string, number> | undefined;
  const modelData = model.data as Payload | null;
  const showExplanation = (data: Payload) => <>
    <p>{display(data.method)} · {grades[Number(data.class)]} {data.model_version ? `· ${display(data.model_version)}` : ""}</p>
    {data.attention_status === "unavailable_empty" && <div className="note" role="status">Attention overlay unavailable. No positive Grad-CAM activation was produced, so no neutral heatmap is shown.</div>}
    <div className="grid-cards">{(["original", "heatmap", "overlay", "explanation"] as const).map((key) =>
      typeof data[key] === "string" && <img key={key} className="preview" src={data[key]} alt={key === "original" ? "Original fundus" : "Retinal attribution"} />)}</div>
    {data.contributions && <Details data={data.contributions as Payload} keys={Object.keys(data.contributions as Payload)} />}
    <Details data={data} keys={["dark_region_activation", "local_r2", "base_value"].filter((key) => key in data)} />
  </>;

  return <div className="shell">
    <aside className="sidebar"><div className="brand"><span className="brand-mark" aria-hidden="true">◎</span>RetinaLens</div>
      <nav aria-label="Dashboard">{sections.map(([key, label]) => <a key={key} href={`#${key}`} onClick={() => setSection(key)} aria-current={section === key ? "page" : undefined}>{label}</a>)}</nav>
    </aside>
    <main>
      <header className="top"><span>Explainable AI Retinal Screening Risk Platform</span><span className="pill">Academic prototype</span></header>
      <div className="hero"><h1>{sections.find(([key]) => key === section)?.[1]}</h1>
        {section === "overview" && <p>Fundus image analysis, simulated clinical features, and reproducible screening experiments.</p>}</div>
      {section === "overview" && <>
        <div className="grid-cards">
          <Panel title="Original dataset"><div className="metric">{stats ? display(stats.pngs) : "—"}</div><p>3,583 eligible images; 79 quarantined after duplicate-label review.</p></Panel>
          <Panel title="Model status"><div className="metric">{modelData ? "Ready" : model.status === "loading" ? "Loading" : model.status === "offline" ? "Offline" : "Unavailable"}</div><p>{modelData ? `${display(modelData.version)} · calibrated imported model` : model.status === "offline" ? "The configured RetinaLens API is not reachable." : "The verified serving model is unavailable in this environment."}</p></Panel>
          <Panel title="Severity grades"><div className="metric">5</div><p>From no retinopathy to proliferative retinopathy</p></Panel>
        </div>
        <Panel title="Eligible-image class distribution">{counts ? <Bars labels={grades} values={grades.map((_, i) => counts[i] ?? 0)} /> : <Pending state={dataset} text="Dataset audit pending." />}</Panel>
        <DataPanel endpoint="/evaluation" title="Held-out evaluation">{(data) => <Details data={(data as Payload).after as Payload} keys={["count", "qwk", "macro_recall", "referable_recall", "ece"]} />}</DataPanel>
        <Panel title="Screening workflow"><p>Upload a fundus image, inspect its quality, then review the model grade, confidence and attribution together.</p><a className="inline" href="#screening">Open Patient Screening</a></Panel>
        <Panel title="Model limitations"><p>Age and HbA1c in this study are simulated independently of grades. Patient-level grouping and external clinical validation remain unavailable.</p></Panel>
      </>}
      {section === "screening" && <>
        {!modelData && <div className="note" role="status">{hosted ? "Live screening is restricted in this hosted academic demonstration; public health-image uploads are disabled." : "Prediction is unavailable until a verified serving model is configured."}</div>}
        <div className="grid-cards">
          <Panel title="Screening inputs"><fieldset disabled={busy} className="grid gap-3">
            <label>Fundus image<input type="file" accept="image/png,image/jpeg" onChange={(event) => changeImage(event.target.files?.[0])} /></label>
            <label>Validation study image<select defaultValue="" onChange={(event) => void chooseSample(event.target.value)}><option value="">Select a non-held-out sample</option>
              {(samples.data as Sample[] | null)?.map((sample, index) => <option key={`${sample.id_code}-${index}`}>{sample.id_code}</option>)}</select></label>
            <label>Age in years<input type="number" min="18" max="100" step="any" value={age} onChange={(event) => { setAge(event.target.value); clearResult(); }} /></label>
            <label>HbA1c (%)<input type="number" min="3" max="18" step="any" value={hba1c} onChange={(event) => { setHba1c(event.target.value); clearResult(); }} /></label>
            <p>Optional experimental/monitoring inputs. The selected image-only model does not use age or HbA1c for its prediction; study values are simulated.</p>
          </fieldset>
          <div className="actions"><button className="secondary" disabled={!file || busy} onClick={() => void action("/quality")}>Assess quality</button>
            <button disabled={!file || busy || !modelData} onClick={() => void action("/predict")}>Run screening</button></div></Panel>
          <Panel title="Image preview">{preview ? <img className="preview" src={preview} alt="Selected fundus image" /> : <p>Select a PNG or JPEG.</p>}</Panel>
        </div>
        {quality && <Panel title="Image quality"><Details data={quality} keys={["brightness", "contrast", "blur", "flags"]} /></Panel>}
        {result && <Panel title="Screening result">
          {result.status === "review" && <div className="note">Human review required. The screening workflow abstained.</div>}
          <h3>{grades[result.grade]}</h3><Bars values={result.probabilities} labels={grades} percentage />
          <p>{result.priority === "referable_model_grade" ? "Referral suggested by the screening model; clinician review remains required." : result.priority === "human_review" ? "Human review is required before any action." : "Routine model grade; this is not a diagnosis."}</p>
          <Details data={result} keys={["model_version", "model_type", "missing_features"]} />
          <button className="secondary" onClick={resetScreening}>Start new screening</button>
          <a className="inline" href="#explainability">Explain this prediction</a>
        </Panel>}
      </>}
      {section === "explainability" && <>
        <Panel title="Prediction attributions">
          <p>Attributions describe model behavior. A clinician must interpret retinal findings independently.</p>
          {result ? <><label>Severity class<select value={target} disabled={busy} onChange={(event) => { setTarget(Number(event.target.value)); setExplanation(undefined); }}>
          {grades.map((label, i) => <option key={label} value={i}>{label}</option>)}</select></label>
          <div className="actions">{result.explanation_methods.map((method) => <button key={method} disabled={busy} onClick={() => void action(`/explain/${method}`)}>{method === "gradcam" ? "Grad-CAM" : method.toUpperCase()}</button>)}</div>
          {explanation && showExplanation(explanation)}</> : <p>Complete a screening run to select an explanation.</p>}</Panel>
        <DataPanel endpoint="/explanations/supplementary" title="Supplementary clinical explanations">{(data) => {
          const summary = data as Payload;
          return <><p>Validation-only evidence from the separate <strong>{display(summary.model_version)}</strong> multimodal candidate. It did not influence the selected image-only ResNet50 Baseline prediction.</p>
            <Details data={summary} keys={["kind", "split", "selection", "global_mean_absolute_shap", "limitations"]} />
            <p>{Array.isArray(summary.cases) ? `${summary.cases.length} fixed validation cases` : "No cases available"}</p></>;
        }}</DataPanel>
      </>}
      {section === "features" && <>
        <Panel title="Dataset audit">{stats ? <><Details data={stats} keys={["eligible", "exclusions", "exact_pairs", "near_pairs", "groups", "patient_grouping"]} /><img className="chart" src={API + "/dataset/chart"} alt="Class, image quality and simulated clinical feature distributions" /></> : <Pending state={dataset} text="Dataset audit pending." />}</Panel>
        {stats && <Panel title="Simulated clinical features"><p>{display(stats.clinical_provenance)}</p>
          <Details data={stats} keys={["clinical_missing"]} />
          <Table rows={Object.entries(stats.clinical_correlation as Record<string, Payload>).map(([feature, values]) => ({ feature, ...values }))} columns={["feature", "age", "hba1c", "diagnosis"]} /></Panel>}
        <Panel title="Preprocessing and leakage prevention"><p>Duplicate groups stay within one split. Training-only flips, rotations and brightness changes are applied after baseline resizing or enhanced crop and CLAHE preprocessing.</p>{stats && <img className="chart" src={API + "/dataset/preprocessing"} alt="Original, baseline resize, crop and CLAHE, and training augmentation" />}</Panel>
      </>}
      {section === "comparison" && <><DataPanel endpoint="/comparison" title="Validation candidates">{(data) =>
        <Table rows={(data as Payload[]).map((row) => ({ ...row, ...(row.config as Payload), ...(row.after as Payload) }))}
          columns={["version", "phase", "baseline", "backbone", "multimodal", "enhanced", "qwk", "macro_recall", "ece", "parameters", "model_bytes", "cpu_median_ms", "cpu_p95_ms"]} />}</DataPanel>
        <DataPanel endpoint="/selection" title="Deployment candidate">{(data) => <Details data={data as Payload}
          keys={["version", "selection", "validation_qwk", "validation_referable_recall", "cpu_p95_ms", "cpu_p95_budget_ms"]} />}</DataPanel></>}
      {section === "evaluation" && <DataPanel endpoint="/evaluation" title="Held-out metrics">{(data) => {
        const report = data as Payload;
        return <><Details data={report} keys={["version", "qwk_group_bootstrap_95", "confidence_coverage"]} />
          <Details data={report.after as Payload} keys={["count", "qwk", "macro_recall", "recall", "precision", "f1", "macro_f1", "weighted_f1", "support", "referable_recall", "specificity"]} />
          <Table rows={["before", "after"].map((phase) => ({ phase, ...(report[phase] as Payload) }))} columns={["phase", "ece", "brier", "nll"]} />
          <img className="chart" src={API + "/evaluation/chart"} alt="Reliability, confidence distributions and confusion matrix" /></>;
      }}</DataPanel>}
      {section === "errors" && <>
        <Panel title="Failure filter"><label>Category<select value={category} onChange={(event) => { setCategory(event.target.value); setFailureExplanation(undefined); }}>
          <option value="">All categories</option>{["false_negative", "false_positive", "adjacent_grade", "large_grade_error", "severe_underestimation", "poor_quality", "low_confidence", "overconfident_error", "outside_training_quality_range", "modality_disagreement", "unavailable_explanation"].map((key) => <option key={key}>{key}</option>)}
        </select></label></Panel>
        <DataPanel key={category} endpoint={`/errors?category=${category}`} title="Failure cases">{(data) => Array.isArray(data) ?
          <><Table rows={data as Payload[]} columns={["sample", "actual", "predicted", "confidence", "categories", "review"]} />
            {(data as Payload[]).flatMap((row) => Object.entries(row.explanations as Record<string, string>).map(([method, name]) =>
              <button className="secondary m-1" key={name} onClick={() => void request<Payload>(`/errors/explanations/${name}`).then(setFailureExplanation).catch((issue: Error) => setError(issue.message))}>{display(row.sample)} · {method}</button>))}
            {failureExplanation && showExplanation(failureExplanation)}</> : <><p>Aggregate-only error evidence is available; individual cases remain private.</p><Details data={(data as Payload).categories as Payload} keys={Object.keys((data as Payload).categories as Payload)} /></>}</DataPanel>
      </>}
      {section === "mlops" && <>
        <Panel title="Dataset and pipeline"><p>Audit → split → train → validate → held-out evaluation → academic review</p>{stats && <Details data={stats} keys={["dataset_version", "seed", "phash_radius"]} />}</Panel>
        <DataPanel endpoint="/experiments" title="Experiment history">{(data) => <Table rows={data as Payload[]} columns={["version", "phase", "device", "seconds"]} />}</DataPanel>
        <DataPanel endpoint="/registry" title="Model registry">{(data) => <Table rows={data as Payload[]} columns={["version", "aliases"]} />}</DataPanel>
        <DataPanel endpoint="/mlops/status" title="Local MLOps status">{(data) => <><Details data={data as Payload} keys={["mlflow_tracking", "runs", "registered_models", "release_lock", "dvc_pipeline", "ci_workflow"]} /><p>MLflow UI: <code>PYTHONPATH=. .venv/bin/mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.sqlite --host 127.0.0.1 --port 5001</code></p></>}</DataPanel>
        <DataPanel endpoint="/monitoring" title="Local monitoring">{(data) => <Details data={data as Payload} keys={["source", "requests", "scored", "errors", "quality_review", "abstention", "median_confidence", "p95_ms", "clinical", "outcome_labels"]} />}</DataPanel>
      </>}
      {section === "governance" && <DataPanel endpoint="/governance" title="Compliance checklist">{(data) =>
        <div className="space-y-3">{String((data as Payload).checklist).split("\n").filter(Boolean).map((line, index) => {
          const link = line.match(/^\[([^\]]+)\]\((https:\/\/[^)]+)\)$/);
          return link ? <p key={index}><a className="inline" href={link[2]}>{link[1]}</a></p> :
            line.startsWith("#") ? <h3 key={index}>{line.replace(/^#+\s*/, "")}</h3> : <p key={index}>{line.replace(/^[-*]\s*/, "")}</p>;
        })}</div>}</DataPanel>}
      {section === "audit" && <><DataPanel key={`audit-records-${auditRefresh}`} endpoint="/audit" title="Recent requests">{(data) => Array.isArray(data) && (data as Payload[]).length ?
        <><Table rows={data as Payload[]} columns={["id", "at", "version", "quality", "status", "confidence", "explanation", "review"]} />
          {(data as Payload[]).filter((row) => row.version && row.review !== "reviewed").map((row) =>
            <div className="actions" key={String(row.id)}><span>{String(row.id)}</span>
              <button className="secondary" onClick={() => void recordReview(String(row.id), "reviewed")}>Mark reviewed</button>
              <button className="secondary" onClick={() => void recordReview(String(row.id), "needs_followup")}>Flag for follow-up</button></div>)}</>
        : <p>{hosted ? "Audit logs and review actions are disabled because Render Free storage is ephemeral." : "No screening requests recorded."}</p>}</DataPanel>
        <DataPanel key={`audit-actions-${auditRefresh}`} endpoint="/audit/actions" title="Operational actions">{(data) => Array.isArray(data) && (data as Payload[]).length ? <Table rows={data as Payload[]} columns={["at", "action", "version", "request_id", "metadata"]} /> : <p>{hosted ? "Operational audit persistence is unavailable in this hosted environment." : "No explanation or review actions recorded."}</p>}</DataPanel></>}
      {busy && <p role="status">Processing request…</p>}
      {error && <p className="note" role="alert">{error}</p>}
    </main>
  </div>;
}

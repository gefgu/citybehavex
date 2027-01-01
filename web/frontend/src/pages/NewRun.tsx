import { FormEvent, useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  cancelJob,
  createJob,
  fetchJob,
  fetchJobs,
  fetchJobTemplates,
  fetchPreflight,
  Job,
  JobTemplate,
  PreflightCheck,
  RunSpec,
} from "../api";

const POLL_MS = 3000;
const NUMBER_FIELDS = [
  ["min_lat", "Min latitude"],
  ["min_lon", "Min longitude"],
  ["max_lat", "Max latitude"],
  ["max_lon", "Max longitude"],
  ["agents", "Agents"],
  ["days", "Days"],
  ["seed", "Random seed"],
] as const;

type Form = Record<string, string>;

function formFrom(template: JobTemplate): Form {
  return Object.fromEntries(
    Object.entries(template.defaults).map(([key, value]) => [key, String(value)]),
  );
}

export function NewRun() {
  const [templates, setTemplates] = useState<JobTemplate[]>([]);
  const [template, setTemplate] = useState("");
  const [form, setForm] = useState<Form>({});
  const [name, setName] = useState("");
  const [checks, setChecks] = useState<PreflightCheck[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selected, setSelected] = useState("");
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState("");

  const report = (reason: unknown) =>
    setError(reason instanceof Error ? reason.message : String(reason));

  useEffect(() => {
    fetchJobTemplates()
      .then((items) => {
        setTemplates(items);
        if (items[0]) {
          setTemplate(items[0].id);
          setForm(formFrom(items[0]));
        }
      })
      .catch(report);
  }, []);

  useEffect(() => {
    if (template) fetchPreflight(template).then(setChecks).catch(report);
  }, [template]);

  const refresh = useCallback(async () => {
    const items = await fetchJobs();
    setJobs(items);
    const current = selected || items[0]?.name;
    setJob(current ? await fetchJob(current) : null);
  }, [selected]);

  useEffect(() => {
    refresh().catch(report);
    const timer = window.setInterval(() => refresh().catch(report), POLL_MS);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const busy = jobs.some((item) => item.status === "queued" || item.status === "running");

  async function submit(event: FormEvent) {
    event.preventDefault();
    setError("");
    const spec = {
      name,
      template,
      city_profile: form.city_profile,
      ...Object.fromEntries(NUMBER_FIELDS.map(([key]) => [key, Number(form[key])])),
    } as RunSpec;
    try {
      await createJob(spec);
      setSelected(name);
      setName("");
    } catch (reason) {
      report(reason);
    }
  }

  return (
    <>
      <h1>New run</h1>
      <p>
        Choose a region and a population. The map is built first and the simulation starts after it.
        The model servers have to be running already.
      </p>

      <ul>
        {checks.map((check) => (
          <li key={check.name}>
            {check.ok ? "✅" : "❌"} {check.name} <small>({check.url})</small>
          </li>
        ))}
      </ul>

      <form className="experiment-edit-form" onSubmit={submit}>
        <label>
          Template
          <select
            value={template}
            onChange={(event) => {
              const next = templates.find((item) => item.id === event.target.value);
              setTemplate(event.target.value);
              if (next) setForm(formFrom(next));
            }}
          >
            {templates.map((item) => (
              <option key={item.id} value={item.id}>
                {item.id}
              </option>
            ))}
          </select>
        </label>
        <label>
          Run name
          <input
            required
            pattern="[a-z0-9][a-z0-9_\-]{0,39}"
            title="Lowercase letters, digits, - and _"
            value={name}
            onChange={(event) => setName(event.target.value)}
          />
        </label>
        {NUMBER_FIELDS.map(([key, label]) => (
          <label key={key}>
            {label}
            <input
              required
              type="number"
              step="any"
              value={form[key] ?? ""}
              onChange={(event) => setForm({ ...form, [key]: event.target.value })}
            />
          </label>
        ))}
        <label>
          City description
          <textarea
            required
            maxLength={1000}
            value={form.city_profile ?? ""}
            onChange={(event) => setForm({ ...form, city_profile: event.target.value })}
          />
        </label>
        <div className="form-actions">
          <button type="submit" className="btn btn-primary" disabled={busy}>
            {busy ? "A run is in progress" : "Build map and run"}
          </button>
        </div>
      </form>

      {error && <p className="inline-error">{error}</p>}

      {job && (
        <section>
          <h2>Progress</h2>
          <label>
            Run
            <select value={job.name} onChange={(event) => setSelected(event.target.value)}>
              {jobs.map((item) => (
                <option key={item.name} value={item.name}>
                  {item.name} ({item.status})
                </option>
              ))}
            </select>
          </label>
          <p>
            <strong>{job.status}</strong>
            {job.status === "running" && job.step ? `: ${job.step}` : ""}
            {job.status === "failed" && job.step ? ` at ${job.step}` : ""}
          </p>
          {job.status === "running" && (
            <button
              type="button"
              className="btn btn-danger"
              onClick={() => cancelJob(job.name).then(refresh).catch(report)}
            >
              Cancel
            </button>
          )}
          {job.status === "done" && (
            <p>
              <Link to={`/experiments/${job.experiment_id}/timeline`}>Replay trajectories</Link>
              {" · "}
              <Link to={`/experiments/${job.experiment_id}/charts`}>Charts</Link>
            </p>
          )}
          <pre style={{ maxHeight: "24rem", overflow: "auto" }}>{job.log}</pre>
        </section>
      )}
    </>
  );
}

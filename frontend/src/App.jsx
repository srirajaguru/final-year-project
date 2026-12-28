import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity, AlertTriangle, ArrowUpRight, Bell, Camera, CheckCircle2,
  ChevronDown, Clock3, FileVideo2, LayoutDashboard, LogOut, Menu,
  Plus, RefreshCw, Search, ShieldCheck, UploadCloud, Video, X, Zap
} from "lucide-react";
import {
  apiRequest, clearStoredAuth, getStoredAuth, loadDashboardData,
  signIn, updateAlert, uploadVideo, getVideoJob, createCamera, updateCamera
} from "./api";

const NAV = [
  { label: "Overview", icon: LayoutDashboard },
  { label: "Video analysis", icon: FileVideo2 },
  { label: "Cameras", icon: Camera },
  { label: "Incidents", icon: Activity },
  { label: "Alerts", icon: Bell }
];

const PAGE_COPY = {
  Overview: ["System overview", "Monitor cameras, review incident activity and track AI-generated alerts."],
  "Video analysis": ["Video analysis", "Upload a recording to run the YOLOv11 and incident-analysis pipeline."],
  Cameras: ["Camera management", "Register and maintain the camera sources in your surveillance system."],
  Incidents: ["Incident history", "Review incident candidates received from the AI processing service."],
  Alerts: ["Alert management", "Acknowledge, review and resolve alerts that require human attention."]
};

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString([], {
    year: "numeric", month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit"
  });
}

function humanize(value) {
  return String(value || "Unknown").toLowerCase().replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function Pill({ value }) {
  const key = String(value || "unknown").toLowerCase().replaceAll("_", "-");
  return <span className={"pill pill-" + key}>{humanize(value)}</span>;
}

function Empty({ icon: Icon = Activity, title, detail }) {
  return <div className="empty"><span><Icon size={21} /></span><strong>{title}</strong><small>{detail}</small></div>;
}

function Login({ onLogin }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(event) {
    event.preventDefault();
    setError("");
    setBusy(true);
    try {
      await onLogin(username.trim(), password);
    } catch (err) {
      setError(err.message || "Unable to sign in.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="login-shell">
      <section className="login-art">
        <div className="login-brand"><span className="brand-mark"><ShieldCheck size={22} /></span><b>SENTINEL <small>/ SMART CCTV</small></b></div>
        <div className="login-message">
          <span className="eyebrow">EDGE AI SURVEILLANCE</span>
          <h1>See more.<br /><em>Respond sooner.</em></h1>
          <p>A unified workspace for camera operations, AI-assisted incident detection and human review.</p>
          <div className="login-features"><span><Video size={16} /> Video intelligence</span><span><Zap size={16} /> Edge AI pipeline</span><span><ShieldCheck size={16} /> Human review</span></div>
        </div>
        <div className="login-footer">SMART CCTV SURVEILLANCE PLATFORM <span>LOCAL DEVELOPMENT</span></div>
      </section>
      <section className="login-panel">
        <form className="login-card" onSubmit={submit}>
          <div className="mobile-brand"><span className="brand-mark"><ShieldCheck size={20} /></span><b>SENTINEL</b></div>
          <span className="eyebrow">SECURE WORKSPACE</span>
          <h2>Welcome back</h2>
          <p className="muted">Sign in with your Django account to access the surveillance dashboard.</p>
          <label>Username<input autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} placeholder="Enter your Django username" required /></label>
          <label>Password<input type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} placeholder="Enter your password" required /></label>
          {error && <div className="error-box">{error}</div>}
          <button className="primary-button login-submit" disabled={busy}>{busy ? "Signing in…" : "Sign in"} <ArrowUpRight size={16} /></button>
          <div className="login-security"><ShieldCheck size={14} /> Uses your existing Django Basic Authentication account.</div>
          <p className="login-note">Development build. Production requires HTTPS and a secure session-based authentication flow.</p>
        </form>
      </section>
    </div>
  );
}

function Sidebar({ page, setPage, onLogout, open, setOpen }) {
  return (
    <>
      {open && <button className="backdrop" aria-label="Close menu" onClick={() => setOpen(false)} />}
      <aside className={"sidebar " + (open ? "sidebar-open" : "")}>
        <div className="sidebar-brand">
          <span className="brand-mark"><ShieldCheck size={22} /></span>
          <div><b>SENTINEL</b><small>SMART CCTV</small></div>
          <button className="sidebar-close" onClick={() => setOpen(false)} aria-label="Close navigation"><X size={18} /></button>
        </div>
        <div className="workspace-label"><i /> LOCAL WORKSPACE <ChevronDown size={13} /></div>
        <div className="nav-caption">WORKSPACE</div>
        <nav>
          {NAV.map((item) => {
            const Icon = item.icon;
            return <button key={item.label} className={"nav-link " + (page === item.label ? "active" : "")} onClick={() => { setPage(item.label); setOpen(false); }}>
              <Icon size={18} /><span>{item.label}</span>{item.label === "Alerts" && <i className="nav-alert-dot" />}
            </button>;
          })}
        </nav>
        <div className="sidebar-bottom">
          <div className="pipeline-chip"><span><Activity size={17} /></span><div><b>AI pipeline</b><small>Connected locally</small></div><i /></div>
          <button className="logout-link" onClick={onLogout}><LogOut size={17} /> Sign out</button>
          <small className="version-label">SENTINEL · PHASE 3</small>
        </div>
      </aside>
    </>
  );
}

function Header({ page, cameraCount, refreshing, onRefresh, onMenu }) {
  const copy = PAGE_COPY[page] || PAGE_COPY.Overview;
  return <header className="header">
    <button className="mobile-menu" onClick={onMenu} aria-label="Open menu"><Menu size={20} /></button>
    <div className="header-title"><div className="breadcrumb">WORKSPACE <span>/</span> {page.toUpperCase()}</div><h1>{copy[0]}</h1><p>{copy[1]}</p></div>
    <div className="header-actions">
      <span className="service-online"><i /> Services online</span>
      <span className="camera-counter"><Camera size={15} /><b>{cameraCount}</b> cameras</span>
      <button className="icon-button" onClick={onRefresh} disabled={refreshing} title="Refresh data"><RefreshCw size={17} className={refreshing ? "spin" : ""} /></button>
      <span className="user-avatar">OP</span>
    </div>
  </header>;
}

function Metric({ icon: Icon, label, value, note, tone }) {
  return <article className="metric-card"><span className={"metric-icon " + tone}><Icon size={19} /></span><small>{label}</small><strong>{value}</strong><em>{note}</em></article>;
}

function Overview({ data, navigate }) {
  const newAlerts = data.alerts.filter((alert) => alert.status === "NEW").length;
  const highSeverity = data.incidents.filter((item) => ["HIGH", "CRITICAL"].includes(item.severity)).length;
  const recent = [...data.incidents].sort((a, b) => new Date(b.created_at || b.occurred_at) - new Date(a.created_at || a.occurred_at)).slice(0, 6);
  const groups = Object.entries(data.incidents.reduce((acc, item) => {
    acc[item.incident_type] = (acc[item.incident_type] || 0) + 1;
    return acc;
  }, {})).sort((a, b) => b[1] - a[1]);

  return <div className="page">
    <section className="hero">
      <div><span className="eyebrow">SURVEILLANCE OVERVIEW</span><h2>Your monitoring workspace</h2><p>Review activity from your connected AI processing pipeline.</p></div>
      <div className="radar"><span className="radar-ring r1" /><span className="radar-ring r2" /><span className="radar-center"><ShieldCheck size={25} /></span><i className="radar-dot d1" /><i className="radar-dot d2" /></div>
    </section>
    <div className="metrics">
      <Metric icon={Camera} label="Registered cameras" value={data.cameras.length} note="Camera records in Django" tone="blue" />
      <Metric icon={Activity} label="Total incidents" value={data.incidents.length} note="AI-generated candidates" tone="purple" />
      <Metric icon={Bell} label="New alerts" value={newAlerts} note="Awaiting acknowledgement" tone="amber" />
      <Metric icon={AlertTriangle} label="High priority" value={highSeverity} note="High or critical severity" tone="red" />
    </div>
    <div className="two-column">
      <section className="panel">
        <div className="panel-heading"><div><h3>Recent incidents</h3><p>Latest activity received by Django</p></div><button className="text-link" onClick={() => navigate("Incidents")}>View all <ArrowUpRight size={14} /></button></div>
        {recent.length === 0 ? <Empty title="No incidents yet" detail="Upload a recording to generate incident candidates." /> :
          <div className="table-scroll"><table><thead><tr><th>INCIDENT</th><th>TRACK ID</th><th>SEVERITY</th><th>RECEIVED</th></tr></thead><tbody>
            {recent.map((item) => <tr key={item.id}><td><b>{humanize(item.incident_type)}</b><small>Incident #{item.id}</small></td><td>#{item.person_track_id ?? "—"}</td><td><Pill value={item.severity} /></td><td>{formatDate(item.occurred_at || item.created_at)}</td></tr>)}
          </tbody></table></div>}
      </section>
      <section className="panel quick-panel">
        <div className="panel-heading"><div><h3>Quick actions</h3><p>Common workspace tasks</p></div></div>
        <button className="quick-action" onClick={() => navigate("Video analysis")}><span className="quick-icon purple"><UploadCloud size={18} /></span><span><b>Analyze a video</b><small>Upload CCTV footage for AI processing</small></span><ArrowUpRight size={15} /></button>
        <button className="quick-action" onClick={() => navigate("Cameras")}><span className="quick-icon blue"><Plus size={18} /></span><span><b>Manage cameras</b><small>Register a camera source</small></span><ArrowUpRight size={15} /></button>
        <button className="quick-action" onClick={() => navigate("Alerts")}><span className="quick-icon amber"><Bell size={18} /></span><span><b>Review alerts</b><small>{newAlerts} new alerts need attention</small></span><ArrowUpRight size={15} /></button>
        <div className="review-note"><ShieldCheck size={17} /><span><b>Human review matters</b><small>AI output is a candidate, not a confirmed emergency.</small></span></div>
      </section>
    </div>
    <div className="two-column lower-grid">
      <section className="panel"><div className="panel-heading"><div><h3>Incident distribution</h3><p>Breakdown by incident type</p></div></div>
        {groups.length === 0 ? <Empty title="Waiting for data" detail="Incident categories will appear here." /> :
          <div className="distribution">{groups.map(([name, count]) => <div key={name}><div className="distribution-label"><span>{humanize(name)}</span><b>{count}</b></div><div className="bar-track"><i style={{ width: (count / data.incidents.length * 100) + "%" }} /></div></div>)}</div>}
      </section>
      <section className="panel"><div className="panel-heading"><div><h3>System components</h3><p>Local development services</p></div><Pill value="online" /></div>
        <div className="component"><span><ShieldCheck size={17} /></span><div><b>Django backend</b><small>REST API · Port 8000</small></div><em>Online</em></div>
        <div className="component"><span><Zap size={17} /></span><div><b>FastAPI AI service</b><small>Video processing · Port 8001</small></div><em>Online</em></div>
        <div className="component"><span><Activity size={17} /></span><div><b>PostgreSQL</b><small>Incident and alert storage</small></div><em>Connected</em></div>
      </section>
    </div>
  </div>;
}

function VideoAnalysis({ onRefresh, cameras }) {
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [pollWarning, setPollWarning] = useState("");
  const [response, setResponse] = useState(null);
  const [job, setJob] = useState(null);
  const [activeJobId, setActiveJobId] = useState(
    () => sessionStorage.getItem("smart-cctv-active-video-job") || ""
  );
  const [selectedCameraId, setSelectedCameraId] = useState("");
  const input = useRef(null);
  const results = response?.results || {};
  const fusion = results.incident_fusion || {};
  const sync = results.backend_sync || {};
  const anomaly = results.learned_anomaly_model || {};
  const artifacts = response?.artifacts || results.artifacts || {};

  useEffect(() => {
    if (!activeJobId) return undefined;

    let cancelled = false;
    let timer;
    let retryCount = 0;

    const poll = async () => {
      try {
        const latest = await getVideoJob(activeJobId);
        if (cancelled) return;

        retryCount = 0;
        setPollWarning("");
        setJob(latest);

        if (latest.status === "completed") {
          sessionStorage.removeItem("smart-cctv-active-video-job");
          setResponse({
            status: "success",
            filename: latest.filename,
            message: "Video processing completed.",
            artifacts: latest.result?.artifacts || {},
            results: latest.result || {},
          });
          setBusy(false);
          setActiveJobId("");
          await onRefresh();
          return;
        }

        if (latest.status === "failed") {
          sessionStorage.removeItem("smart-cctv-active-video-job");
          setError(latest.error || latest.message || "Video processing failed.");
          setBusy(false);
          setActiveJobId("");
          return;
        }

        timer = window.setTimeout(poll, 1400);
      } catch (err) {
        if (cancelled) return;
        retryCount += 1;
        setPollWarning(
          "Connection to the job monitor was interrupted. Retrying automatically."
        );
        timer = window.setTimeout(poll, Math.min(5000, 1200 + retryCount * 700));
      }
    };

    setBusy(true);
    poll();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [activeJobId, onRefresh]);

  async function submit(event) {
    event.preventDefault();
    if (!file || busy) return;

    setBusy(true);
    setUploading(true);
    setError("");
    setPollWarning("");
    setResponse(null);
    setJob(null);

    try {
      const accepted = await uploadVideo(file, selectedCameraId || null);
      if (!accepted?.job_id) {
        throw new Error("The AI service did not return a video job ID.");
      }

      sessionStorage.setItem("smart-cctv-active-video-job", accepted.job_id);
      setJob(accepted);
      setActiveJobId(accepted.job_id);
    } catch (err) {
      setError(err.message || "Unable to submit video for processing.");
      setBusy(false);
    } finally {
      setUploading(false);
    }
  }

  const progress = Math.max(0, Math.min(100, Number(job?.progress) || 0));

  return <div className="page">
    <div className="section-intro"><span><FileVideo2 size={23} /></span><div><h2>Run AI video analysis</h2><p>Upload a CCTV recording. Django queues the job and FastAPI processes it in the background.</p></div></div>
    <div className="analysis-grid">
      <section className="panel"><div className="panel-heading"><div><h3>Video input</h3><p>Choose a local video file to analyze</p></div><small className="step-label">01 / INPUT</small></div>
        <form onSubmit={submit}>
          <label className="camera-select-field">Camera / restricted zone
            <select value={selectedCameraId} disabled={busy} onChange={(e) => setSelectedCameraId(e.target.value)}>
              <option value="">No camera selected (example zone)</option>
              {cameras.filter((camera) => camera.is_active).map((camera) => <option key={camera.id} value={camera.id}>{camera.name} · {camera.location || "Location not set"}</option>)}
            </select>
            <small>Select a camera to apply its saved restricted-zone polygon and associate generated alerts with that camera.</small>
          </label>
          <button type="button" className={"drop-zone " + (file ? "selected" : "")} disabled={busy} onClick={() => input.current?.click()} onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); if (!busy && e.dataTransfer.files?.[0]) setFile(e.dataTransfer.files[0]); }}>
            <span><UploadCloud size={25} /></span><b>{file ? file.name : "Drop your CCTV video here"}</b><small>{file ? (file.size / (1024 * 1024)).toFixed(1) + " MB · Ready to analyze" : "or click to browse from your computer"}</small><em>MP4, AVI, MOV, MKV · Maximum 100 MB</em>
          </button>
          <input ref={input} type="file" accept=".mp4,.avi,.mov,.mkv,video/mp4,video/x-msvideo,video/quicktime" hidden disabled={busy} onChange={(e) => setFile(e.target.files?.[0] || null)} />
          {file && <button type="button" className="remove-file" disabled={busy} onClick={() => { setFile(null); if (input.current) input.current.value = ""; }}><X size={13} /> Remove selected file</button>}
          {error && <div className="error-box">{error}</div>}
          <button className="primary-button analyze-button" disabled={!file || busy || file.size > 100 * 1024 * 1024}>{uploading ? "Uploading video…" : busy ? "Processing in background…" : <><Zap size={16} /> Start AI analysis</>}</button>
          <p className="fine-print">Uploads return immediately after queuing. Keep Django and FastAPI running while the AI worker processes the video.</p>
        </form>
      </section>
      <section className="panel"><div className="panel-heading"><div><h3>Analysis pipeline</h3><p>Processing sequence</p></div><Pill value="ready" /></div>
        <div className="pipeline-list">
          {[
            ["01", "YOLOv11 detection", "Identify people and objects"],
            ["02", "ByteTrack tracking", "Maintain object identities"],
            ["03", "Temporal + spatial analysis", "Analyze movement and zone entry"],
            ["04", "Incident fusion", "Combine candidate signals"],
            ["05", "Vision Transformer", "Extract selected crop and full-frame features"],
            ["06", "MIL anomaly scoring", "Score full-video frames when a trained checkpoint exists"],
            ["07", "Django synchronization", "Store incident and alert records"]
          ].map((step, index) => <div className="pipeline-step" key={step[0]}><span>{step[0]}</span><div><b>{step[1]}</b><small>{step[2]}</small></div>{index < 6 && <i />}</div>)}
        </div>
      </section>
    </div>
    {job && <section className="panel job-progress-panel" aria-live="polite">
      <div className="job-progress-heading">
        <div><span className="eyebrow">BACKGROUND ANALYSIS · {job.job_id}</span><h3>{job.message || "Video job status"}</h3><p>{job.stage || "queued"}{job.frames_processed ? " · " + job.frames_processed.toLocaleString() + (job.total_frames ? " / " + job.total_frames.toLocaleString() + " frames" : " frames processed") : ""}</p></div>
        <Pill value={job.status || "queued"} />
      </div>
      <div className="job-progress-track"><i style={{ width: progress + "%" }} /></div>
      <div className="job-progress-meta"><b>{progress}%</b><span>{job.status === "queued" ? "Waiting for the CPU worker" : job.status === "completed" ? "Analysis finished" : job.status === "failed" ? "Analysis failed" : "Processing video"}</span></div>
      {pollWarning && <div className="job-poll-warning">{pollWarning}</div>}
      {job.error && <div className="error-box">{job.error}</div>}
    </section>}
    {response && <section className="panel result-panel">
      <div className="panel-heading"><div><span className="eyebrow">PROCESSING REPORT</span><h3>{response.filename || "Video analysis completed"}</h3><p>{response.message || "AI processing response"}</p></div><Pill value={response.status || "success"} /></div>
      <div className="result-metrics">
        <div><small>Frames processed</small><b>{results.frames_processed ?? 0}</b></div>
        <div><small>Person detections</small><b>{results.person_detections ?? 0}</b></div>
        <div><small>Tracked objects</small><b>{results.unique_tracked_objects ?? 0}</b></div>
        <div><small>Incident candidates</small><b>{fusion.total_alerts ?? 0}</b></div>
        <div><small>ViT feature samples</small><b>{results.vit_feature_samples ?? 0}</b></div>
      </div>
      <div className="anomaly-model-report">
        <div className="anomaly-model-heading">
          <div>
            <b>Learned video anomaly model</b>
            <small>
              {anomaly.status === "scored"
                ? "UCF-Crime ViT + MIL · full-frame scene scoring"
                : anomaly.status === "checkpoint_missing"
                  ? "No trained checkpoint found. Rule-based signals remain active."
                  : anomaly.message || "Model status unavailable."}
            </small>
          </div>
          <Pill value={anomaly.status === "scored" ? (anomaly.is_anomalous ? "anomalous" : "normal") : (anomaly.status || "inactive")} />
        </div>
        {anomaly.status === "scored" && <div className="anomaly-model-values">
          <div><small>Anomaly score</small><b>{Number(anomaly.video_score).toFixed(3)}</b></div>
          <div><small>Decision threshold</small><b>{Number(anomaly.threshold).toFixed(3)}</b></div>
          <div><small>Frames sampled</small><b>{anomaly.sampled_frame_count ?? results.learned_anomaly_sampled_frames ?? 0}</b></div>
        </div>}
        <p>Score meaning: general NORMAL-versus-ANOMALOUS video screening only. It does not identify a particular crime or emergency type. Human review is required.</p>
      </div>
      <div className="sync-box"><div><CheckCircle2 size={19} /><span><b>Django synchronization</b><small>Uploaded: {sync.uploaded ?? 0} · Duplicates: {sync.duplicates ?? 0} · Failed: {sync.failed ?? 0}</small></span></div><Pill value={sync.failed > 0 ? "failed" : "success"} /></div>
      {sync.error && <div className="error-box">{sync.error}</div>}
      {artifacts.annotated_video_url && <section className="artifact-section">
        <div className="artifact-heading"><div><h4>Annotated video</h4><p>Detections, tracking IDs, movement labels and the example restricted zone.</p></div><a href={artifacts.annotated_video_url} target="_blank" rel="noreferrer">Open video</a></div>
        <video className="annotated-video" src={artifacts.annotated_video_url} controls preload="metadata" playsInline />
      </section>}
      {Array.isArray(artifacts.evidence_images) && artifacts.evidence_images.length > 0 && <section className="artifact-section">
        <div className="artifact-heading"><div><h4>Incident evidence</h4><p>Video frames captured when the analysis generated candidate alerts.</p></div><span>{artifacts.evidence_images.length} image(s)</span></div>
        <div className="evidence-grid">{artifacts.evidence_images.map((item) => <a className="evidence-card" href={item.url} target="_blank" rel="noreferrer" key={item.alert_id}>
          <img src={item.url} alt={"Evidence for " + humanize(item.incident_type)} loading="lazy" />
          <span><b>{humanize(item.incident_type)}</b><small>{item.alert_id} · {Number(item.timestamp || 0).toFixed(2)}s</small></span>
        </a>)}</div>
      </section>}
      {artifacts.report_url && <div className="artifact-report-link"><a href={artifacts.report_url} target="_blank" rel="noreferrer">View complete JSON analysis report</a></div>}
      {Array.isArray(fusion.alerts) && fusion.alerts.length > 0 && <div className="table-scroll result-table"><table><thead><tr><th>ALERT CODE</th><th>INCIDENT TYPE</th><th>SEVERITY</th><th>VIT FEATURES</th></tr></thead><tbody>{fusion.alerts.slice(0, 8).map((alert) => <tr key={alert.alert_id}><td className="mono">{alert.alert_id}</td><td>{humanize(alert.incident_type)}</td><td><Pill value={alert.severity} /></td><td>{alert.vit_features_available ? "768-D embedding" : "Not available"}</td></tr>)}</tbody></table></div>}
      <p className="fine-print"><ShieldCheck size={14} /> ViT embeddings are features, not incident classifications. All candidates require human review.</p>
    </section>}
  </div>;
}

function Cameras({ cameras, onRefresh }) {
  const defaultZone = "[[0.60, 0.30], [0.95, 0.30], [0.95, 0.90], [0.60, 0.90]]";
  const blankForm = {
    name: "", camera_type: "IP_CAMERA", stream_url: "", location: "",
    restricted_zone: defaultZone, is_active: true
  };
  const [showForm, setShowForm] = useState(false);
  const [editingCameraId, setEditingCameraId] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [form, setForm] = useState(blankForm);

  function openCreate() {
    setEditingCameraId(null);
    setForm({ ...blankForm });
    setError("");
    setShowForm((value) => !value);
  }

  function openEdit(camera) {
    setEditingCameraId(camera.id);
    setForm({
      name: camera.name || "",
      camera_type: camera.camera_type || "IP_CAMERA",
      stream_url: camera.stream_url || "",
      location: camera.location || "",
      restricted_zone: JSON.stringify(camera.restricted_zone || [], null, 2),
      is_active: Boolean(camera.is_active),
    });
    setError("");
    setShowForm(true);
  }

  async function submit(event) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      let zone;
      try {
        zone = JSON.parse(form.restricted_zone);
      } catch {
        throw new Error("Restricted zone must be valid JSON containing [x, y] points.");
      }
      const payload = {
        ...form,
        stream_url: form.stream_url || null,
        restricted_zone: zone,
      };
      if (editingCameraId) {
        await updateCamera(editingCameraId, payload);
      } else {
        await createCamera(payload);
      }
      setForm({ ...blankForm });
      setEditingCameraId(null);
      setShowForm(false);
      await onRefresh();
    } catch (err) {
      setError(err.message || "Unable to save camera.");
    } finally {
      setBusy(false);
    }
  }

  return <div className="page">
    <div className="section-toolbar"><div><b>{cameras.length} registered cameras</b><small>Camera records and restricted-zone polygons stored in Django.</small></div><button className="primary-button" onClick={openCreate}><Plus size={16} /> Add camera</button></div>
    {showForm && <section className="panel form-panel"><div className="panel-heading"><div><h3>{editingCameraId ? "Edit camera and zone" : "Register a camera"}</h3><p>Define a camera-specific polygon using normalized image coordinates.</p></div><button className="icon-button" onClick={() => setShowForm(false)}><X size={17} /></button></div>
      <form className="camera-form" onSubmit={submit}>
        <label>Camera name<input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="Main entrance camera" required /></label>
        <label>Camera type<select value={form.camera_type} onChange={(e) => setForm({ ...form, camera_type: e.target.value })}><option value="IP_CAMERA">IP camera</option><option value="WEBCAM">Webcam</option><option value="VIDEO_FILE">Video file</option></select></label>
        <label>Location<input value={form.location} onChange={(e) => setForm({ ...form, location: e.target.value })} placeholder="Main entrance" /></label>
        <label>Stream URL <small>Optional</small><input value={form.stream_url} onChange={(e) => setForm({ ...form, stream_url: e.target.value })} placeholder="rtsp://…" /></label>
        <label className="check-field"><input type="checkbox" checked={form.is_active} onChange={(e) => setForm({ ...form, is_active: e.target.checked })} /> Camera is active</label>
        <label className="form-wide zone-form-field">Restricted zone polygon (JSON)
          <textarea rows={4} value={form.restricted_zone} onChange={(e) => setForm({ ...form, restricted_zone: e.target.value })} spellCheck="false" required />
          <small>Enter 3–20 [x, y] points from 0 to 1. Image origin is top-left; [0, 0] is top-left and [1, 1] is bottom-right.</small>
        </label>
        {error && <div className="error-box form-wide">{error}</div>}
        <div className="form-actions form-wide"><button type="button" className="quiet-button" onClick={() => setShowForm(false)}>Cancel</button><button className="primary-button" disabled={busy}>{busy ? "Saving…" : editingCameraId ? "Save camera" : "Register camera"}</button></div>
      </form>
    </section>}
    <div className="camera-grid">
      {cameras.length === 0 ? <section className="panel full-span"><Empty icon={Camera} title="No cameras registered" detail="Add a camera record to configure its restricted zone." /></section> : cameras.map((camera) => <article className="panel camera-card" key={camera.id}>
        <div className="camera-card-top"><span><Camera size={21} /></span><Pill value={camera.is_active ? "active" : "inactive"} /></div>
        <h3>{camera.name}</h3><p>{camera.location || "Location not specified"}</p>
        <div className="camera-meta"><span>{humanize(camera.camera_type)}</span><b>CAM-{String(camera.id).padStart(3, "0")}</b></div>
        <small className="zone-summary">{Array.isArray(camera.restricted_zone) ? camera.restricted_zone.length : 0} restricted-zone points configured</small>
        {camera.stream_url && <small className="stream-url">{camera.stream_url}</small>}
        <button className="quiet-button camera-edit-button" onClick={() => openEdit(camera)}>Edit camera / zone</button>
      </article>)}
    </div>
    <div className="info-banner"><ShieldCheck size={16} /> Zone coordinates are normalized to the camera frame. The default polygon is an example and must be calibrated to each camera view before operational use.</div>
  </div>;
}

function Incidents({ incidents, cameras }) {
  const [query, setQuery] = useState("");
  const cameraMap = new Map(cameras.map((camera) => [camera.id, camera.name]));
  const filtered = incidents.filter((item) => (
    humanize(item.incident_type) + " " +
    humanize(item.object_class || (item.person_track_id != null ? "person" : "")) + " " +
    item.id + " " + (item.object_track_id ?? item.person_track_id ?? "")
  ).toLowerCase().includes(query.toLowerCase()));

  return <div className="page">
    <div className="section-toolbar"><div><b>{incidents.length} incident records</b><small>AI-generated candidates; confirm through human review.</small></div><div className="search-field"><Search size={16} /><input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search incidents" /></div></div>
    <section className="panel table-panel">{filtered.length === 0 ? <Empty icon={Activity} title="No matching incidents" detail="Try a different search or upload a recording." /> :
      <div className="table-scroll"><table><thead><tr><th>INCIDENT</th><th>CAMERA</th><th>DETECTED OBJECT</th><th>TRACK ID</th><th>SEVERITY</th><th>OCCURRED AT</th><th>CREATED</th></tr></thead><tbody>
        {filtered.map((item) => <tr key={item.id}><td><b>{humanize(item.incident_type)}</b><small>Incident #{item.id}</small></td><td>{cameraMap.get(item.camera) || (item.camera ? "Camera #" + item.camera : "Video upload")}</td><td>{humanize(item.object_class || (item.person_track_id != null ? "person" : "")) || "Scene-level"}</td><td>#{item.object_track_id ?? item.person_track_id ?? "—"}</td><td><Pill value={item.severity} /></td><td>{formatDate(item.occurred_at)}</td><td>{formatDate(item.created_at)}</td></tr>)}
      </tbody></table></div>}
    </section>
  </div>;
}

function Alerts({ alerts, incidents, onRefresh }) {
  const [query, setQuery] = useState("");
  const [updating, setUpdating] = useState(null);
  const [error, setError] = useState("");
  const incidentMap = new Map(incidents.map((item) => [item.id, item]));
  const filtered = alerts.filter((alert) => {
    const incident = incidentMap.get(alert.incident);
    return (String(alert.alert_code) + " " + humanize(incident?.incident_type) + " " + alert.status).toLowerCase().includes(query.toLowerCase());
  });

  async function changeStatus(id, status) {
    setUpdating(id); setError("");
    try {
      await updateAlert(id, status);
      await onRefresh();
    } catch (err) {
      setError(err.message || "Unable to update alert.");
    } finally {
      setUpdating(null);
    }
  }

  return <div className="page">
    <div className="section-toolbar"><div><b>{alerts.length} alert records</b><small>Review status is managed in Django.</small></div><div className="search-field"><Search size={16} /><input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search alerts" /></div></div>
    {error && <div className="error-box">{error}</div>}
    <section className="panel table-panel">{filtered.length === 0 ? <Empty icon={Bell} title="No matching alerts" detail="Alerts will appear here after AI processing." /> :
      <div className="table-scroll"><table><thead><tr><th>ALERT CODE</th><th>INCIDENT</th><th>EVIDENCE</th><th>SEVERITY</th><th>REVIEW STATUS</th><th>CREATED</th><th>UPDATE STATUS</th></tr></thead><tbody>
        {filtered.map((alert) => {
          const incident = incidentMap.get(alert.incident);
          return <tr key={alert.id}>
            <td className="mono">{alert.alert_code}</td>
            <td>{humanize(incident?.incident_type)}</td>
            <td>
              {incident?.evidence_image_url
                ? <a className="alert-evidence-link" href={incident.evidence_image_url} target="_blank" rel="noreferrer" title="Open incident evidence">
                    <img className="alert-evidence-thumb" src={incident.evidence_image_url} alt={"Evidence for " + humanize(incident.incident_type)} loading="lazy" />
                  </a>
                : <span className="alert-no-evidence">Not captured</span>}
            </td>
            <td><Pill value={incident?.severity} /></td>
            <td><Pill value={alert.status} /></td>
            <td>{formatDate(alert.created_at)}</td>
            <td><select className="status-select" value={alert.status} disabled={updating === alert.id} onChange={(e) => changeStatus(alert.id, e.target.value)}><option value="NEW">New</option><option value="ACKNOWLEDGED">Acknowledged</option><option value="RESOLVED">Resolved</option></select></td>
          </tr>;
        })}
      </tbody></table></div>}
    </section>
    <div className="info-banner"><ShieldCheck size={16} /> Updating an alert changes its review status. It does not confirm the underlying incident.</div>
  </div>;
}

export default function App() {
  const [authenticated, setAuthenticated] = useState(Boolean(getStoredAuth()));
  const [page, setPage] = useState("Overview");
  const [data, setData] = useState({ cameras: [], incidents: [], alerts: [] });
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");
  const [menuOpen, setMenuOpen] = useState(false);

  const refresh = useCallback(async () => {
    if (!authenticated) return;
    setRefreshing(true);
    try {
      const next = await loadDashboardData();
      setData(next);
      setError("");
    } catch (err) {
      setError(err.message || "Unable to load dashboard data.");
      if (String(err.message).includes("HTTP 401")) {
        clearStoredAuth();
        setAuthenticated(false);
      }
    } finally {
      setRefreshing(false);
    }
  }, [authenticated]);

  useEffect(() => {
    if (!authenticated) return undefined;
    refresh();
    const timer = window.setInterval(refresh, 20000);
    return () => window.clearInterval(timer);
  }, [authenticated, refresh]);

  async function handleLogin(username, password) {
    await signIn(username, password);
    setAuthenticated(true);
    setPage("Overview");
    setError("");
  }

  function logout() {
    clearStoredAuth();
    setAuthenticated(false);
    setData({ cameras: [], incidents: [], alerts: [] });
    setPage("Overview");
    setError("");
  }

  if (!authenticated) return <Login onLogin={handleLogin} />;

  return <div className="app-shell">
    <Sidebar page={page} setPage={setPage} onLogout={logout} open={menuOpen} setOpen={setMenuOpen} />
    <main className="main-area">
      <Header page={page} cameraCount={data.cameras.length} refreshing={refreshing} onRefresh={refresh} onMenu={() => setMenuOpen(true)} />
      {error && <div className="global-error"><AlertTriangle size={16} /> {error} <button onClick={refresh}>Retry</button></div>}
      {page === "Overview" && <Overview data={data} navigate={setPage} />}
      {page === "Video analysis" && <VideoAnalysis onRefresh={refresh} cameras={data.cameras} />}
      {page === "Cameras" && <Cameras cameras={data.cameras} onRefresh={refresh} />}
      {page === "Incidents" && <Incidents incidents={data.incidents} cameras={data.cameras} />}
      {page === "Alerts" && <Alerts alerts={data.alerts} incidents={data.incidents} onRefresh={refresh} />}
      <footer className="app-footer"><span>SENTINEL SMART CCTV · EDGE AI SURVEILLANCE</span><span>Local development build · Phase 3</span></footer>
    </main>
  </div>;
}
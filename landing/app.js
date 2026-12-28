/**
 * SmartHire — Classical ML Web Application Controller (Zero Login)
 * Connects the multi-view UI directly to FastAPI /api/v1 endpoints.
 */
(function () {
  "use strict";

  const CONFIG = window.SMART_HIRE_CONTENT || {};
  const API_BASE =
    window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";
  const STORAGE_ANALYSIS_KEY = "smarthire_saved_analysis_v1";
  const STORAGE_SAVED_JOBS_KEY = "smarthire_saved_jobs_v1";

  const state = {
    route: "/",
    workspaceStarted: false,
    uploadCategory: "pdf", // "pdf" | "word" | "text"
    inputMode: "upload", // "upload" | "sample"
    selectedFile: null,
    pendingChanged: false,
    samples: [],
    analysis: null,
    resumeText: "",
    // Jobs view state
    facetsLoaded: false,
    facets: { categories: [], clusters: [], total_jobs: 24918 },
    jobs: [],
    jobsTotalMatched: 0,
    jobsTotalCorpus: 24918,
    jobsOffset: 0,
    jobsLimit: 24,
    jobsRanked: false,
    browseAllMode: false,
    savedOnly: false,
    savedJobs: {},
    jobFilters: {
      q: "",
      title: "",
      location: "",
      experience: "All",
      category: "All",
      cluster_id: -1
    },
    // Skill gap view state
    sgMode: "category",
    sgTarget: "Data Science",
    sgJobIndex: null,
    sgSkills: [],
    sgInitializedFromResume: false,
    sgData: null,
    // About / clusters view state
    clustersData: null,
    highlightedCluster: null
  };

  let toastTimer = null;
  let searchDebounce = null;

  /* ---------- Utilities ---------- */
  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg) {
    const toast = document.getElementById("app-toast");
    const msgEl = document.getElementById("app-toast-msg");
    if (!toast || !msgEl) return;
    msgEl.textContent = msg;
    toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toast.hidden = true;
    }, 3600);
  }

  function formatCategoryName(raw) {
    const s = String(raw || "").trim();
    if (!s) return "General";
    if (s === s.toUpperCase() && s.includes("-")) {
      return s
        .split("-")
        .map((w) => (w.length <= 2 ? w : w.charAt(0) + w.slice(1).toLowerCase()))
        .join(" ");
    }
    return s;
  }

  function cleanClusterLabel(raw) {
    const text = String(raw || "").trim();
    if (text.includes(": ") && text.split(": ", 1)[0].startsWith("C")) {
      return text.split(": ").slice(1).join(": ").trim();
    }
    return text || "General Career Track";
  }

  function getInitials(title) {
    const words = String(title || "Job").trim().split(/\s+/).filter(Boolean);
    if (words.length >= 2) {
      return (words[0][0] + words[1][0]).toUpperCase();
    }
    return String(title || "J").slice(0, 2).toUpperCase();
  }

  async function apiJson(path, options = {}) {
    const res = await fetch(`${API_BASE}${path}`, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(
        (data && data.detail && data.detail.message) ||
          (typeof data.detail === "string" ? data.detail : `Request failed (${res.status})`)
      );
      err.detail = data.detail;
      throw err;
    }
    return data;
  }

  function persistAnalysis(analysis, resumeText) {
    state.analysis = analysis;
    state.resumeText = resumeText || "";
    try {
      localStorage.setItem(
        STORAGE_ANALYSIS_KEY,
        JSON.stringify({ analysis, resumeText: state.resumeText })
      );
    } catch (_) {}
  }

  function clearSavedAnalysis() {
    state.analysis = null;
    state.resumeText = "";
    state.sgInitializedFromResume = false;
    try {
      localStorage.removeItem(STORAGE_ANALYSIS_KEY);
    } catch (_) {}
  }

  function loadPersistedState() {
    try {
      const raw = localStorage.getItem(STORAGE_ANALYSIS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && parsed.analysis) {
          state.analysis = parsed.analysis;
          state.resumeText = parsed.resumeText || parsed.analysis.extracted_text || "";
          const skills = parsed.analysis.profile?.technical_skills || [];
          if (skills.length) {
            state.sgSkills = [...skills];
            state.sgInitializedFromResume = true;
          }
          if (parsed.analysis.predicted_category) {
            state.sgTarget = formatCategoryName(parsed.analysis.predicted_category);
          }
        }
      }
      const savedRaw = localStorage.getItem(STORAGE_SAVED_JOBS_KEY);
      if (savedRaw) {
        state.savedJobs = JSON.parse(savedRaw) || {};
      }
    } catch (_) {}
  }

  function persistSavedJobs() {
    try {
      localStorage.setItem(STORAGE_SAVED_JOBS_KEY, JSON.stringify(state.savedJobs));
    } catch (_) {}
    updateSavedCounter();
  }

  function updateSavedCounter() {
    const el = document.getElementById("saved-jobs-count");
    if (el) el.textContent = String(Object.keys(state.savedJobs).length);
  }

  /* ---------- Routing ---------- */
  const VALID_ROUTES = ["/", "/analyzer", "/jobs", "/skill-gap", "/about"];

  function normalizeRoute(pathname) {
    const p = (pathname || "/").replace(/\/+$/, "") || "/";
    return VALID_ROUTES.includes(p) ? p : "/";
  }

  function navigateTo(route, opts = {}) {
    const clean = normalizeRoute(route);
    state.route = clean;
    if (clean !== "/") {
      state.workspaceStarted = true;
    }
    document.body.classList.toggle("is-home-locked", clean === "/" && !state.workspaceStarted);
    if (!opts.skipHistory && window.location.protocol !== "file:") {
      const targetUrl = opts.hash ? `${clean}#${opts.hash}` : clean;
      window.history.pushState({ route: clean }, "", targetUrl);
    }

    document.querySelectorAll(".page-view").forEach((sec) => {
      sec.hidden = sec.getAttribute("data-view") !== clean;
    });

    document.querySelectorAll("[data-route]").forEach((link) => {
      const isNav = link.classList.contains("nav-link") || link.classList.contains("mobile-nav-link");
      if (isNav) {
        link.classList.toggle("is-active", link.getAttribute("data-route") === clean);
      }
    });

    const mobileMenu = document.getElementById("mobile-menu");
    const mobileToggle = document.getElementById("mobile-menu-toggle");
    if (mobileMenu && !mobileMenu.hidden) {
      mobileMenu.hidden = true;
      if (mobileToggle) mobileToggle.setAttribute("aria-expanded", "false");
    }

    if (opts.scrollId) {
      setTimeout(() => {
        document.getElementById(opts.scrollId)?.scrollIntoView({ behavior: "smooth" });
      }, 60);
    } else {
      window.scrollTo({ top: 0, behavior: "instant" });
    }

    if (clean === "/analyzer") {
      syncAnalyzerUI();
    } else if (clean === "/jobs") {
      initJobsView();
    } else if (clean === "/skill-gap") {
      initSkillGapView();
    } else if (clean === "/about") {
      initAboutView();
    }
  }

  /* ---------- Resume Analyzer ---------- */
  async function loadSampleProfiles() {
    if (state.samples.length) return;
    try {
      const data = await apiJson("/api/v1/samples");
      state.samples = data.samples || [];
      const sel = document.getElementById("sample-profile-select");
      const preview = document.getElementById("sample-preview-box");
      if (sel && state.samples.length) {
        sel.innerHTML = state.samples
          .map((s, idx) => `<option value="${idx}">${escapeHtml(s.label)}</option>`)
          .join("");
        if (preview) preview.textContent = state.samples[0].text;
      }
    } catch (_) {
      const sel = document.getElementById("sample-profile-select");
      if (sel) sel.innerHTML = '<option value="">Backend offline</option>';
    }
  }

  const UPLOAD_CAT_META = {
    pdf: {
      accept: ".pdf,application/pdf",
      exts: ["pdf"],
      title: "Drop your PDF resume here",
      sub: "Accepts Adobe PDF (.pdf) · up to 5 MB",
      browse: "Browse PDF file",
      badge: "PDF"
    },
    word: {
      accept: ".docx,application/vnd.openxmlformats-officedocument.wordprocessingml.document",
      exts: ["docx"],
      title: "Drop your Word resume here",
      sub: "Accepts Microsoft Word (.docx) · up to 5 MB",
      browse: "Browse Word file",
      badge: "DOCX"
    },
    text: {
      accept: ".txt,text/plain",
      exts: ["txt"],
      title: "Drop a .txt resume file here",
      sub: "Accepts plain text (.txt) or paste below",
      browse: "Browse TXT file",
      badge: "TXT"
    }
  };

  function setUploadCategory(cat) {
    if (!UPLOAD_CAT_META[cat]) return;
    state.uploadCategory = cat;
    state.inputMode = "upload";
    const meta = UPLOAD_CAT_META[cat];

    document.querySelectorAll("[data-upload-cat]").forEach((btn) => {
      const active = btn.getAttribute("data-upload-cat") === cat;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    const fileInput = document.getElementById("resume-file-input");
    if (fileInput) {
      fileInput.setAttribute("accept", meta.accept);
      fileInput.value = "";
      if (state.selectedFile) {
        const curExt = (state.selectedFile.name.split(".").pop() || "").toLowerCase();
        if (!meta.exts.includes(curExt)) {
          state.selectedFile = null;
          const chip = document.getElementById("selected-file-chip");
          if (chip) chip.hidden = true;
        }
      }
    }

    const dzTitle = document.getElementById("dropzone-title");
    const dzSub = document.getElementById("dropzone-sub");
    const browseBtn = document.getElementById("browse-files-btn");
    const fmtBadge = document.getElementById("active-format-badge");
    if (dzTitle) dzTitle.textContent = meta.title;
    if (dzSub) dzSub.textContent = meta.sub;
    if (browseBtn) browseBtn.textContent = meta.browse;
    if (fmtBadge) fmtBadge.textContent = meta.badge;

    document.getElementById("input-panel-upload").hidden = false;
    document.getElementById("input-panel-paste").hidden = cat !== "text";
    document.getElementById("input-panel-sample").hidden = true;
    const sampleToggle = document.getElementById("toggle-sample-mode-btn");
    if (sampleToggle) sampleToggle.textContent = "Try a sample resume instead";

    syncAnalyzerUI();
  }

  function setInputMode(mode) {
    state.inputMode = mode;
    const sampleToggle = document.getElementById("toggle-sample-mode-btn");
    if (mode === "sample") {
      document.getElementById("input-panel-upload").hidden = true;
      document.getElementById("input-panel-paste").hidden = true;
      document.getElementById("input-panel-sample").hidden = false;
      if (sampleToggle) sampleToggle.textContent = "Back to PDF / Word / Text upload";
      loadSampleProfiles();
      syncAnalyzerUI();
    } else {
      setUploadCategory(state.uploadCategory);
    }
  }

  function hasPendingResumeInput() {
    if (state.inputMode === "sample") {
      return state.samples.length > 0;
    }
    if (state.selectedFile) return true;
    if (state.uploadCategory === "text") {
      const txt = document.getElementById("paste-resume-textarea")?.value || "";
      return txt.trim().length >= 10;
    }
    return false;
  }

  function updateAnalyzeButtonState() {
    const btn = document.getElementById("analyze-submit-btn");
    if (!btn) return;
    btn.disabled = !hasPendingResumeInput();
  }

  function syncAnalyzerUI() {
    updateAnalyzeButtonState();
    const emptyEl = document.getElementById("results-empty-state");
    const readyEl = document.getElementById("results-ready-state");
    const loadEl = document.getElementById("results-loading-state");
    const errEl = document.getElementById("results-error-state");
    const popEl = document.getElementById("results-populated-state");
    const clearSavedBtn = document.getElementById("clear-saved-analysis-btn");
    const latencyChip = document.getElementById("analysis-latency-chip");

    loadEl.hidden = true;
    errEl.hidden = true;

    if (state.analysis && !state.pendingChanged) {
      emptyEl.hidden = true;
      readyEl.hidden = true;
      popEl.hidden = false;
      if (clearSavedBtn) clearSavedBtn.hidden = false;
      if (latencyChip && state.analysis.latency_ms) {
        latencyChip.textContent = `${state.analysis.latency_ms.total_ms.toFixed(0)} ms`;
        latencyChip.hidden = false;
      }
      renderAnalysisResults(state.analysis);
      return;
    }

    if (clearSavedBtn) clearSavedBtn.hidden = !state.analysis;
    if (latencyChip) latencyChip.hidden = true;
    popEl.hidden = true;

    const hasInput = hasPendingResumeInput();
    emptyEl.hidden = hasInput;
    readyEl.hidden = !hasInput;
  }

  function handleSelectedFile(file) {
    if (!file) return;
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    const meta = UPLOAD_CAT_META[state.uploadCategory] || UPLOAD_CAT_META.pdf;
    if (!meta.exts.includes(ext)) {
      if (state.uploadCategory === "word" && ext === "doc") {
        showToast("Legacy .doc files are not supported — please save your resume as .docx or .pdf.");
      } else {
        showToast(`Please choose a ${meta.badge} (${meta.exts.map((e) => "." + e).join(", ")}) file for this category.`);
      }
      const fileInput = document.getElementById("resume-file-input");
      if (fileInput) fileInput.value = "";
      return;
    }
    state.selectedFile = file;
    state.pendingChanged = true; // Strictly wait for Analyze Resume click
    document.getElementById("selected-file-ext").textContent = ext.toUpperCase();
    document.getElementById("selected-file-name").textContent = file.name;
    document.getElementById("selected-file-meta").textContent = `${ext.toUpperCase()} · ${(file.size / 1024).toFixed(1)} KB`;
    document.getElementById("selected-file-chip").hidden = false;
    syncAnalyzerUI();
  }

  async function runAnalysis() {
    const btn = document.getElementById("analyze-submit-btn");
    const spinner = document.getElementById("analyze-spinner");
    const label = document.getElementById("analyze-btn-label");
    const stageVal = document.getElementById("analyzer-stage-select")?.value || "auto";
    const internFlag = stageVal === "intern" ? true : stageVal === "all" ? false : null;

    document.getElementById("results-empty-state").hidden = true;
    document.getElementById("results-ready-state").hidden = true;
    document.getElementById("results-error-state").hidden = true;
    document.getElementById("results-populated-state").hidden = true;
    document.getElementById("results-loading-state").hidden = false;

    btn.disabled = true;
    spinner.hidden = false;
    label.textContent = "Analyzing resume...";

    try {
      let data;
      let textForState = "";
      if (state.inputMode === "upload" && state.selectedFile) {
        const fd = new FormData();
        fd.append("file", state.selectedFile);
        fd.append("top_n", "12");
        if (internFlag !== null) {
          fd.append("intern_fresher_only", String(internFlag));
        }
        data = await apiJson("/api/v1/upload", { method: "POST", body: fd });
        textForState = data.extracted_text || "";
      } else if (state.inputMode === "sample") {
        const idx = Number(document.getElementById("sample-profile-select")?.value || 0);
        textForState = state.samples[idx]?.text || "";
        data = await apiJson("/api/v1/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            resume_text: textForState,
            top_n: 12,
            intern_fresher_only: internFlag
          })
        });
        data.filename = state.samples[idx]?.label || "Sample Profile";
      } else {
        textForState = document.getElementById("paste-resume-textarea")?.value || "";
        data = await apiJson("/api/v1/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            resume_text: textForState,
            top_n: 12,
            intern_fresher_only: internFlag
          })
        });
        data.filename = "Pasted Resume (Text)";
      }

      state.pendingChanged = false;
      persistAnalysis(data, textForState);
      state.sgSkills = [...(data.profile?.technical_skills || [])];
      state.sgInitializedFromResume = true;
      state.sgTarget = formatCategoryName(data.predicted_category);
      state.browseAllMode = false;
      showToast("Resume analyzed successfully!");
      syncAnalyzerUI();
    } catch (err) {
      document.getElementById("results-loading-state").hidden = true;
      const errEl = document.getElementById("results-error-state");
      const detail = err.detail;
      if (detail && typeof detail === "object" && detail.is_resume === false) {
        const mistakes = (detail.mistakes || [])
          .map((m) => `<li>${escapeHtml(m)}</li>`)
          .join("");
        errEl.innerHTML = `
          <h4>Not a Valid Resume / CV (${escapeHtml(detail.document_type || "Non-Resume")})</h4>
          <p>${escapeHtml(detail.message || "Please upload an actual resume or CV document.")}</p>
          ${mistakes ? `<ul>${mistakes}</ul>` : ""}
        `;
      } else {
        errEl.innerHTML = `
          <h4>Analysis Error</h4>
          <p>${escapeHtml(err.message || "Unable to analyze resume. Ensure the FastAPI backend is running.")}</p>
        `;
      }
      errEl.hidden = false;
    } finally {
      spinner.hidden = true;
      label.textContent = "Analyze Resume";
      updateAnalyzeButtonState();
    }
  }

  function renderAnalysisResults(data) {
    const container = document.getElementById("results-populated-state");
    if (!container) return;

    const topCats = data.top_categories || [];
    const topConf = topCats.length ? topCats[0].confidence_pct : 0;
    const predDisplay = formatCategoryName(data.predicted_category);
    const profile = data.profile || {};
    const techSkills = profile.technical_skills || [];
    const softSkills = profile.soft_skills || [];
    const cluster = data.cluster || {};
    const clusterName = cleanClusterLabel(cluster.cluster_label);
    const sourceLabel = data.filename || "Analyzed Resume";
    const readiness = data.intern_readiness || {};

    const topCatsHtml = topCats
      .map(
        (c) => `
      <div class="top-cat-row">
        <span>${escapeHtml(formatCategoryName(c.category))}</span>
        <div class="top-cat-track"><div class="top-cat-fill" style="width:${Math.min(100, Math.max(4, c.confidence_pct))}%"></div></div>
        <strong>${c.confidence_pct}%</strong>
      </div>`
      )
      .join("");

    container.innerHTML = `
      <div class="backend-status-banner">
        <span>&#10003;</span>
        <span>From ML backend: ${escapeHtml(sourceLabel)}</span>
      </div>

      <div class="dark-prediction-card">
        <div class="dark-pred-top">
          <div>
            <span class="dark-pred-label">PREDICTED RESUME CATEGORY &amp; ROLE</span>
            <h3 class="dark-pred-title">${escapeHtml(predDisplay)}</h3>
          </div>
          <div class="confidence-readout">
            <strong>${topConf}%</strong>
            <small>LinearSVC proba (calibrated)</small>
          </div>
        </div>
        <div class="dark-pred-actions">
          <button type="button" class="btn btn-violet btn-sm" id="res-view-jobs-btn">
            View matching jobs &rarr;
          </button>
          <button type="button" class="btn btn-dark-ghost btn-sm" id="res-analyze-gaps-btn">
            Analyze skill gaps
          </button>
          <button type="button" class="btn btn-dark-ghost btn-sm" id="res-download-md-btn">
            Download Report (.md)
          </button>
        </div>
      </div>

      <!-- Two-Category Skills Breakdown -->
      <div class="skills-two-col">
        <div class="skill-cat-card skill-cat-tech">
          <div class="skill-cat-head">
            <div class="skill-cat-head-left">
              <span class="skill-cat-num">1</span>
              <div>
                <strong>Technical Skills &amp; Domain Skills</strong>
                <small>Languages, tools, frameworks &amp; domain expertise</small>
              </div>
            </div>
            <span class="count-pill">${techSkills.length}</span>
          </div>
          <div class="skill-chips-cloud">
            ${
              techSkills.length
                ? techSkills.map((s) => `<span class="skill-pill">${escapeHtml(s)}</span>`).join("")
                : '<span class="card-meta-note">No technical or domain skills detected.</span>'
            }
          </div>
        </div>

        <div class="skill-cat-card skill-cat-soft">
          <div class="skill-cat-head">
            <div class="skill-cat-head-left">
              <span class="skill-cat-num is-soft">2</span>
              <div>
                <strong>Soft Skills</strong>
                <small>Communication, teamwork &amp; leadership traits</small>
              </div>
            </div>
            <span class="count-pill count-pill-soft">${softSkills.length}</span>
          </div>
          <div class="skill-chips-cloud">
            ${
              softSkills.length
                ? softSkills.map((s) => `<span class="skill-pill skill-pill-soft">${escapeHtml(s)}</span>`).join("")
                : '<span class="card-meta-note">No soft skills explicitly detected.</span>'
            }
          </div>
        </div>
      </div>

      <div class="candidate-strip">
        <div class="candidate-strip-item">
          <span>Candidate</span>
          <strong>${escapeHtml(profile.candidate_name || "Not detected")}</strong>
        </div>
        <div class="candidate-strip-item">
          <span>Education</span>
          <strong>${escapeHtml(profile.education_label || "Not specified")}</strong>
        </div>
        <div class="candidate-strip-item">
          <span>Experience</span>
          <strong>${escapeHtml(profile.years_experience ?? 0)} yrs</strong>
        </div>
        <div class="candidate-strip-item">
          <span>CV Readiness</span>
          <strong>${escapeHtml(readiness.checklist_score_pct ?? 0)}% (${readiness.passed_checks ?? 0}/${readiness.total_checks ?? 7})</strong>
        </div>
      </div>

      <div class="subpanel-box cluster-full-box">
        <div class="subpanel-head">
          <h3>Closest K-Means cluster</h3>
          <span class="count-pill">Cluster #${escapeHtml(cluster.cluster_id ?? 0)}</span>
        </div>
        <div class="cluster-mini-title">${escapeHtml(clusterName)}</div>
        <div class="cluster-mini-meta">Matched job family via TruncatedSVD(50) + K-Means</div>
        <div class="skill-chips-cloud">
          ${(data.skill_gap?.benchmark_skills || [])
            .slice(0, 8)
            .map((k) => `<span class="skill-pill skill-pill-neutral">${escapeHtml(k)}</span>`)
            .join("")}
        </div>
        <a href="/about#cluster-map" class="cluster-mini-link" id="res-explore-clusters-link">Explore all clusters &rarr;</a>
      </div>

      <div class="top-cats-box">
        <div class="subpanel-head">
          <h3>Top predicted categories</h3>
          <span class="card-meta-note">Calibrated class probabilities</span>
        </div>
        ${topCatsHtml}
      </div>
    `;

    document.getElementById("res-view-jobs-btn")?.addEventListener("click", () => {
      state.browseAllMode = false;
      navigateTo("/jobs");
    });
    document.getElementById("res-analyze-gaps-btn")?.addEventListener("click", () => {
      state.sgMode = "category";
      state.sgTarget = predDisplay;
      if (techSkills.length) {
        state.sgSkills = [...techSkills];
        state.sgInitializedFromResume = true;
      }
      navigateTo("/skill-gap");
    });
    document.getElementById("res-explore-clusters-link")?.addEventListener("click", (e) => {
      e.preventDefault();
      state.highlightedCluster = cluster.cluster_id ?? null;
      navigateTo("/about", { scrollId: "cluster-map" });
    });
    document.getElementById("res-download-md-btn")?.addEventListener("click", () => {
      downloadAnalysisReport(data, sourceLabel);
    });
  }

  function downloadAnalysisReport(data, sourceLabel) {
    const profile = data.profile || {};
    const gap = data.skill_gap || {};
    const readiness = data.intern_readiness || {};
    const recs = (data.recommendations || []).slice(0, 5);
    const lines = [
      `# SmartHire Career & Skill-Gap Report — ${sourceLabel}`,
      "",
      `- **Candidate:** ${profile.candidate_name || "Not detected"}`,
      `- **Predicted Career Track:** ${data.predicted_category}`,
      `- **Closest Role Family:** ${cleanClusterLabel(gap.cluster_label)}`,
      `- **Skill Readiness:** ${gap.readiness_pct ?? 0}%`,
      `- **CV Readiness:** ${readiness.checklist_score_pct ?? 0}% (${readiness.passed_checks ?? 0}/${readiness.total_checks ?? 7})`,
      "",
      "## 1. Technical Skills & Domain Skills",
      `- ${(profile.technical_skills || []).join(", ") || "None"}`,
      "",
      "## 2. Soft Skills",
      `- ${(profile.soft_skills || []).join(", ") || "None"}`,
      "",
      "## Priority Missing Skills",
      `- ${(gap.missing_skills || []).join(", ") || "None"}`,
      "",
      "## Top Matched Roles",
      ...recs.map((r, i) => `${i + 1}. **${r.Title}** — ${r.Company} (${r.Location}) | Match: ${r.match_score_pct}% | Fit: ${r.fit_score_pct}% (${r.fit_verdict})`)
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "smarthire_report.md";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  /* ---------- Find Jobs View ---------- */
  async function loadJobFacets() {
    if (state.facetsLoaded) return;
    try {
      const facets = await apiJson("/api/v1/jobs/facets");
      state.facets = facets;
      state.facetsLoaded = true;
      state.jobsTotalCorpus = facets.total_jobs || 24918;

      const catSel = document.getElementById("jobs-cat-select");
      if (catSel) {
        catSel.innerHTML = '<option value="All">All</option>' +
          (facets.categories || [])
            .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(formatCategoryName(c))}</option>`)
            .join("");
        catSel.value = state.jobFilters.category || "All";
      }

      const cluSel = document.getElementById("jobs-cluster-select");
      if (cluSel) {
        cluSel.innerHTML = '<option value="-1">All</option>' +
          (facets.clusters || [])
            .map((cl) => `<option value="${cl.cluster_id}">Cluster ${cl.cluster_id}: ${escapeHtml(cl.label)} (${cl.size})</option>`)
            .join("");
        cluSel.value = String(state.jobFilters.cluster_id ?? -1);
      }
    } catch (_) {}
  }

  async function initJobsView() {
    await loadJobFacets();
    updateJobsBanner();
    updateSavedCounter();
    await fetchJobs(true);
  }

  function updateJobsBanner() {
    const banner = document.getElementById("jobs-rank-banner");
    const titleEl = document.getElementById("jobs-rank-title");
    const skillsEl = document.getElementById("jobs-rank-skills");
    const toggleBtn = document.getElementById("toggle-browse-mode-btn");
    if (!banner) return;

    if (state.analysis && state.resumeText) {
      banner.hidden = false;
      const cat = formatCategoryName(state.analysis.predicted_category);
      const skills = state.analysis.profile?.technical_skills || [];
      if (state.browseAllMode) {
        titleEl.textContent = `Browsing full corpus (${state.jobsTotalCorpus.toLocaleString()} postings) — resume ranking paused`;
        toggleBtn.textContent = "Rank by my resume";
      } else {
        titleEl.textContent = `Ranked by TF-IDF cosine similarity using your analyzed ${cat} resume`;
        toggleBtn.textContent = "Switch to browse all";
      }
      skillsEl.textContent = skills.length
        ? `Extracted skills: ${skills.slice(0, 8).join(", ")}${skills.length > 8 ? ` +${skills.length - 8} more` : ""}`
        : "Matched across job descriptions and experience requirements";
    } else {
      banner.hidden = true;
    }
  }

  async function fetchJobs(reset = true) {
    if (reset) {
      state.jobsOffset = 0;
      state.jobs = [];
    }

    const grid = document.getElementById("jobs-cards-grid");
    if (reset && grid) {
      grid.innerHTML = '<div class="surface-card" style="grid-column:1/-1;text-align:center;padding:36px;">Loading matching roles...</div>';
    }

    if (state.savedOnly) {
      const savedList = Object.values(state.savedJobs);
      state.jobs = savedList;
      state.jobsTotalMatched = savedList.length;
      state.jobsRanked = Boolean(state.analysis && !state.browseAllMode);
      renderJobsList();
      return;
    }

    const f = state.jobFilters;
    const useResume = Boolean(state.analysis && state.resumeText && !state.browseAllMode);

    try {
      let data;
      if (useResume) {
        data = await apiJson("/api/v1/jobs/rank", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            resume_text: state.resumeText,
            q: f.q || null,
            title: f.title || null,
            location: f.location || null,
            experience: f.experience || "All",
            category: f.category || "All",
            cluster_id: Number(f.cluster_id) >= 0 ? Number(f.cluster_id) : null,
            limit: state.jobsLimit,
            offset: state.jobsOffset
          })
        });
      } else {
        const params = new URLSearchParams();
        if (f.q) params.set("q", f.q);
        if (f.title) params.set("title", f.title);
        if (f.location) params.set("location", f.location);
        if (f.experience && f.experience !== "All") params.set("experience", f.experience);
        if (f.category && f.category !== "All") params.set("category", f.category);
        if (Number(f.cluster_id) >= 0) params.set("cluster_id", String(f.cluster_id));
        params.set("limit", String(state.jobsLimit));
        params.set("offset", String(state.jobsOffset));
        data = await apiJson(`/api/v1/jobs?${params.toString()}`);
      }

      state.jobsRanked = Boolean(data.ranked);
      state.jobsTotalMatched = data.total_matched || 0;
      state.jobsTotalCorpus = data.total_jobs || state.jobsTotalCorpus;
      state.jobs = reset ? (data.jobs || []) : [...state.jobs, ...(data.jobs || [])];
      renderJobsList();
    } catch (err) {
      if (grid) {
        grid.innerHTML = `<div class="surface-card" style="grid-column:1/-1;text-align:center;">Unable to load jobs: ${escapeHtml(err.message)}</div>`;
      }
    }
  }

  function renderJobsList() {
    const grid = document.getElementById("jobs-cards-grid");
    const countLabel = document.getElementById("jobs-count-label");
    const modePill = document.getElementById("jobs-mode-pill");
    const loadMoreWrap = document.getElementById("jobs-load-more-wrap");
    if (!grid) return;

    if (countLabel) {
      countLabel.textContent = state.savedOnly
        ? `Showing ${state.jobs.length} saved job(s)`
        : `Showing ${state.jobs.length} of ${state.jobsTotalMatched.toLocaleString()} matched (${state.jobsTotalCorpus.toLocaleString()} total postings)`;
    }
    if (modePill) {
      modePill.textContent = state.jobsRanked ? "COSINE RANKED" : "CORPUS BROWSE";
    }

    if (!state.jobs.length) {
      grid.innerHTML = `
        <div class="surface-card" style="grid-column:1/-1;text-align:center;padding:42px;">
          <h3>No matching postings found</h3>
          <p class="card-subtitle" style="margin-top:6px;">Try broadening your keyword, location, experience, or cluster filter.</p>
        </div>
      `;
      if (loadMoreWrap) loadMoreWrap.hidden = true;
      return;
    }

    grid.innerHTML = state.jobs
      .map((job, idx) => {
        const key = String(job.job_index ?? job.JobID ?? idx);
        const isSaved = Boolean(state.savedJobs[key]);
        const skills = job.job_skills || [];
        const shownSkills = skills.slice(0, 5);
        const extraCount = Math.max(0, skills.length - 5);
        const matchBadge =
          job.match_score_pct !== null && job.match_score_pct !== undefined
            ? `<div class="match-pct-badge"><strong>${Math.round(job.match_score_pct)}%</strong><span>MATCH</span></div>`
            : "";
        const cosineText =
          job.cosine_similarity !== null && job.cosine_similarity !== undefined
            ? `<span class="cosine-mini-text">cosine ${Number(job.cosine_similarity).toFixed(2)} &middot; fit ${Math.round(job.fit_score_pct ?? 0)}%</span>`
            : `<span class="cosine-mini-text">${escapeHtml(job.Source || "Corpus")}</span>`;

        return `
          <article class="job-card">
            <div class="job-card-head">
              <div class="job-head-left">
                <span class="job-avatar-badge" aria-hidden="true">${escapeHtml(getInitials(job.Company || job.Title))}</span>
                <div>
                  <h3 class="job-title">${escapeHtml(job.Title)}</h3>
                  <div class="job-company">${escapeHtml(job.Company || "Hiring Organization")}</div>
                </div>
              </div>
              ${matchBadge}
            </div>

            <div class="job-meta-strip">
              <span class="job-meta-item">&#128205; ${escapeHtml(job.Location || "Flexible")}</span>
              <span class="job-meta-item">&#9201; ${escapeHtml(job.ExperienceLevel || "Open")}</span>
              <span class="job-meta-item">&#128188; ${escapeHtml(job.Source || "Full-Time")}</span>
            </div>

            <div class="job-tags-row">
              <div class="job-badges-group">
                <span class="tag-chip-outline">${escapeHtml(formatCategoryName(job.domain_hint || "General"))}</span>
                ${job.cluster_id >= 0 ? `<span class="tag-chip-outline">Cluster ${job.cluster_id}</span>` : ""}
              </div>
              ${cosineText}
            </div>

            <p class="job-desc-clamp">${escapeHtml(job.Responsibilities || "View full role details and required skill breakdown.")}</p>

            <div class="skill-chips-cloud">
              ${shownSkills.map((s) => `<span class="skill-pill skill-pill-neutral">${escapeHtml(s)}</span>`).join("")}
              ${extraCount > 0 ? `<span class="tag-chip-outline">+${extraCount} more</span>` : ""}
            </div>

            <div class="job-card-actions">
              <button type="button" class="btn btn-dark-solid btn-sm" data-view-job-idx="${idx}">View Details &rsaquo;</button>
              <button type="button" class="btn btn-white-outline btn-sm" data-save-job-idx="${idx}">
                ${isSaved ? "Saved &#10003;" : "Save Job"}
              </button>
            </div>
          </article>
        `;
      })
      .join("");

    if (loadMoreWrap) {
      loadMoreWrap.hidden = state.savedOnly || state.jobs.length >= state.jobsTotalMatched;
    }
  }

  function openJobDetailModal(job) {
    const backdrop = document.getElementById("job-detail-modal");
    const badge = document.getElementById("job-modal-badge");
    const title = document.getElementById("job-modal-title");
    const company = document.getElementById("job-modal-company");
    const body = document.getElementById("job-modal-body");
    if (!backdrop || !body) return;

    badge.textContent =
      job.fit_score_pct !== null && job.fit_score_pct !== undefined
        ? `${Math.round(job.fit_score_pct)}% Shortlist Fit · ${job.fit_verdict || "Evaluated"}`
        : `${formatCategoryName(job.domain_hint || "Role")} · Cluster ${job.cluster_id ?? "-"}`;
    title.textContent = job.Title || "Role Details";
    company.textContent = `${job.Company || "Organization"} · ${job.Location || "Location Flexible"} · ${job.ExperienceLevel || ""}`;

    const matched = job.matched_skills || [];
    const missing = job.missing_skills || [];
    const allSkills = job.job_skills || [];

    body.innerHTML = `
      ${
        job.match_score_pct !== null && job.match_score_pct !== undefined
          ? `<div class="coverage-stats-3">
              <div class="cov-stat-box"><span>Overall Match</span><strong>${job.match_score_pct}%</strong></div>
              <div class="cov-stat-box"><span>XGBoost Fit</span><strong>${job.fit_score_pct}%</strong></div>
              <div class="cov-stat-box"><span>Skill Coverage</span><strong>${job.skill_coverage_pct}%</strong></div>
            </div>`
          : ""
      }
      ${
        matched.length || missing.length
          ? `<div class="matched-missing-grid">
              <div>
                <div class="field-label" style="margin-bottom:6px;">Matched Skills (${matched.length})</div>
                <div class="skill-chips-cloud">
                  ${matched.length ? matched.map((s) => `<span class="skill-pill">${escapeHtml(s)}</span>`).join("") : '<span class="card-meta-note">None yet</span>'}
                </div>
              </div>
              <div>
                <div class="field-label" style="margin-bottom:6px;">Skills to Add (${missing.length})</div>
                <div class="skill-chips-cloud">
                  ${missing.length ? missing.map((s) => `<span class="skill-pill skill-pill-neutral">${escapeHtml(s)}</span>`).join("") : '<span class="card-meta-note">All covered!</span>'}
                </div>
              </div>
            </div>`
          : `<div>
              <div class="field-label" style="margin-bottom:6px;">Required Skills (${allSkills.length})</div>
              <div class="skill-chips-cloud">
                ${allSkills.map((s) => `<span class="skill-pill">${escapeHtml(s)}</span>`).join("")}
              </div>
            </div>`
      }
      <div>
        <div class="field-label" style="margin-bottom:6px;">Role Responsibilities</div>
        <p style="color:var(--ink-secondary);line-height:1.6;">${escapeHtml(job.Responsibilities || "Detailed responsibilities are summarized in the posting.")}</p>
      </div>
      <div style="display:flex;gap:10px;padding-top:6px;">
        <button type="button" class="btn btn-violet btn-block" id="modal-compare-skill-gap-btn">Compare Skill Gap for This Role &rarr;</button>
      </div>
    `;

    backdrop.hidden = false;
    document.body.style.overflow = "hidden";
    backdrop.querySelector(".modal-dialog")?.focus();

    document.getElementById("modal-compare-skill-gap-btn")?.addEventListener("click", () => {
      closeJobModal();
      state.sgMode = "job";
      state.sgJobIndex = job.job_index;
      navigateTo("/skill-gap");
    });
  }

  function closeJobModal() {
    const backdrop = document.getElementById("job-detail-modal");
    if (!backdrop) return;
    backdrop.hidden = true;
    document.body.style.overflow = "";
  }

  /* ---------- Skill Gap View ---------- */
  async function initSkillGapView() {
    if (!state.sgInitializedFromResume && state.analysis?.profile?.technical_skills?.length) {
      state.sgSkills = [...state.analysis.profile.technical_skills];
      state.sgInitializedFromResume = true;
    } else if (!state.sgSkills.length && !state.sgInitializedFromResume) {
      state.sgSkills = ["Python", "SQL", "Git"];
    }

    renderSgRolePills();
    await populateSgJobsDropdown();
    setSgMode(state.sgMode, { skipFetch: true });
    await refreshSkillGap();
  }

  function renderSgRolePills() {
    const wrap = document.getElementById("sg-role-pills");
    if (!wrap) return;
    const roles = CONFIG.defaultRoleTargets || ["Data Science", "Python Developer", "Testing", "HR", "Sales"];
    const unique = Array.from(new Set([state.sgTarget, ...roles].filter(Boolean)));
    wrap.innerHTML = unique
      .map(
        (r) => `<button type="button" class="role-pill ${r === state.sgTarget ? "is-active" : ""}" data-sg-role="${escapeHtml(r)}">${escapeHtml(r)}</button>`
      )
      .join("");
  }

  async function populateSgJobsDropdown() {
    const sel = document.getElementById("sg-job-select");
    if (!sel) return;
    const recs = state.analysis?.recommendations || [];
    if (recs.length) {
      sel.innerHTML = recs
        .map((r) => `<option value="${r.job_index}">${escapeHtml(r.Title)} — ${escapeHtml(r.Company)}</option>`)
        .join("");
      if (state.sgJobIndex === null || state.sgJobIndex === undefined) {
        state.sgJobIndex = recs[0].job_index;
      }
      sel.value = String(state.sgJobIndex);
      return;
    }

    try {
      const data = await apiJson("/api/v1/jobs?limit=25");
      const list = data.jobs || [];
      sel.innerHTML = list
        .map((r) => `<option value="${r.job_index}">${escapeHtml(r.Title)} — ${escapeHtml(r.Company)}</option>`)
        .join("");
      if ((state.sgJobIndex === null || state.sgJobIndex === undefined) && list.length) {
        state.sgJobIndex = list[0].job_index;
      }
      if (state.sgJobIndex !== null) sel.value = String(state.sgJobIndex);
    } catch (_) {}
  }

  function setSgMode(mode, opts = {}) {
    state.sgMode = mode;
    document.querySelectorAll("[data-sg-mode]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.getAttribute("data-sg-mode") === mode);
    });
    document.getElementById("sg-category-picker").hidden = mode !== "category";
    document.getElementById("sg-job-picker").hidden = mode !== "job";
    if (!opts.skipFetch) {
      refreshSkillGap();
    }
  }

  async function refreshSkillGap() {
    try {
      const data = await apiJson("/api/v1/skill-gap", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          skills: state.sgSkills,
          mode: state.sgMode,
          target: state.sgTarget,
          job_index: state.sgJobIndex
        })
      });
      state.sgData = data;
      state.sgSkills = data.user_skills || state.sgSkills;
      renderSkillGapDashboard(data);
    } catch (err) {
      showToast(err.message || "Unable to compute skill gap.");
    }
  }

  function renderSkillGapDashboard(data) {
    document.getElementById("sg-skills-count").textContent = String(state.sgSkills.length);
    document.getElementById("sg-target-title").textContent = data.target_label || state.sgTarget;
    document.getElementById("sg-source-note").textContent = data.source_note || "";
    document.getElementById("sg-coverage-pct").textContent = `${Math.round(data.coverage_pct || 0)}%`;
    document.getElementById("sg-coverage-bar").style.width = `${Math.min(100, Math.max(0, data.coverage_pct || 0))}%`;
    document.getElementById("sg-stat-required").textContent = String(data.required_count || 0);
    document.getElementById("sg-stat-matched").textContent = String(data.matched_count || 0);
    document.getElementById("sg-stat-missing").textContent = String(data.missing_count || 0);
    document.getElementById("sg-matched-pill").textContent = String(data.matched_count || 0);
    document.getElementById("sg-missing-pill").textContent = String(data.missing_count || 0);
    document.getElementById("sg-freq-subtitle").textContent = `Frequency across ${data.total_postings || 1} real postings`;

    const prefillNote = document.getElementById("sg-prefill-note");
    if (prefillNote) {
      prefillNote.textContent = state.analysis
        ? `Skills were pre-filled from your analyzed resume (${state.analysis.filename || "Active CV"}).`
        : "Add your skills above or upload a resume in Resume Analyzer to auto-populate.";
    }

    // Editable user skill chips
    const userChips = document.getElementById("sg-user-skills-chips");
    userChips.innerHTML = state.sgSkills.length
      ? state.sgSkills
          .map(
            (s, i) => `
          <span class="editable-chip">
            <span>${escapeHtml(s)}</span>
            <button type="button" data-remove-skill-idx="${i}" aria-label="Remove ${escapeHtml(s)}">&times;</button>
          </span>`
          )
          .join("")
      : '<span class="card-meta-note">No skills added yet.</span>';

    // Quick add suggestions
    document.getElementById("sg-quick-add-label").textContent = `QUICK ADD FROM ${String(data.target_label || "TARGET").toUpperCase()}`;
    const quickWrap = document.getElementById("sg-quick-add-chips");
    quickWrap.innerHTML = (data.quick_add_skills || []).length
      ? data.quick_add_skills
          .map((s) => `<button type="button" class="quick-add-btn" data-quick-add="${escapeHtml(s)}">+ ${escapeHtml(s)}</button>`)
          .join("")
      : '<span class="card-meta-note">All top skills already added!</span>';

    // Matched & Missing lists
    const matchedList = document.getElementById("sg-matched-list");
    matchedList.innerHTML = (data.matched_skills || []).length
      ? data.matched_skills
          .map(
            (m) => `
          <div class="skill-status-row is-matched">
            <span>${escapeHtml(m.skill)}</span>
            <span class="prio-tag prio-${escapeHtml(m.priority)}">${escapeHtml(m.priority)}</span>
          </div>`
          )
          .join("")
      : '<p class="card-meta-note">No benchmark skills matched yet.</p>';

    const missingList = document.getElementById("sg-missing-list");
    missingList.innerHTML = (data.missing_skills || []).length
      ? data.missing_skills
          .map(
            (m) => `
          <div class="skill-status-row is-missing">
            <span>${escapeHtml(m.skill)}</span>
            <span class="prio-tag prio-${escapeHtml(m.priority)}">${escapeHtml(m.priority)}</span>
          </div>`
          )
          .join("")
      : '<p class="card-meta-note">Zero missing benchmark skills!</p>';

    // Frequency comparison bars
    const barsList = document.getElementById("sg-comparison-bars");
    barsList.innerHTML = (data.comparison_bars || [])
      .map(
        (b) => `
      <div class="comp-bar-row">
        <div class="comp-skill-meta">
          <strong>${escapeHtml(b.skill)}</strong>
          <span>${b.count}/${b.total} jobs (${b.pct}%)</span>
        </div>
        <div class="comp-track">
          <div class="${b.have ? "comp-fill-req" : "comp-fill-gap"}" style="width:${Math.max(6, Math.min(100, b.pct))}%"></div>
        </div>
        <span class="have-gap-pill ${b.have ? "is-have" : "is-gap"}">${b.have ? "Have" : "Gap"}</span>
      </div>`
      )
      .join("");

    // Learning priorities
    const prioList = document.getElementById("sg-learning-priorities");
    prioList.innerHTML = (data.learning_priorities || []).length
      ? data.learning_priorities
          .map(
            (p) => `
          <div class="priority-item">
            <div class="priority-left">
              <span class="priority-rank-circle">${p.rank}</span>
              <div>
                <strong>${escapeHtml(p.skill)}</strong>
                <span>in ${p.pct}% of postings &middot; ${escapeHtml(p.milestone)}</span>
              </div>
            </div>
            <span class="prio-tag prio-${escapeHtml(p.priority)}">${escapeHtml(p.priority)}</span>
          </div>`
          )
          .join("")
      : '<p class="card-meta-note">You already cover every top skill for this target!</p>';
  }

  async function askMentorQuestion(questionText) {
    const q = (questionText || "").trim();
    if (!q) return;
    const outBox = document.getElementById("mentor-answer-box");
    outBox.hidden = false;
    outBox.textContent = "Computing deterministic career guidance...";

    const resumePayload =
      state.resumeText && state.resumeText.trim().length >= 10
        ? state.resumeText
        : `Candidate Profile\nSKILLS: ${state.sgSkills.join(", ") || "Python, SQL"}\nEXPERIENCE: Seeking ${state.sgTarget} roles.`;

    try {
      const res = await apiJson("/api/v1/mentor", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ resume_text: resumePayload, question: q })
      });
      outBox.textContent = res.answer || "No reply returned.";
    } catch (err) {
      outBox.textContent = `Unable to reach mentor endpoint: ${err.message}`;
    }
  }

  /* ---------- About & Cluster Map View ---------- */
  async function initAboutView() {
    if (!state.clustersData) {
      try {
        state.clustersData = await apiJson("/api/v1/clusters");
      } catch (err) {
        showToast(err.message || "Unable to load cluster map.");
        return;
      }
    }
    renderAboutClusters(state.clustersData);
  }

  function renderAboutClusters(data) {
    document.getElementById("cluster-kpi-k").textContent = String(data.chosen_k || 16);
    document.getElementById("cluster-kpi-sil").textContent = Number(data.final_silhouette || 0).toFixed(4);
    document.getElementById("cluster-kpi-jobs").textContent = Number(data.total_jobs || 0).toLocaleString();
    document.getElementById("cluster-kpi-feat").textContent = Number(data.tfidf_features || 30000).toLocaleString();

    renderSvdScatter(data.scatter_points || [], data.clusters || []);
    renderSilhouetteBars(data.k_eval || [], data.chosen_k);
    renderClusterCards(data.clusters || []);
  }

  function renderSvdScatter(points, clusters) {
    const svg = document.getElementById("svd-scatter-svg");
    const tooltip = document.getElementById("scatter-tooltip");
    const resetBtn = document.getElementById("clear-cluster-highlight-btn");
    if (!svg || !points.length) return;

    const palette = CONFIG.clusterPalette || ["#7c3aed", "#2563eb", "#0d9488", "#d97706"];
    const clusterNameMap = {};
    clusters.forEach((c) => {
      clusterNameMap[c.cluster_id] = c.label;
    });

    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const pad = 26;
    const w = 640;
    const h = 340;
    const spanX = Math.max(maxX - minX, 0.001);
    const spanY = Math.max(maxY - minY, 0.001);

    const activeCid = state.highlightedCluster;
    if (resetBtn) resetBtn.hidden = activeCid === null || activeCid === undefined;

    const circles = points
      .map((p) => {
        const cx = pad + ((p.x - minX) / spanX) * (w - pad * 2);
        const cy = h - pad - ((p.y - minY) / spanY) * (h - pad * 2);
        const color = palette[p.cluster_id % palette.length];
        const dimmed = activeCid !== null && activeCid !== undefined && activeCid !== p.cluster_id;
        return `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${dimmed ? 2.4 : 3.4}" fill="${color}" fill-opacity="${dimmed ? 0.14 : 0.78}" data-cid="${p.cluster_id}" data-title="${escapeHtml(p.title)}"/>`;
      })
      .join("");

    svg.innerHTML = circles;

    svg.onmousemove = (e) => {
      const target = e.target;
      if (target && target.tagName === "circle" && tooltip) {
        const cid = Number(target.getAttribute("data-cid"));
        const title = target.getAttribute("data-title") || "";
        const wrapRect = svg.getBoundingClientRect();
        tooltip.textContent = `Cluster ${cid} (${clusterNameMap[cid] || ""}): ${title}`;
        tooltip.style.left = `${Math.min(e.clientX - wrapRect.left + 10, wrapRect.width - 210)}px`;
        tooltip.style.top = `${Math.max(e.clientY - wrapRect.top - 34, 8)}px`;
        tooltip.hidden = false;
      } else if (tooltip) {
        tooltip.hidden = true;
      }
    };
    svg.onmouseleave = () => {
      if (tooltip) tooltip.hidden = true;
    };
  }

  function renderSilhouetteBars(kEval, chosenK) {
    const wrap = document.getElementById("silhouette-bars-list");
    if (!wrap) return;
    if (!kEval.length) {
      wrap.innerHTML = '<p class="card-meta-note">Silhouette sweep unavailable.</p>';
      return;
    }
    const maxSil = Math.max(...kEval.map((e) => Number(e.silhouette || 0)), 0.01);
    wrap.innerHTML = kEval
      .map((item) => {
        const pct = Math.max(8, (Number(item.silhouette) / maxSil) * 100);
        const isBest = Number(item.k) === Number(chosenK);
        return `
          <div class="sil-row">
            <span>k=${item.k}</span>
            <div class="sil-track">
              <div class="sil-fill ${isBest ? "is-best" : ""}" style="width:${pct.toFixed(1)}%"></div>
            </div>
            <strong>${Number(item.silhouette).toFixed(4)}</strong>
          </div>
        `;
      })
      .join("");
  }

  function renderClusterCards(clusters) {
    const grid = document.getElementById("clusters-cards-grid");
    if (!grid) return;
    const activeCid = state.highlightedCluster;
    grid.innerHTML = clusters
      .map(
        (cl) => `
      <article class="cluster-card ${activeCid === cl.cluster_id ? "is-highlighted" : ""}" data-cluster-card="${cl.cluster_id}">
        <div class="cluster-card-top">
          <span>CLUSTER ${cl.cluster_id}</span>
          <span>${Number(cl.size).toLocaleString()} jobs</span>
        </div>
        <h4>${escapeHtml(cl.label)}</h4>
        <div class="cluster-card-sub">${escapeHtml(cl.subtitle || "")}</div>
        <div class="skill-chips-cloud">
          ${(cl.keywords || []).slice(0, 5).map((kw) => `<span class="skill-pill skill-pill-neutral">${escapeHtml(kw)}</span>`).join("")}
        </div>
        <div class="cluster-card-skills">
          <strong>Top skills:</strong> ${escapeHtml((cl.top_skills || []).slice(0, 5).join(", ") || "Varied domain skills")}
        </div>
        <a href="/jobs" class="cluster-mini-link" data-browse-cluster="${cl.cluster_id}">Browse jobs &rarr;</a>
      </article>`
      )
      .join("");
  }

  /* ---------- Event Wiring ---------- */
  function bindEvents() {
    // Client-side route links
    document.addEventListener("click", (e) => {
      const browseClusterLink = e.target.closest("[data-browse-cluster]");
      if (browseClusterLink) {
        e.preventDefault();
        e.stopPropagation();
        const cid = Number(browseClusterLink.getAttribute("data-browse-cluster"));
        state.jobFilters.cluster_id = cid;
        state.browseAllMode = true;
        const cluSel = document.getElementById("jobs-cluster-select");
        if (cluSel) cluSel.value = String(cid);
        navigateTo("/jobs");
        return;
      }

      const routeLink = e.target.closest("[data-route]");
      if (routeLink) {
        e.preventDefault();
        const route = routeLink.getAttribute("data-route");
        const scrollId = routeLink.getAttribute("data-scroll");
        navigateTo(route, { scrollId });
        return;
      }

      const clusterCard = e.target.closest("[data-cluster-card]");
      if (clusterCard) {
        const cid = Number(clusterCard.getAttribute("data-cluster-card"));
        state.highlightedCluster = state.highlightedCluster === cid ? null : cid;
        if (state.clustersData) renderAboutClusters(state.clustersData);
        return;
      }

      const viewJobBtn = e.target.closest("[data-view-job-idx]");
      if (viewJobBtn) {
        const idx = Number(viewJobBtn.getAttribute("data-view-job-idx"));
        if (state.jobs[idx]) openJobDetailModal(state.jobs[idx]);
        return;
      }

      const saveJobBtn = e.target.closest("[data-save-job-idx]");
      if (saveJobBtn) {
        const idx = Number(saveJobBtn.getAttribute("data-save-job-idx"));
        const job = state.jobs[idx];
        if (job) {
          const key = String(job.job_index ?? job.JobID ?? idx);
          if (state.savedJobs[key]) {
            delete state.savedJobs[key];
            showToast("Removed from saved jobs.");
          } else {
            state.savedJobs[key] = job;
            showToast("Job saved!");
          }
          persistSavedJobs();
          renderJobsList();
        }
        return;
      }

      const sgRoleBtn = e.target.closest("[data-sg-role]");
      if (sgRoleBtn) {
        state.sgTarget = sgRoleBtn.getAttribute("data-sg-role");
        renderSgRolePills();
        refreshSkillGap();
        return;
      }

      const removeSkillBtn = e.target.closest("[data-remove-skill-idx]");
      if (removeSkillBtn) {
        const idx = Number(removeSkillBtn.getAttribute("data-remove-skill-idx"));
        state.sgSkills.splice(idx, 1);
        refreshSkillGap();
        return;
      }

      const quickAddBtn = e.target.closest("[data-quick-add]");
      if (quickAddBtn) {
        const skill = quickAddBtn.getAttribute("data-quick-add");
        if (skill && !state.sgSkills.some((s) => s.toLowerCase() === skill.toLowerCase())) {
          state.sgSkills.push(skill);
          refreshSkillGap();
        }
        return;
      }

      const mentorPreset = e.target.closest("[data-mentor-q]");
      if (mentorPreset) {
        const q = mentorPreset.getAttribute("data-mentor-q");
        const input = document.getElementById("mentor-question-input");
        if (input) input.value = q;
        askMentorQuestion(q);
      }
    });

    // Analyzer 3-category selector, sample toggle & dropzone
    document.querySelectorAll("[data-upload-cat]").forEach((btn) => {
      btn.addEventListener("click", () => setUploadCategory(btn.getAttribute("data-upload-cat")));
    });

    document.getElementById("toggle-sample-mode-btn")?.addEventListener("click", () => {
      setInputMode(state.inputMode === "sample" ? "upload" : "sample");
    });

    const dropzone = document.getElementById("resume-dropzone");
    const fileInput = document.getElementById("resume-file-input");
    const browseBtn = document.getElementById("browse-files-btn");
    if (browseBtn && fileInput) {
      browseBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.click();
      });
    }
    if (dropzone && fileInput) {
      dropzone.addEventListener("click", () => fileInput.click());
      dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("is-dragover");
      });
      dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
      dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("is-dragover");
        if (e.dataTransfer?.files?.[0]) handleSelectedFile(e.dataTransfer.files[0]);
      });
      fileInput.addEventListener("change", (e) => {
        if (e.target.files?.[0]) handleSelectedFile(e.target.files[0]);
      });
    }

    document.getElementById("clear-file-btn")?.addEventListener("click", () => {
      state.selectedFile = null;
      if (fileInput) fileInput.value = "";
      document.getElementById("selected-file-chip").hidden = true;
      syncAnalyzerUI();
    });

    document.getElementById("sample-profile-select")?.addEventListener("change", (e) => {
      const idx = Number(e.target.value || 0);
      const preview = document.getElementById("sample-preview-box");
      if (preview && state.samples[idx]) preview.textContent = state.samples[idx].text;
      state.pendingChanged = true; // Strictly wait for Analyze Resume click
      syncAnalyzerUI();
    });

    document.getElementById("paste-resume-textarea")?.addEventListener("input", () => {
      state.pendingChanged = true; // Strictly wait for Analyze Resume click
      syncAnalyzerUI();
    });

    document.getElementById("analyze-submit-btn")?.addEventListener("click", runAnalysis);
    document.getElementById("clear-saved-analysis-btn")?.addEventListener("click", () => {
      clearSavedAnalysis();
      state.selectedFile = null;
      state.pendingChanged = false;
      if (fileInput) fileInput.value = "";
      const chip = document.getElementById("selected-file-chip");
      if (chip) chip.hidden = true;
      const pasteEl = document.getElementById("paste-resume-textarea");
      if (pasteEl) pasteEl.value = "";
      syncAnalyzerUI();
      showToast("Saved analysis cleared.");
    });

    // Jobs filters
    const scheduleJobsFetch = () => {
      clearTimeout(searchDebounce);
      searchDebounce = setTimeout(() => fetchJobs(true), 220);
    };
    document.getElementById("jobs-q-input")?.addEventListener("input", (e) => {
      state.jobFilters.q = e.target.value;
      scheduleJobsFetch();
    });
    document.getElementById("jobs-title-input")?.addEventListener("input", (e) => {
      state.jobFilters.title = e.target.value;
      scheduleJobsFetch();
    });
    document.getElementById("jobs-location-input")?.addEventListener("input", (e) => {
      state.jobFilters.location = e.target.value;
      scheduleJobsFetch();
    });
    document.getElementById("jobs-exp-select")?.addEventListener("change", (e) => {
      state.jobFilters.experience = e.target.value;
      fetchJobs(true);
    });
    document.getElementById("jobs-cat-select")?.addEventListener("change", (e) => {
      state.jobFilters.category = e.target.value;
      fetchJobs(true);
    });
    document.getElementById("jobs-cluster-select")?.addEventListener("change", (e) => {
      state.jobFilters.cluster_id = Number(e.target.value);
      fetchJobs(true);
    });
    document.getElementById("toggle-browse-mode-btn")?.addEventListener("click", () => {
      state.browseAllMode = !state.browseAllMode;
      updateJobsBanner();
      fetchJobs(true);
    });
    document.getElementById("jobs-saved-toggle")?.addEventListener("click", (e) => {
      state.savedOnly = !state.savedOnly;
      e.currentTarget.classList.toggle("is-active", state.savedOnly);
      fetchJobs(true);
    });
    document.getElementById("jobs-reset-filters-btn")?.addEventListener("click", () => {
      state.jobFilters = { q: "", title: "", location: "", experience: "All", category: "All", cluster_id: -1 };
      state.savedOnly = false;
      document.getElementById("jobs-saved-toggle")?.classList.remove("is-active");
      document.getElementById("jobs-q-input").value = "";
      document.getElementById("jobs-title-input").value = "";
      document.getElementById("jobs-location-input").value = "";
      document.getElementById("jobs-exp-select").value = "All";
      document.getElementById("jobs-cat-select").value = "All";
      document.getElementById("jobs-cluster-select").value = "-1";
      fetchJobs(true);
    });
    document.getElementById("jobs-load-more-btn")?.addEventListener("click", () => {
      state.jobsOffset += state.jobsLimit;
      fetchJobs(false);
    });

    // Skill gap events
    document.querySelectorAll("[data-sg-mode]").forEach((btn) => {
      btn.addEventListener("click", () => setSgMode(btn.getAttribute("data-sg-mode")));
    });
    document.getElementById("sg-job-select")?.addEventListener("change", (e) => {
      state.sgJobIndex = Number(e.target.value);
      refreshSkillGap();
    });
    const applyCustomRole = () => {
      const val = document.getElementById("sg-custom-role-input")?.value.trim();
      if (!val) return;
      state.sgMode = "category";
      state.sgTarget = val;
      renderSgRolePills();
      refreshSkillGap();
    };
    document.getElementById("sg-custom-role-btn")?.addEventListener("click", applyCustomRole);
    document.getElementById("sg-custom-role-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") applyCustomRole();
    });
    const addSkillFromInput = () => {
      const inp = document.getElementById("sg-add-skill-input");
      const val = inp?.value.trim();
      if (!val) return;
      if (!state.sgSkills.some((s) => s.toLowerCase() === val.toLowerCase())) {
        state.sgSkills.push(val);
      }
      inp.value = "";
      refreshSkillGap();
    };
    document.getElementById("sg-add-skill-btn")?.addEventListener("click", addSkillFromInput);
    document.getElementById("sg-add-skill-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") addSkillFromInput();
    });
    document.getElementById("sg-clear-skills-btn")?.addEventListener("click", () => {
      state.sgSkills = [];
      refreshSkillGap();
    });
    document.getElementById("sg-sync-resume-btn")?.addEventListener("click", () => {
      if (state.analysis?.profile?.technical_skills?.length) {
        state.sgSkills = [...state.analysis.profile.technical_skills];
        refreshSkillGap();
        showToast("Skills synced from analyzed resume.");
      } else {
        showToast("Analyze a resume first to sync its skills.");
      }
    });
    document.getElementById("mentor-ask-btn")?.addEventListener("click", () => {
      askMentorQuestion(document.getElementById("mentor-question-input")?.value);
    });
    document.getElementById("mentor-question-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") askMentorQuestion(e.target.value);
    });

    // Cluster highlight reset
    document.getElementById("clear-cluster-highlight-btn")?.addEventListener("click", () => {
      state.highlightedCluster = null;
      if (state.clustersData) renderAboutClusters(state.clustersData);
    });

    // Modal & mobile menu
    document.getElementById("job-modal-close")?.addEventListener("click", closeJobModal);
    document.getElementById("job-detail-modal")?.addEventListener("click", (e) => {
      if (e.target.id === "job-detail-modal") closeJobModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeJobModal();
    });

    const mobileToggle = document.getElementById("mobile-menu-toggle");
    const mobileMenu = document.getElementById("mobile-menu");
    if (mobileToggle && mobileMenu) {
      mobileToggle.addEventListener("click", () => {
        const open = mobileToggle.getAttribute("aria-expanded") === "true";
        mobileToggle.setAttribute("aria-expanded", open ? "false" : "true");
        mobileMenu.hidden = open;
      });
    }

    // Scroll progress & header shadow
    const bar = document.querySelector(".scroll-progress-bar");
    const header = document.getElementById("site-header");
    window.addEventListener(
      "scroll",
      () => {
        const doc = document.documentElement;
        const max = Math.max(doc.scrollHeight - window.innerHeight, 1);
        if (bar) bar.style.transform = `scaleX(${Math.min(1, Math.max(0, window.scrollY / max)).toFixed(4)})`;
        if (header) header.classList.toggle("is-scrolled", window.scrollY > 8);
      },
      { passive: true }
    );

    window.addEventListener("popstate", () => {
      navigateTo(window.location.pathname, { skipHistory: true });
    });
  }

  function initHomeQuotes() {
    const el = document.getElementById("home-rotating-quote");
    if (!el) return;
    const quotes = [
      "“Your resume is your story — let data show where it belongs.”",
      "“Don’t apply everywhere. Apply where your skills truly fit.”",
      "“Every great career move starts with knowing your strengths.”",
      "“Clarity beats guesswork — discover your exact job category today.”"
    ];
    let idx = 0;
    setInterval(() => {
      if (state.route !== "/") return;
      el.classList.add("is-fading");
      setTimeout(() => {
        idx = (idx + 1) % quotes.length;
        el.textContent = quotes[idx];
        el.classList.remove("is-fading");
      }, 420);
    }, 4500);
  }

  function initCursorEffects() {
    const glow = document.getElementById("cursor-glow");
    const ring = document.getElementById("cursor-ring");
    if (!glow || !ring) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    if (window.matchMedia("(pointer: coarse)").matches) return;

    let mx = -200, my = -200, gx = -200, gy = -200, rx = -200, ry = -200;
    let lastSpark = 0;
    const colors = ["#a78bfa", "#818cf8", "#34d399", "#c4b5fd"];

    document.addEventListener("pointermove", (e) => {
      mx = e.clientX;
      my = e.clientY;
      glow.style.opacity = "1";
      ring.style.opacity = "1";
      const overInteractive = e.target.closest?.("a, button, input, textarea, select, [role='button']");
      ring.classList.toggle("is-hover", Boolean(overInteractive));

      const now = performance.now();
      if (now - lastSpark > 42) {
        lastSpark = now;
        const dot = document.createElement("div");
        dot.className = "cursor-spark";
        dot.style.left = `${mx}px`;
        dot.style.top = `${my}px`;
        dot.style.background = colors[Math.floor(Math.random() * colors.length)];
        dot.style.setProperty("--dx", `${((Math.random() - 0.5) * 28).toFixed(1)}px`);
        dot.style.setProperty("--dy", `${((Math.random() - 0.5) * 28).toFixed(1)}px`);
        document.body.appendChild(dot);
        setTimeout(() => dot.remove(), 660);
      }
    }, { passive: true });

    document.addEventListener("pointerleave", () => {
      glow.style.opacity = "0";
      ring.style.opacity = "0";
    });

    function tick() {
      gx += (mx - gx) * 0.1;
      gy += (my - gy) * 0.1;
      rx += (mx - rx) * 0.24;
      ry += (my - ry) * 0.24;
      glow.style.transform = `translate3d(${gx.toFixed(1)}px, ${gy.toFixed(1)}px, 0)`;
      ring.style.transform = `translate3d(${rx.toFixed(1)}px, ${ry.toFixed(1)}px, 0)`;
      requestAnimationFrame(tick);
    }
    tick();
  }

  function init() {
    loadPersistedState();
    updateSavedCounter();
    const yearEl = document.getElementById("footer-year");
    if (yearEl) yearEl.textContent = String(new Date().getFullYear());
    bindEvents();
    initHomeQuotes();
    initCursorEffects();
    const initialRoute = window.location.protocol === "file:" ? "/" : window.location.pathname;
    navigateTo(initialRoute, { skipHistory: true });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();

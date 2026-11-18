(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const STATUS_LABEL = {
    queued: "Queued", running: "Transcribing", done: "Done", failed: "Failed", blank: "No text",
    uploading: "Uploading", processing: "Processing", completed: "Completed",
    completed_with_errors: "Completed with errors",
  };
  const TAG_RE = /&lt;(Table|Image caption|Flowchart|Mindmap)&gt;/g;
  const TAG_CLASS = {
    "Table": "tag-table", "Image caption": "tag-image", "Flowchart": "tag-flowchart", "Mindmap": "tag-mindmap",
  };
  const DOWNLOAD_FORMATS = ["pdf", "txt", "md", "json"];
  const FINAL_STATUSES = new Set(["completed", "completed_with_errors", "failed"]);

  let jobId = null;
  let events = null;
  const rows = new Map(); // page num -> {el, refs, editing}

  // ---------- boot ----------

  fetch("api/info").then((r) => r.json()).then(applyInfo).catch(() => {});

  // ---------- API key and quit (the key itself never comes back from the server) ----------

  const keyDialog = $("key-dialog");
  let needsKey = false;

  function applyInfo(info) {
    $("drop-sub").textContent = `PDF only, up to ${info.max_upload_mb} MB`;
    needsKey = info.needs_key;
    const keyBtn = $("key-btn");
    keyBtn.hidden = false;
    keyBtn.textContent = info.needs_key ? "Add API key" : `API key ····${info.key_hint}`;
    $("quit-btn").hidden = !info.can_quit;
    if (needsKey) openKeyDialog();
  }

  function openKeyDialog() {
    $("key-error").hidden = true;
    $("key-input").value = "";
    $("key-cancel").hidden = needsKey;  // the first key is required
    const current = $("key-current");
    current.hidden = needsKey;
    current.textContent = needsKey ? "" : `A key ending in ${$("key-btn").textContent.slice(-4)} is saved. A new key replaces it.`;
    if (!keyDialog.open) keyDialog.showModal();
    $("key-input").focus();
  }

  $("key-btn").addEventListener("click", openKeyDialog);
  $("key-cancel").addEventListener("click", () => keyDialog.close());
  keyDialog.addEventListener("cancel", (e) => { if (needsKey) e.preventDefault(); });
  $("key-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const key = $("key-input").value.trim();
    const err = $("key-error");
    err.hidden = true;
    if (!key) { err.textContent = "Paste your API key first."; err.hidden = false; return; }
    const btn = $("key-save");
    btn.disabled = true;
    btn.textContent = "Checking key…";
    try {
      const res = await fetch("api/key", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key }),
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) throw new Error((body && body.detail) || `Could not save the key (HTTP ${res.status}).`);
      $("key-input").value = "";
      keyDialog.close();
      applyInfo(body);
    } catch (ex) {
      err.textContent = ex.message;
      err.hidden = false;
    } finally {
      btn.disabled = false;
      btn.textContent = "Save key";
    }
  });

  $("quit-btn").addEventListener("click", async () => {
    if (!confirm("Quit Notes Transcriber? Pages still being transcribed will continue the next time you open it.")) return;
    closeEvents();
    try { await fetch("api/quit", { method: "POST" }); } catch (_) { /* already stopped */ }
    document.querySelector("main").hidden = true;
    document.querySelector(".topbar-actions").hidden = true;
    $("quit-view").hidden = false;
  });

  window.addEventListener("hashchange", route);
  route();

  function route() {
    const match = location.hash.match(/job=([0-9a-f]{32})/);
    if (match && match[1] !== jobId) openJob(match[1]);
    if (!match) showUpload();
  }

  // ---------- upload ----------

  const dropzone = $("dropzone");
  const fileInput = $("file-input");
  fileInput.addEventListener("change", () => fileInput.files[0] && upload(fileInput.files[0]));
  ["dragenter", "dragover"].forEach((t) => dropzone.addEventListener(t, (e) => { e.preventDefault(); dropzone.classList.add("dragging"); }));
  ["dragleave", "drop"].forEach((t) => dropzone.addEventListener(t, (e) => { e.preventDefault(); dropzone.classList.remove("dragging"); }));
  dropzone.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) upload(f); });
  $("new-upload").addEventListener("click", () => { location.hash = ""; });
  $("retry-failed").addEventListener("click", async () => {
    const btn = $("retry-failed");
    btn.disabled = true;
    try {
      const res = await fetch(`api/jobs/${jobId}/retry-failed`, { method: "POST" });
      if (!res.ok) throw new Error();
      listen(jobId);  // the live stream closes once a job is finished; reopen it to follow the retries
    } catch (_) {
      flash(btn, "Retry failed");
    } finally { btn.disabled = false; }
  });

  function upload(file) {
    const err = $("upload-error");
    err.hidden = true;
    if (!/\.pdf$/i.test(file.name)) { showUploadError("Please choose a PDF file."); return; }

    $("upload-progress").hidden = false;
    $("upload-name").textContent = file.name;
    setUploadPct(0);

    const form = new FormData();
    form.append("file", file);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "api/jobs");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) setUploadPct(e.loaded / e.total); };
    xhr.onload = () => {
      fileInput.value = "";
      let body = null;
      try { body = JSON.parse(xhr.responseText); } catch (_) { /* non-JSON error */ }
      if (xhr.status >= 200 && xhr.status < 300 && body) {
        $("upload-progress").hidden = true;
        renderJob(body);
        location.hash = `job=${body.job_id}`;
      } else {
        showUploadError((body && body.detail) || `Upload failed (HTTP ${xhr.status}).`);
        if (xhr.status === 400 && body && /API key/.test(body.detail || "")) { needsKey = true; openKeyDialog(); }
      }
    };
    xhr.onerror = () => { fileInput.value = ""; showUploadError("Upload failed. Is the server running?"); };
    xhr.send(form);
  }

  function setUploadPct(frac) {
    const pct = Math.round(frac * 100);
    $("upload-bar").style.width = `${pct}%`;
    $("upload-pct").textContent = pct < 100 ? `${pct}%` : "Reading PDF…";
  }

  function showUploadError(msg) {
    $("upload-progress").hidden = true;
    const err = $("upload-error");
    err.textContent = msg;
    err.hidden = false;
  }

  function showUpload() {
    closeEvents();
    jobId = null;
    rows.clear();
    $("pages").replaceChildren();
    $("job-view").hidden = true;
    $("upload-view").hidden = false;
    document.title = "Notes Transcriber";
  }

  // ---------- job ----------

  async function openJob(id) {
    closeEvents();
    jobId = id;
    rows.clear();
    $("pages").replaceChildren();
    try {
      const res = await fetch(`api/jobs/${id}`);
      if (res.status === 404) { location.hash = ""; showUploadError("That job no longer exists. Please upload the PDF again."); return; }
      renderJob(await res.json());
    } catch (_) {
      showUploadError("Could not reach the server.");
      return;
    }
    listen(id);
  }

  function listen(id) {
    closeEvents();
    events = new EventSource(`api/jobs/${id}/events`);
    events.onmessage = (e) => {
      if (id !== jobId) return;
      const msg = JSON.parse(e.data);
      if (msg.type === "snapshot") renderJob(msg.job);
      else if (msg.type === "page") { updateToolbar(msg.job); updatePage(msg.page); }
      else if (msg.type === "job") updateToolbar(msg.job);
      // Browsers allow only ~6 open connections per server. A finished job sends no more events,
      // so release its connection; otherwise a few open tabs block downloads and page loads.
      if (FINAL_STATUSES.has(msg.job.status)) closeEvents();
    };
  }

  // A background tab gives up its live connection too; the snapshot on return brings it up to date.
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) closeEvents();
    else if (jobId && !$("job-view").hidden) listen(jobId);
  });

  function closeEvents() {
    if (events) { events.close(); events = null; }
  }

  function renderJob(job) {
    if (jobId && job.job_id !== jobId) return;
    jobId = job.job_id;
    $("upload-view").hidden = true;
    $("job-view").hidden = false;
    $("job-filename").textContent = job.filename;
    document.title = `${job.filename} · Notes Transcriber`;
    for (const fmt of DOWNLOAD_FORMATS) $(`dl-${fmt}`).href = `api/jobs/${job.job_id}/download?format=${fmt}`;
    updateToolbar(job);
    (job.pages || []).forEach(updatePage);
    if (!events && job.job_id === jobId) listen(job.job_id);
  }

  function updateToolbar(job) {
    if (job.job_id !== jobId) return;
    setPill($("job-status"), job.status);
    const total = job.page_count || 0;
    const c = job.counts || {};
    const finished = (c.done || 0) + (c.failed || 0) + (c.blank || 0);
    $("job-bar").style.width = total ? `${(finished / total) * 100}%` : "0%";

    const parts = [`${finished} of ${total} pages`];
    if (job.rendered < total) parts.push(`${job.rendered} rendered`);
    if (c.running) parts.push(`${c.running} in progress`);
    if (c.failed) parts.push(`${c.failed} failed`);
    const tokens = job.usage ? job.usage.prompt_tokens + job.usage.completion_tokens : 0;
    if (tokens) parts.push(`${tokens.toLocaleString()} tokens`);
    const cached = job.usage ? job.usage.cached_tokens : 0;
    if (cached) parts.push(`${cached.toLocaleString()} cached`);
    $("job-progress-text").textContent = parts.join(" · ");
    $("job-progress-text").title = job.usage
      ? `Input ${job.usage.prompt_tokens.toLocaleString()} (of which ${cached.toLocaleString()} from the prompt cache, billed at a discount) · ` +
        `Output ${job.usage.completion_tokens.toLocaleString()} (of which ${job.usage.reasoning_tokens.toLocaleString()} hidden reasoning)`
      : "";

    const retryBtn = $("retry-failed");
    retryBtn.hidden = !c.failed;
    retryBtn.textContent = c.failed === 1 ? "Retry 1 failed page" : `Retry ${c.failed} failed pages`;

    const err = $("job-error");
    err.hidden = !job.error;
    err.textContent = job.error || "";

    const ready = job.status === "completed" || job.status === "completed_with_errors";
    const toggle = $("dl-toggle");
    toggle.setAttribute("aria-disabled", String(!ready));
    toggle.title = ready ? "Download the transcript" : "Available when every page has finished";
    if (!ready) $("dl-menu").open = false;
  }

  // ---------- download menu ----------

  // Close the menu after a choice, on a click elsewhere, or on Escape
  $("dl-menu").addEventListener("click", (e) => {
    if (e.target.closest(".dl-item")) $("dl-menu").open = false;
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#dl-menu")) $("dl-menu").open = false;
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && $("dl-menu").open) {
      $("dl-menu").open = false;
      $("dl-toggle").focus();
    }
  });

  // ---------- pages ----------

  function updatePage(page) {
    let row = rows.get(page.num);
    if (!row) row = createRow(page);
    const { el, refs } = row;

    el.classList.toggle("is-failed", page.status === "failed");
    setPill(refs.status, page.status);

    const note = page.status === "failed" ? page.error : page.warning;
    refs.warning.hidden = !note;
    refs.warning.textContent = note || "";

    if (page.rendered && refs.img.hidden) {
      refs.img.src = `api/jobs/${jobId}/pages/${page.num}/image`;
      refs.img.hidden = false;
      refs.placeholder.hidden = true;
    }

    const active = page.status === "queued" || page.status === "running";
    row.status = page.status;
    refs.retry.disabled = active || !page.rendered;
    refs.edit.disabled = active;
    refs.copy.disabled = active || !page.text;
    if (row.retrying && !active) {
      row.retrying = false;
      flash(refs.retry, page.status === "failed" ? "Retry failed" : "Updated");
    }

    row.text = page.text || "";
    // while a page is (re)transcribed, show its progress instead of the previous text
    if (!row.editing) renderText(refs.content, active ? { status: page.status } : page);
    refs.num.textContent = `Page ${page.num}${page.edited ? " · edited" : ""}`;
  }

  function createRow(page) {
    const el = $("page-template").content.firstElementChild.cloneNode(true);
    const q = (s) => el.querySelector(s);
    const refs = {
      num: q(".page-num"), status: q(".page-status"), warning: q(".page-warning"),
      img: q("img"), placeholder: q(".image-placeholder"), frame: q(".image-frame"),
      content: q(".text-content"), scroll: q(".text-scroll"), editor: q(".text-editor"), textarea: q("textarea"),
      copy: q(".act-copy"), edit: q(".act-edit"), retry: q(".act-retry"), save: q(".act-save"), cancel: q(".act-cancel"),
    };
    if (page.width && page.height) refs.frame.style.aspectRatio = `${page.width} / ${page.height}`;
    refs.img.alt = `Handwritten page ${page.num}`;
    const row = { el, refs, editing: false, text: "", status: page.status, retrying: false };

    refs.img.addEventListener("click", () => {
      el.classList.toggle("zoom");
      refs.img.classList.toggle("zoomed");
    });
    refs.copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(row.text);
        flash(refs.copy, "Copied");
      } catch (_) { flash(refs.copy, "Copy failed"); }
    });
    refs.edit.addEventListener("click", () => setEditing(row, true));
    refs.cancel.addEventListener("click", () => setEditing(row, false));
    refs.save.addEventListener("click", async () => {
      refs.save.disabled = true;
      try {
        const res = await fetch(`api/jobs/${jobId}/pages/${page.num}/text`, {
          method: "PUT", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: refs.textarea.value }),
        });
        if (!res.ok) throw new Error();
        setEditing(row, false);
        updatePage(await res.json());
      } catch (_) {
        flash(refs.save, "Save failed");
      } finally { refs.save.disabled = false; }
    });
    refs.retry.addEventListener("click", async () => {
      if (row.editing) setEditing(row, false);
      refs.retry.disabled = true;
      row.retrying = true;
      try {
        const res = await fetch(`api/jobs/${jobId}/pages/${page.num}/retry`, { method: "POST" });
        if (!res.ok) throw new Error();
        const queued = await res.json();
        // live events may already have moved the page on; only apply this reply if they haven't
        if (row.status !== "queued" && row.status !== "running" && row.retrying) updatePage(queued);
        listen(jobId);  // reopen the live stream if it was closed because the job had finished
      } catch (_) {
        row.retrying = false;
        refs.retry.disabled = false;
        flash(refs.retry, "Retry failed");
      }
    });

    // keep rows in page order even if events arrive out of order
    const container = $("pages");
    const next = [...rows.keys()].filter((n) => n > page.num).sort((a, b) => a - b)[0];
    container.insertBefore(el, next ? rows.get(next).el : null);
    rows.set(page.num, row);
    return row;
  }

  function setEditing(row, on) {
    row.editing = on;
    row.refs.editor.hidden = !on;
    row.refs.scroll.hidden = on;
    if (on) {
      row.refs.textarea.value = row.text;
      row.refs.textarea.focus();
    } else {
      renderText(row.refs.content, { text: row.text, status: "done" });
    }
  }

  function renderText(target, page) {
    const text = page.text || "";
    target.classList.toggle("is-empty", !text);
    if (!text) {
      target.textContent = {
        queued: "Waiting for a free slot…", running: "Transcribing this page…",
        failed: "No text was extracted. Use Retry to try again.", blank: "This page has no text.",
      }[page.status] || "No text.";
      return;
    }
    target.innerHTML = escapeHtml(text).replace(
      TAG_RE, (_, name) => `<span class="tag ${TAG_CLASS[name]}">&lt;${name}&gt;</span>`
    );
  }

  // ---------- helpers ----------

  function setPill(el, status) {
    el.className = el.className.replace(/\bis-\S+/g, "").trim() + ` is-${status}`;
    el.textContent = STATUS_LABEL[status] || status;
  }

  function flash(btn, label) {
    const original = btn.dataset.label || btn.textContent;
    btn.dataset.label = original;
    btn.textContent = label;
    setTimeout(() => { btn.textContent = original; }, 1400);
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
})();

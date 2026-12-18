(() => {
  const state = {
    categories: [],
    styles: [],
    activeCategory: "all",
    searchQuery: "",
    selectedStyleId: null,
    viewMode: "split",
    sliderPct: 50,
    zoom: 1,
    panX: 0,
    panY: 0,
    photoFile: null,
    originalUrl: null,
    resultUrl: null,
    resultBlob: null,
    requestSeq: 0,
    abortController: null,
  };

  // DOM elements
  const fileInput = document.getElementById("fileInput");
  const uploadBtn = document.getElementById("uploadBtn");
  const dropzoneUploadBtn = document.getElementById("dropzoneUploadBtn");
  const samplePhotoBtn = document.getElementById("samplePhotoBtn");
  const downloadBtn = document.getElementById("downloadBtn");
  const applyBtn = document.getElementById("applyBtn");
  const canvasShell = document.getElementById("canvasShell");
  const dropzone = document.getElementById("dropzone");

  const splitViewer = document.getElementById("splitViewer");
  const compareFrame = document.getElementById("compareFrame");
  const originalImgSplit = document.getElementById("originalImgSplit");
  const resultImgSplit = document.getElementById("resultImgSplit");
  const beforeClip = document.getElementById("beforeClip");
  const sliderLine = document.getElementById("sliderLine");
  const styleTagSplit = document.getElementById("styleTagSplit");

  const singleViewer = document.getElementById("singleViewer");
  const singleImg = document.getElementById("singleImg");
  const singleTag = document.getElementById("singleTag");

  const sideViewer = document.getElementById("sideViewer");
  const sideOrigImg = document.getElementById("sideOrigImg");
  const sideResultImg = document.getElementById("sideResultImg");
  const sideResultTag = document.getElementById("sideResultTag");

  const zoomHud = document.getElementById("zoomHud");
  const zoomOutBtn = document.getElementById("zoomOutBtn");
  const zoomResetBtn = document.getElementById("zoomResetBtn");
  const zoomInBtn = document.getElementById("zoomInBtn");

  const loadingOverlay = document.getElementById("loadingOverlay");
  const loadingTitle = document.getElementById("loadingTitle");
  const loadingSub = document.getElementById("loadingSub");
  const renderMeta = document.getElementById("renderMeta");
  const errorBanner = document.getElementById("errorBanner");

  const strengthRange = document.getElementById("strengthRange");
  const strengthVal = document.getElementById("strengthVal");
  const preserveColorToggle = document.getElementById("preserveColorToggle");
  const resolutionSelect = document.getElementById("resolutionSelect");

  const cacheStatus = document.getElementById("cacheStatus");
  const styleCount = document.getElementById("styleCount");
  const searchInput = document.getElementById("searchInput");
  const categoryTabs = document.getElementById("categoryTabs");
  const styleGrid = document.getElementById("styleGrid");
  const selectedTitle = document.getElementById("selectedTitle");
  const selectedDesc = document.getElementById("selectedDesc");

  function showError(msg) {
    if (!msg) {
      errorBanner.classList.add("hidden");
      errorBanner.textContent = "";
      return;
    }
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function getSelectedStyle() {
    return state.styles.find((s) => s.id === state.selectedStyleId) || null;
  }

  function updateCachePill() {
    const ready = state.styles.filter((s) => s.cached).length;
    cacheStatus.textContent = `${ready} / ${state.styles.length} styles ready locally`;
  }

  function updateSelectedFooter() {
    const style = getSelectedStyle();
    if (!style) {
      selectedTitle.textContent = "Select a style";
      selectedDesc.textContent =
        "Click any style card to transform your uploaded photo. First-time neural models download once and cache locally.";
      return;
    }
    const statusText = style.cached
      ? "Cached locally"
      : `Downloads ~${style.size_mb.toFixed(1)} MB on first use`;
    selectedTitle.textContent = `${style.name} — ${style.artist}`;
    selectedDesc.textContent = `${style.description} (${statusText} · ${style.source_label})`;
  }

  function renderCategories() {
    categoryTabs.innerHTML = "";
    for (const cat of state.categories) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cat-tab" + (cat.id === state.activeCategory ? " active" : "");
      btn.textContent = cat.label;
      btn.addEventListener("click", () => {
        state.activeCategory = cat.id;
        renderCategories();
        renderStyleGrid();
      });
      categoryTabs.appendChild(btn);
    }
  }

  function renderStyleGrid() {
    const q = state.searchQuery.trim().toLowerCase();
    const filtered = state.styles.filter((s) => {
      if (state.activeCategory !== "all" && s.category !== state.activeCategory) {
        return false;
      }
      if (!q) return true;
      return (
        s.name.toLowerCase().includes(q) ||
        s.artist.toLowerCase().includes(q) ||
        s.description.toLowerCase().includes(q) ||
        s.badge.toLowerCase().includes(q)
      );
    });

    styleCount.textContent = `${filtered.length} style${filtered.length === 1 ? "" : "s"}`;
    styleGrid.innerHTML = "";

    for (const style of filtered) {
      const card = document.createElement("div");
      card.className = "style-card" + (style.id === state.selectedStyleId ? " selected" : "");
      card.setAttribute("role", "option");
      card.setAttribute("tabindex", "0");
      card.setAttribute("aria-selected", String(style.id === state.selectedStyleId));

      const [c1, c2, c3] = style.palette;
      const cacheLabel = style.cached
        ? style.size_mb === 0
          ? "Instant"
          : "Ready"
        : `~${style.size_mb.toFixed(0)} MB`;

      card.innerHTML = `
        <div class="style-swatch" style="background: linear-gradient(135deg, ${c1} 0%, ${c2} 52%, ${c3} 100%);">
          <img class="style-preview-img" src="static/previews/${style.id}.jpg?v=2" alt="${style.name} example" loading="lazy" onerror="this.style.display='none'" />
          <span class="swatch-badge">${style.badge}</span>
          <span class="cache-dot ${style.cached ? "ready" : ""}" title="${style.cached ? "Ready locally" : "Downloads on first use"}"></span>
        </div>
        <div class="style-body">
          <span class="style-name">${style.name}</span>
          <div class="style-subrow">
            <span class="style-artist">${style.artist}</span>
            <span class="style-meta">${cacheLabel}</span>
          </div>
        </div>
      `;

      const selectAndApply = () => {
        state.selectedStyleId = style.id;
        renderStyleGrid();
        updateSelectedFooter();
        if (state.photoFile) {
          runStylize();
        }
      };

      card.addEventListener("click", selectAndApply);
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectAndApply();
        }
      });

      styleGrid.appendChild(card);
    }
  }

  function updateSliderVisuals() {
    const pct = Math.max(0, Math.min(100, state.sliderPct));
    beforeClip.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    sliderLine.style.left = `${pct}%`;
  }

  function applyZoomTransform() {
    if (state.zoom <= 1.005) {
      state.zoom = 1;
      state.panX = 0;
      state.panY = 0;
    } else {
      const refRect = canvasShell.getBoundingClientRect();
      const maxX = (refRect.width * (state.zoom - 1)) / 2 + 120;
      const maxY = (refRect.height * (state.zoom - 1)) / 2 + 120;
      state.panX = Math.max(-maxX, Math.min(maxX, state.panX));
      state.panY = Math.max(-maxY, Math.min(maxY, state.panY));
    }

    const t = `translate(${state.panX.toFixed(1)}px, ${state.panY.toFixed(1)}px) scale(${state.zoom.toFixed(4)})`;
    compareFrame.style.transform = t;
    singleImg.style.transform = t;
    sideOrigImg.style.transform = t;
    sideResultImg.style.transform = t;

    const zoomed = state.zoom > 1.005;
    [splitViewer, singleViewer, sideViewer].forEach((v) => {
      v.classList.toggle("is-zoomed", zoomed);
    });
    zoomResetBtn.textContent = `${Math.round(state.zoom * 100)}%`;
  }

  function resetZoom() {
    state.zoom = 1;
    state.panX = 0;
    state.panY = 0;
    applyZoomTransform();
  }

  function zoomAt(targetZoom, clientX = null, clientY = null) {
    const oldZoom = state.zoom;
    const newZoom = Math.max(1, Math.min(6, targetZoom));
    if (Math.abs(newZoom - oldZoom) < 1e-4) return;

    if (clientX !== null && clientY !== null && newZoom > 1.005) {
      // Anchor zoom to the active pane center so Side-by-Side zooms both panes accurately
      let anchorEl = canvasShell;
      if (state.viewMode === "side") {
        const panes = sideViewer.querySelectorAll(".side-pane");
        for (const p of panes) {
          const r = p.getBoundingClientRect();
          if (clientX >= r.left && clientX <= r.right && clientY >= r.top && clientY <= r.bottom) {
            anchorEl = p;
            break;
          }
        }
      }
      const rect = anchorEl.getBoundingClientRect();
      const dx = clientX - (rect.left + rect.width / 2);
      const dy = clientY - (rect.top + rect.height / 2);
      const ratio = newZoom / oldZoom;
      state.panX = dx - (dx - state.panX) * ratio;
      state.panY = dy - (dy - state.panY) * ratio;
    }

    state.zoom = newZoom;
    applyZoomTransform();
  }

  function refreshViewerVisibility() {
    if (!state.originalUrl) {
      dropzone.classList.remove("hidden");
      splitViewer.classList.add("hidden");
      singleViewer.classList.add("hidden");
      sideViewer.classList.add("hidden");
      zoomHud.classList.add("hidden");
      applyBtn.disabled = true;
      downloadBtn.disabled = true;
      return;
    }

    dropzone.classList.add("hidden");
    zoomHud.classList.remove("hidden");
    applyBtn.disabled = !state.selectedStyleId;
    downloadBtn.disabled = !state.resultBlob;

    const style = getSelectedStyle();
    const label = style ? style.name : "Stylized";
    styleTagSplit.textContent = label;
    sideResultTag.textContent = label;

    const hasResult = Boolean(state.resultUrl);

    if (!hasResult || state.viewMode === "original") {
      splitViewer.classList.add("hidden");
      sideViewer.classList.add("hidden");
      singleViewer.classList.remove("hidden");
      singleImg.src = state.originalUrl;
      singleTag.textContent = "Original";
      return;
    }

    if (state.viewMode === "split") {
      singleViewer.classList.add("hidden");
      sideViewer.classList.add("hidden");
      splitViewer.classList.remove("hidden");
      originalImgSplit.src = state.originalUrl;
      resultImgSplit.src = state.resultUrl;
      updateSliderVisuals();
    } else if (state.viewMode === "result") {
      splitViewer.classList.add("hidden");
      sideViewer.classList.add("hidden");
      singleViewer.classList.remove("hidden");
      singleImg.src = state.resultUrl;
      singleTag.textContent = label;
    } else if (state.viewMode === "side") {
      splitViewer.classList.add("hidden");
      singleViewer.classList.add("hidden");
      sideViewer.classList.remove("hidden");
      sideOrigImg.src = state.originalUrl;
      sideResultImg.src = state.resultUrl;
    }
  }

  async function prepareUploadFile(file) {
    // Downscale huge camera photos (e.g. 20 MP) once in the browser to max 1600px
    // so switching styles doesn't re-upload and decode tens of megapixels every click.
    const MAX_WORKING_DIM = 1600;
    try {
      const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
      const longest = Math.max(bitmap.width, bitmap.height);
      if (longest <= MAX_WORKING_DIM) {
        bitmap.close();
        return file;
      }
      const scale = MAX_WORKING_DIM / longest;
      const w = Math.max(64, Math.round(bitmap.width * scale));
      const h = Math.max(64, Math.round(bitmap.height * scale));
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(bitmap, 0, 0, w, h);
      bitmap.close();
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.94));
      if (!blob) return file;
      const cleanName = file.name.replace(/\.[^.]+$/, "") + ".jpg";
      return new File([blob], cleanName, { type: "image/jpeg" });
    } catch {
      return file;
    }
  }

  async function loadPhotoFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showError("Please choose a valid image file (JPG, PNG, or WebP).");
      return;
    }
    showError(null);
    const prepared = await prepareUploadFile(file);
    if (state.originalUrl) URL.revokeObjectURL(state.originalUrl);
    if (state.resultUrl) URL.revokeObjectURL(state.resultUrl);

    state.photoFile = prepared;
    state.originalUrl = URL.createObjectURL(prepared);
    state.resultUrl = null;
    state.resultBlob = null;
    resetZoom();
    renderMeta.textContent = `Loaded: ${file.name} · Select a style or click Apply`;
    refreshViewerVisibility();
  }

  async function runStylize() {
    const style = getSelectedStyle();
    if (!state.photoFile || !style) return;

    if (state.abortController) {
      state.abortController.abort();
    }
    const controller = new AbortController();
    state.abortController = controller;
    const seq = ++state.requestSeq;

    showError(null);
    loadingTitle.textContent = style.cached
      ? `Painting "${style.name}"...`
      : `Downloading & painting "${style.name}"...`;
    loadingSub.textContent = style.cached
      ? `${style.artist} · running locally`
      : `First-time download (~${style.size_mb.toFixed(1)} MB) — cached locally afterward`;
    loadingOverlay.classList.remove("hidden");

    const form = new FormData();
    form.append("image", state.photoFile);
    form.append("style_id", style.id);
    form.append("strength", (Number(strengthRange.value) / 100).toFixed(2));
    form.append("preserve_color", String(preserveColorToggle.checked));
    form.append("max_dim", resolutionSelect.value);

    try {
      const resp = await fetch("api/stylize", {
        method: "POST",
        body: form,
        signal: controller.signal,
      });

      if (!resp.ok) {
        let detail = `Server error (${resp.status})`;
        try {
          const data = await resp.json();
          if (data.detail) detail = data.detail;
        } catch {}
        throw new Error(detail);
      }

      const blob = await resp.blob();
      if (seq !== state.requestSeq) return; // superseded by newer click

      const outW = resp.headers.get("X-Output-Width");
      const outH = resp.headers.get("X-Output-Height");
      const elapsedMs = Number(resp.headers.get("X-Elapsed-Ms") || "0");

      if (state.resultUrl) URL.revokeObjectURL(state.resultUrl);
      state.resultBlob = blob;
      state.resultUrl = URL.createObjectURL(blob);

      if (!style.cached) {
        style.cached = true;
        updateCachePill();
        renderStyleGrid();
        updateSelectedFooter();
      }

      const secs = (elapsedMs / 1000).toFixed(2);
      renderMeta.textContent = `${style.name} · ${outW}×${outH} · ${secs}s`;
      refreshViewerVisibility();
    } catch (err) {
      if (err.name === "AbortError") return;
      showError(err.message || "Failed to stylize image.");
    } finally {
      if (seq === state.requestSeq) {
        loadingOverlay.classList.add("hidden");
      }
    }
  }

  function createSamplePhoto() {
    // Draw a crisp, colorful scenic harbor landscape on an offscreen canvas
    const c = document.createElement("canvas");
    c.width = 960;
    c.height = 640;
    const ctx = c.getContext("2d");

    // Sunset sky gradient
    const sky = ctx.createLinearGradient(0, 0, 0, 380);
    sky.addColorStop(0, "#1d3557");
    sky.addColorStop(0.45, "#457b9d");
    sky.addColorStop(0.78, "#f4a261");
    sky.addColorStop(1, "#e76f51");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, 960, 380);

    // Sun glow
    const sun = ctx.createRadialGradient(690, 220, 12, 690, 220, 150);
    sun.addColorStop(0, "#fff3b0");
    sun.addColorStop(0.35, "rgba(255, 214, 102, 0.7)");
    sun.addColorStop(1, "rgba(255, 160, 80, 0)");
    ctx.fillStyle = sun;
    ctx.fillRect(500, 50, 380, 320);

    // Distant mountains
    ctx.fillStyle = "#2b425c";
    ctx.beginPath();
    ctx.moveTo(0, 380);
    ctx.lineTo(130, 235);
    ctx.lineTo(290, 310);
    ctx.lineTo(470, 200);
    ctx.lineTo(640, 305);
    ctx.lineTo(820, 245);
    ctx.lineTo(960, 320);
    ctx.lineTo(960, 380);
    ctx.closePath();
    ctx.fill();

    // Closer hills
    ctx.fillStyle = "#1f3347";
    ctx.beginPath();
    ctx.moveTo(0, 380);
    ctx.lineTo(90, 300);
    ctx.lineTo(260, 345);
    ctx.lineTo(410, 290);
    ctx.lineTo(570, 360);
    ctx.lineTo(960, 340);
    ctx.lineTo(960, 380);
    ctx.closePath();
    ctx.fill();

    // Water reflection
    const sea = ctx.createLinearGradient(0, 380, 0, 640);
    sea.addColorStop(0, "#c86d51");
    sea.addColorStop(0.35, "#365c7d");
    sea.addColorStop(1, "#102136");
    ctx.fillStyle = sea;
    ctx.fillRect(0, 380, 960, 260);

    // Sun shimmer on water
    for (let i = 0; i < 18; i++) {
      const y = 392 + i * 12;
      const w = Math.max(24, 140 - i * 5);
      ctx.fillStyle = `rgba(255, 227, 140, ${0.48 - i * 0.022})`;
      ctx.fillRect(690 - w / 2 + Math.sin(i * 1.7) * 14, y, w, 4);
    }

    // Sailboat silhouette & sails
    ctx.fillStyle = "#161925";
    ctx.beginPath();
    ctx.moveTo(310, 445);
    ctx.lineTo(455, 445);
    ctx.lineTo(432, 472);
    ctx.lineTo(330, 472);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#f8f4e3";
    ctx.beginPath();
    ctx.moveTo(382, 275);
    ctx.lineTo(382, 438);
    ctx.lineTo(322, 438);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#ebd9b4";
    ctx.beginPath();
    ctx.moveTo(390, 295);
    ctx.lineTo(390, 438);
    ctx.lineTo(445, 438);
    ctx.closePath();
    ctx.fill();

    // Foreground cypress trees on left cliff
    ctx.fillStyle = "#101b24";
    ctx.beginPath();
    ctx.moveTo(0, 640);
    ctx.lineTo(0, 450);
    ctx.quadraticCurveTo(130, 470, 210, 640);
    ctx.closePath();
    ctx.fill();

    const drawTree = (x, baseY, h, w) => {
      ctx.beginPath();
      ctx.moveTo(x, baseY - h);
      ctx.quadraticCurveTo(x + w, baseY - h * 0.35, x + w * 0.45, baseY);
      ctx.lineTo(x - w * 0.45, baseY);
      ctx.quadraticCurveTo(x - w, baseY - h * 0.35, x, baseY - h);
      ctx.fill();
    };
    ctx.fillStyle = "#0d261e";
    drawTree(65, 515, 210, 34);
    drawTree(122, 535, 165, 26);

    // Coastal lighthouse on right
    ctx.fillStyle = "#f1faee";
    ctx.fillRect(830, 285, 28, 95);
    ctx.fillStyle = "#d62828";
    ctx.fillRect(830, 308, 28, 18);
    ctx.fillRect(830, 344, 28, 18);
    ctx.fillStyle = "#1d3557";
    ctx.beginPath();
    ctx.moveTo(824, 285);
    ctx.lineTo(844, 262);
    ctx.lineTo(864, 285);
    ctx.closePath();
    ctx.fill();

    c.toBlob((blob) => {
      if (!blob) return;
      const file = new File([blob], "sample_harbor_sunset.png", { type: "image/png" });
      loadPhotoFile(file);
    }, "image/png");
  }

  // ── Event wiring ──────────────────────────────────────────────────────────
  uploadBtn.addEventListener("click", () => fileInput.click());
  dropzoneUploadBtn.addEventListener("click", () => fileInput.click());
  samplePhotoBtn.addEventListener("click", createSamplePhoto);

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      loadPhotoFile(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  // Drag & Drop
  ["dragenter", "dragover"].forEach((evt) => {
    canvasShell.addEventListener(evt, (e) => {
      e.preventDefault();
      canvasShell.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    canvasShell.addEventListener(evt, (e) => {
      e.preventDefault();
      canvasShell.classList.remove("drag-over");
    });
  });

  canvasShell.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) loadPhotoFile(file);
  });

  // Comparison slider + Pan when zoomed
  let interactionMode = null; // "slider" | "pan" | null
  let panStartX = 0;
  let panStartY = 0;
  let panOriginX = 0;
  let panOriginY = 0;

  function setSliderFromPointer(clientX) {
    const rect = compareFrame.getBoundingClientRect();
    if (!rect.width) return;
    state.sliderPct = ((clientX - rect.left) / rect.width) * 100;
    updateSliderVisuals();
  }

  function startPan(el, e) {
    interactionMode = "pan";
    panStartX = e.clientX;
    panStartY = e.clientY;
    panOriginX = state.panX;
    panOriginY = state.panY;
    el.setPointerCapture(e.pointerId);
    [splitViewer, singleViewer, sideViewer].forEach((v) => v.classList.add("is-panning"));
  }

  function endInteraction() {
    interactionMode = null;
    [splitViewer, singleViewer, sideViewer].forEach((v) => v.classList.remove("is-panning"));
  }

  splitViewer.addEventListener("pointerdown", (e) => {
    if (!state.originalUrl || e.button !== 0) return;
    const lineRect = sliderLine.getBoundingClientRect();
    const nearSlider = Math.abs(e.clientX - (lineRect.left + lineRect.width / 2)) <= 26;
    if (state.zoom <= 1.005 || nearSlider) {
      interactionMode = "slider";
      splitViewer.setPointerCapture(e.pointerId);
      setSliderFromPointer(e.clientX);
    } else {
      startPan(splitViewer, e);
    }
  });

  splitViewer.addEventListener("pointermove", (e) => {
    if (interactionMode === "slider") {
      setSliderFromPointer(e.clientX);
    } else if (interactionMode === "pan") {
      state.panX = panOriginX + (e.clientX - panStartX);
      state.panY = panOriginY + (e.clientY - panStartY);
      applyZoomTransform();
    }
  });

  [singleViewer, sideViewer].forEach((viewer) => {
    viewer.addEventListener("pointerdown", (e) => {
      if (!state.originalUrl || e.button !== 0 || state.zoom <= 1.005) return;
      startPan(viewer, e);
    });
    viewer.addEventListener("pointermove", (e) => {
      if (interactionMode !== "pan") return;
      state.panX = panOriginX + (e.clientX - panStartX);
      state.panY = panOriginY + (e.clientY - panStartY);
      applyZoomTransform();
    });
  });

  [splitViewer, singleViewer, sideViewer].forEach((viewer) => {
    ["pointerup", "pointercancel"].forEach((evt) => {
      viewer.addEventListener(evt, endInteraction);
    });
    viewer.addEventListener("dblclick", () => {
      if (state.originalUrl) resetZoom();
    });
  });

  // Mouse wheel & trackpad zoom
  canvasShell.addEventListener(
    "wheel",
    (e) => {
      if (!state.originalUrl) return;
      e.preventDefault();
      // Normalize pixel/line delta across mouse wheels and Mac trackpads
      const delta = e.deltaMode === 1 ? e.deltaY * 18 : e.deltaY;
      const factor = Math.exp(-delta * 0.0022);
      zoomAt(state.zoom * factor, e.clientX, e.clientY);
    },
    { passive: false }
  );

  zoomInBtn.addEventListener("click", () => zoomAt(state.zoom * 1.35));
  zoomOutBtn.addEventListener("click", () => zoomAt(state.zoom / 1.35));
  zoomResetBtn.addEventListener("click", resetZoom);

  // View mode tabs
  document.querySelectorAll(".view-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".view-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      state.viewMode = tab.dataset.view;
      resetZoom();
      refreshViewerVisibility();
    });
  });

  // Controls
  strengthRange.addEventListener("input", () => {
    strengthVal.textContent = `${strengthRange.value}%`;
  });
  strengthRange.addEventListener("change", () => {
    if (state.photoFile && state.selectedStyleId && state.resultUrl) runStylize();
  });

  applyBtn.addEventListener("click", runStylize);
  preserveColorToggle.addEventListener("change", () => {
    if (state.photoFile && state.selectedStyleId && state.resultUrl) runStylize();
  });
  resolutionSelect.addEventListener("change", () => {
    if (state.photoFile && state.selectedStyleId && state.resultUrl) runStylize();
  });

  searchInput.addEventListener("input", () => {
    state.searchQuery = searchInput.value;
    renderStyleGrid();
  });

  downloadBtn.addEventListener("click", () => {
    if (!state.resultBlob || !state.photoFile) return;
    const style = getSelectedStyle();
    const base = state.photoFile.name.replace(/\.[^.]+$/, "");
    const suffix = style ? style.id : "styled";
    const a = document.createElement("a");
    a.href = state.resultUrl;
    a.download = `${base}_${suffix}.png`;
    a.click();
  });

  // ── Init ──────────────────────────────────────────────────────────────────
  async function init() {
    try {
      const resp = await fetch("api/styles");
      const data = await resp.json();
      state.categories = data.categories || [];
      state.styles = data.styles || [];
      if (state.styles.length > 0) {
        state.selectedStyleId = state.styles[0].id;
      }
      updateCachePill();
      renderCategories();
      renderStyleGrid();
      updateSelectedFooter();
      refreshViewerVisibility();
    } catch (err) {
      showError("Could not load style catalog from server.");
    }
  }

  init();
})();

(() => {
  const MAX_IMAGE = 10 * 1024 * 1024;
  const modes = {
    image: { endpoint: "/api/detect/", field: "image", accept: "image/jpeg,image/png",
             title: "Drop a room photo here or click to choose", hint: "JPG or PNG, up to 10 MB" },
    video: { endpoint: "/api/detect-video/", field: "video", accept: "video/*",
             title: "Drop a short room video here or click to choose", hint: "Up to 30 seconds; 1 frame per second is analysed" },
  };
  let mode = "image";
  let file = null;

  const $ = (id) => document.getElementById(id);
  const input = $("file-input"), dz = $("dropzone"), btn = $("submit-btn"), err = $("error");

  function showError(msg) { err.textContent = msg; err.hidden = !msg; }

  function setFile(f) {
    file = f || null;
    $("file-name").textContent = file ? `${file.name} (${(file.size / 1048576).toFixed(1)} MB)` : "";
    showError("");
    if (file && mode === "image") {
      if (!/\.(jpe?g|png)$/i.test(file.name)) { showError("Please choose a JPG or PNG image."); file = null; }
      else if (file.size > MAX_IMAGE) { showError("Image is larger than 10 MB."); file = null; }
    }
    btn.disabled = !file;
  }

  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("active", x === b));
    mode = b.dataset.mode;
    input.accept = modes[mode].accept;
    $("drop-title").textContent = modes[mode].title;
    $("drop-hint").textContent = modes[mode].hint;
    input.value = ""; setFile(null);
  }));

  input.addEventListener("change", () => setFile(input.files[0]));
  ["dragenter", "dragover"].forEach((e) => dz.addEventListener(e, (ev) => { ev.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((e) => dz.addEventListener(e, (ev) => { ev.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (ev) => setFile(ev.dataTransfer.files[0]));

  $("upload-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if (!file) return;
    const body = new FormData();
    body.append(modes[mode].field, file);
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span>Detecting…';
    showError("");
    try {
      const res = await fetch(modes[mode].endpoint, { method: "POST", body });
      const data = await res.json().catch(() => ({ error: `Server error (${res.status})` }));
      if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
      render(data);
    } catch (e) {
      showError(e.message);
    } finally {
      btn.disabled = !file;
      btn.textContent = "Detect furniture";
    }
  });

  function render(data) {
    $("result").hidden = false;
    $("annotated").src = data.annotated_url;
    const tbody = document.querySelector("#counts tbody");
    tbody.innerHTML = "";
    const entries = Object.entries(data.counts);
    for (const [cls, n] of entries) {
      const tr = document.createElement("tr");
      const a = document.createElement("td"); a.textContent = cls.replace("_", " ");
      const b = document.createElement("td"); b.className = "num"; b.textContent = n;
      tr.append(a, b); tbody.append(tr);
    }
    $("total").textContent = entries.reduce((s, [, n]) => s + n, 0);
    $("counts").hidden = entries.length === 0;
    $("empty").hidden = !data.message;
    $("empty").textContent = data.message || "";
    const extra = data.frames_analyzed ? ` · ${data.frames_analyzed} frames` : "";
    $("meta").textContent = `${data.inference_ms} ms · ${data.model}${extra}`;
    $("frame-note").hidden = data.best_frame_second == null;
    if (data.best_frame_second != null) {
      $("frame-note").textContent = `Counts are the most of each item seen in any single frame. Shown: frame at ${data.best_frame_second}s.`;
    }
    $("detail-link").href = `/history/${data.id}/`;
    $("result").scrollIntoView({ behavior: "smooth", block: "start" });
  }
})();

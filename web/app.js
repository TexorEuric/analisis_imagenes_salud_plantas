const form = document.querySelector("#analysis-form");
const fileInput = document.querySelector("#file-input");
const dropZone = document.querySelector("#drop-zone");
const fileName = document.querySelector("#file-name");
const exampleButton = document.querySelector("#example-button");
const analyzeButton = document.querySelector("#analyze-button");
const buttonLabel = document.querySelector("#button-label");
const downloadButton = document.querySelector("#download-button");
const factors = form.querySelector("fieldset");
const status = document.querySelector("#status");
const descriptors = document.querySelector("#descriptors");
const instanceRows = document.querySelector("#instance-rows");
const instanceCount = document.querySelector("#instance-count");
const coverage = document.querySelector("#coverage");
const appliedFactor = document.querySelector("#applied-factor");
const previews = Object.fromEntries(
  Array.from(document.querySelectorAll("[data-view]"), frame => [frame.dataset.view, frame.querySelector("img")]),
);
const number = new Intl.NumberFormat("es-MX", { maximumFractionDigits: 3 });
const maxUpload = 8 * 1024 * 1024;

let selectedFile = null;
let previewUrl = null;
let instances = [];
let busy = false;

function setStatus(message, error = false) {
  status.textContent = message;
  status.classList.toggle("is-error", error);
}

function setBusy(value) {
  busy = value;
  analyzeButton.disabled = value || !selectedFile;
  dropZone.disabled = value;
  exampleButton.disabled = value;
  factors.disabled = value;
  buttonLabel.textContent = value ? "Procesando…" : "Analizar imagen";
}

function setPreview(name, url) {
  const img = previews[name];
  img.hidden = !url;
  if (url) {
    img.src = url;
  } else {
    img.removeAttribute("src");
  }
}

function clearResults() {
  instances = [];
  setPreview("mascara", null);
  setPreview("segmentacion", null);
  instanceCount.textContent = "—";
  coverage.textContent = "—";
  appliedFactor.textContent = "—";
  instanceRows.replaceChildren();
  descriptors.hidden = true;
  downloadButton.hidden = true;
}

function selectFile(file) {
  if (!file || file.size === 0 || file.size > maxUpload) {
    setStatus("Selecciona un archivo de imagen de hasta 8 MB.", true);
    return false;
  }
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)
      && !/\.(jpe?g|png|webp)$/i.test(file.name)) {
    setStatus("Selecciona una imagen JPG, PNG o WebP.", true);
    return false;
  }
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
  }
  selectedFile = file;
  previewUrl = URL.createObjectURL(file);
  fileName.textContent = file.name;
  fileName.hidden = false;
  setPreview("original", previewUrl);
  clearResults();
  setStatus("");
  analyzeButton.disabled = busy;
  return true;
}

function showResults(result) {
  for (const [name, url] of Object.entries(result.vistas)) {
    setPreview(name, url);
  }
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  instances = result.instancias;
  instanceCount.textContent = number.format(instances.length);
  coverage.textContent = `${number.format(result.cobertura)} %`;
  appliedFactor.textContent = result.umbral.toFixed(2);

  const columns = [
    "label_watershed", "area_px", "glcm_contraste",
    "glcm_homogeneidad", "glcm_energia", "glcm_correlacion",
  ];
  for (const instance of instances) {
    const row = instanceRows.insertRow();
    for (const column of columns) {
      row.insertCell().textContent = number.format(instance[column]);
    }
  }

  const hasInstances = instances.length > 0;
  descriptors.hidden = !hasInstances;
  downloadButton.hidden = !hasInstances;
  setStatus(hasInstances
    ? "Análisis completado."
    : "No se detectaron instancias con este umbral. Prueba otro umbral o imagen.");
}

async function analyze() {
  const data = new FormData();
  data.append("imagen", selectedFile);
  data.append("factor", form.querySelector("input[name='factor']:checked").value);
  clearResults();
  setStatus("Procesando la imagen con Watershed…");

  const response = await fetch("/api/analizar", { method: "POST", body: data });
  if (!response.headers.get("content-type")?.includes("application/json")) {
    throw new Error("El servidor no pudo completar el análisis. Intenta de nuevo.");
  }
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.error);
  }
  showResults(result);
}

async function runAnalysis(loadExample = false) {
  if (busy || (!loadExample && !selectedFile)) {
    return;
  }
  setBusy(true);
  try {
    if (loadExample) {
      setStatus("Cargando la imagen de ejemplo…");
      const response = await fetch("/static/assets/hojas-ejemplo.jpg");
      if (!response.ok) {
        throw new Error("No se pudo cargar la imagen de ejemplo.");
      }
      const blob = await response.blob();
      if (!selectFile(new File([blob], "hojas-ejemplo.jpg", { type: blob.type }))) {
        return;
      }
    }
    await analyze();
  } catch (error) {
    setStatus(error instanceof TypeError
      ? "No se pudo conectar al servidor de análisis."
      : error.message, true);
  } finally {
    setBusy(false);
  }
}

dropZone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files.length && !busy) {
    selectFile(fileInput.files[0]);
  }
  fileInput.value = "";
});
dropZone.addEventListener("dragover", event => {
  event.preventDefault();
  if (!busy) {
    dropZone.classList.add("is-dragged");
  }
});
dropZone.addEventListener("dragleave", event => {
  if (!dropZone.contains(event.relatedTarget)) {
    dropZone.classList.remove("is-dragged");
  }
});
dropZone.addEventListener("drop", event => {
  event.preventDefault();
  dropZone.classList.remove("is-dragged");
  if (busy) {
    return;
  }
  if (event.dataTransfer.files.length !== 1) {
    setStatus("Arrastra una sola imagen para iniciar el análisis.", true);
    return;
  }
  selectFile(event.dataTransfer.files[0]);
});

factors.addEventListener("change", () => {
  clearResults();
  setStatus(selectedFile ? "Pulsa Analizar imagen para aplicar el nuevo umbral." : "");
});
form.addEventListener("submit", event => {
  event.preventDefault();
  runAnalysis();
});
exampleButton.addEventListener("click", () => runAnalysis(true));

downloadButton.addEventListener("click", () => {
  if (!instances.length) {
    return;
  }
  const columns = Object.keys(instances[0]);
  const rows = instances.map(instance => columns.map(column => instance[column]).join(","));
  const csv = [columns.join(","), ...rows].join("\r\n");
  const url = URL.createObjectURL(new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "descriptores-watershed.csv";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
});

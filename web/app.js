const form = document.querySelector("#analysis-form");
const fileInput = document.querySelector("#file-input");
const dropZone = document.querySelector("#drop-zone");
const fileName = document.querySelector("#file-name");
const exampleButton = document.querySelector("#example-button");
const analyzeButton = document.querySelector("#analyze-button");
const buttonLabel = document.querySelector("#button-label");
const downloadButton = document.querySelector("#download-button");
const status = document.querySelector("#status");
const descriptors = document.querySelector("#descriptors");
const instanceRows = document.querySelector("#instance-rows");
const instanceCount = document.querySelector("#instance-count");
const coverage = document.querySelector("#coverage");
const appliedFactor = document.querySelector("#applied-factor");
const diagnosis = document.querySelector("#diagnosis");
const diagnosisSpecies = document.querySelector("#diagnosis-species");
const diagnosisDisease = document.querySelector("#diagnosis-disease");
const diagnosisConfidence = document.querySelector("#diagnosis-confidence");
const diagnosisSource = document.querySelector("#diagnosis-source");
const diseaseLink = document.querySelector("#disease-link");
const speciesProbabilities = document.querySelector("#species-probabilities");
const diseaseProbabilities = document.querySelector("#disease-probabilities");
const previews = Object.fromEntries(
  Array.from(document.querySelectorAll("[data-view]"), frame => [frame.dataset.view, frame.querySelector("img")]),
);
const number = new Intl.NumberFormat("es-MX", { maximumFractionDigits: 3 });
const percentage = new Intl.NumberFormat("es-MX", { style: "percent", maximumFractionDigits: 1 });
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
  speciesProbabilities.replaceChildren();
  diseaseProbabilities.replaceChildren();
  diagnosis.hidden = true;
  diseaseLink.hidden = true;
  diseaseLink.removeAttribute("href");
  diagnosisSource.textContent = "";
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

function humanize(label) {
  return String(label).replaceAll("_", " ");
}

function renderProbabilities(list, probabilities, winner) {
  const entries = Object.entries(probabilities ?? {}).sort((a, b) => b[1] - a[1]);
  list.replaceChildren();
  for (const [label, value] of entries) {
    const item = document.createElement("li");
    if (label === winner) {
      item.classList.add("is-top");
    }
    const name = document.createElement("span");
    name.textContent = humanize(label);
    const score = document.createElement("strong");
    score.textContent = percentage.format(value);
    item.append(name, score);
    list.append(item);
  }
}

function showDiagnosis(result) {
  diagnosis.hidden = false;
  diagnosisSpecies.textContent = humanize(result.especie ?? "—");
  diagnosisDisease.textContent = humanize(result.enfermedad ?? "—");

  const speciesWinner = result.probabilidades_especie?.[result.especie] ?? 0;
  const diseaseWinner = result.probabilidades_enfermedad?.[result.enfermedad] ?? 0;
  diagnosisConfidence.textContent = `Confianza: ${percentage.format(speciesWinner)} en especie y ${percentage.format(diseaseWinner)} en enfermedad.`;

  renderProbabilities(speciesProbabilities, result.probabilidades_especie, result.especie);
  renderProbabilities(diseaseProbabilities, result.probabilidades_enfermedad, result.enfermedad);

  const info = result.info_enfermedad ?? {};
  diseaseLink.hidden = true;
  diseaseLink.removeAttribute("href");
  diagnosisSource.textContent = "";
  if (info.url) {
    diseaseLink.href = info.url;
    diseaseLink.textContent = info.fuente ? `Más información · ${info.fuente}` : "Más información";
    diseaseLink.hidden = false;
    diagnosisSource.textContent = info.idioma === "es"
      ? "Fuente de referencia en español."
      : "Fuente de referencia externa.";
  } else if (result.enfermedad === "Sano") {
    diagnosisSource.textContent = "La planta se clasificó como sana; no aplica una ficha de enfermedad.";
  } else {
    diagnosisSource.textContent = "No hay una liga curada disponible para esta enfermedad.";
  }
}

function showResults(result) {
  for (const [name, url] of Object.entries(result.vistas)) {
    setPreview(name, url);
  }
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  showDiagnosis(result);
  instances = result.instancias ?? [];
  instanceCount.textContent = number.format(instances.length);
  coverage.textContent = `${number.format(result.cobertura)} %`;
  appliedFactor.textContent = (result.umbral ?? 0.5).toFixed(2);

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
    : "Análisis completado. No se detectaron instancias de área suficiente; el diagnóstico se calculó con la información disponible.");
}

async function analyze() {
  const data = new FormData();
  data.append("imagen", selectedFile);
  data.append("factor", "0.5");
  clearResults();
  setStatus("Procesando la imagen con Watershed y los modelos…");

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

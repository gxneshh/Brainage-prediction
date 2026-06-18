// STATE MANAGEMENT FOR NEUROAGE DASHBOARD

const API_BASE = ""; // Relative path, same host

const state = {
    modelTrained: false,
    syntheticCount: 0,
    activeSessionId: null,
    
    // Viewing State
    activeAxis: "axial",
    currentSliceIdx: 32,
    saliencyToggled: false,
    saliencyOpacity: 0.5,
    maxSlices: {
        sagittal: 64,
        coronal: 64,
        axial: 64
    },
    
    // Patient Data
    chronologicalAge: 45,
    predictedAge: null,
    brainAgeGap: null,
    classification: null,
    
    // Upload/Selection State
    selectedFile: null,
    selectedSyntheticFile: "",
    
    // Training status
    trainingActive: false,
    trainingTimer: null
};

// CHART HANDLES
let cohortChart = null;
let trainingChart = null;

// DOM ELEMENTS
const DOM = {
    // Header
    modelStatus: document.getElementById("model-status"),
    deviceStatus: document.getElementById("device-status"),
    datasetStatus: document.getElementById("dataset-status"),
    
    // Setup
    syntheticSelect: document.getElementById("synthetic-select"),
    genAgeSlider: document.getElementById("gen-age-slider"),
    genAgeVal: document.getElementById("gen-age-val"),
    btnGenerateBrain: document.getElementById("btn-generate-brain"),
    fileInput: document.getElementById("file-input"),
    btnBrowseFile: document.getElementById("btn-browse-file"),
    dropZone: document.getElementById("drop-zone"),
    fileNameDisplay: document.getElementById("file-name-display"),
    selectedFileName: document.getElementById("selected-file-name"),
    chronoAgeInput: document.getElementById("chrono-age-input"),
    btnAnalyze: document.getElementById("btn-analyze"),
    
    // Training
    epochsInput: document.getElementById("epochs-input"),
    epochsVal: document.getElementById("epochs-val"),
    btnStartTraining: document.getElementById("btn-start-training"),
    trainingProgressContainer: document.getElementById("training-progress-container"),
    trainStatusText: document.getElementById("train-status-text"),
    trainProgressBar: document.getElementById("train-progress-bar"),
    currEpoch: document.getElementById("curr-epoch"),
    totalEpochs: document.getElementById("total-epochs"),
    currentMae: document.getElementById("current-mae"),
    
    // Viewer
    viewTabs: document.querySelectorAll(".view-tab"),
    mriViewport: document.querySelector(".mri-viewport"),
    viewerPlaceholder: document.getElementById("viewer-placeholder"),
    loadingOverlay: document.getElementById("loading-overlay"),
    sliceImage: document.getElementById("slice-image"),
    sliceSlider: document.getElementById("slice-slider"),
    sliceIndicator: document.getElementById("slice-indicator"),
    sliceNum: document.getElementById("slice-num"),
    saliencyToggle: document.getElementById("saliency-toggle"),
    opacitySlider: document.getElementById("opacity-slider"),
    saliencyLegend: document.getElementById("saliency-legend"),
    scanSessionId: document.getElementById("scan-session-id"),
    viewingPlane: document.getElementById("viewing-plane"),
    
    // Results
    predictedAgeDisplay: document.getElementById("predicted-age-display"),
    gaugeFill: document.getElementById("gauge-fill"),
    gapBox: document.getElementById("gap-box"),
    gapValue: document.getElementById("gap-value"),
    gapStatusLbl: document.getElementById("gap-status-lbl"),
    chronoDisplay: document.getElementById("chrono-display"),
    gapDisplayYears: document.getElementById("gap-display-years"),
    classificationDesc: document.getElementById("classification-desc"),
    recommendationsList: document.getElementById("recommendations-list")
};

// INIT APP
document.addEventListener("DOMContentLoaded", () => {
    initEventListeners();
    checkSystemStatus();
    loadSyntheticList();
    initCohortChart();
    
    // Poll system status every 10 seconds
    setInterval(checkSystemStatus, 10000);
});

// STATUS CHECK
async function checkSystemStatus() {
    try {
        const response = await fetch(`${API_BASE}/api/status`);
        const data = await response.json();
        
        state.modelTrained = data.model_trained;
        state.syntheticCount = data.synthetic_brains_count;
        
        // Update header badges
        const modelBadge = DOM.modelStatus.querySelector(".status-indicator");
        const modelLabel = DOM.modelStatus.querySelector(".status-label");
        if (data.model_trained) {
            modelBadge.className = "status-indicator";
            modelLabel.textContent = "Model: Trained & Active";
        } else {
            modelBadge.className = "status-indicator warning";
            modelLabel.textContent = "Model: Untrained (Using baseline)";
        }
        
        DOM.deviceStatus.querySelector(".status-label").textContent = `Device: ${data.device_running}`;
        DOM.datasetStatus.querySelector(".status-label").textContent = `Synthetic Brains: ${data.synthetic_brains_count}`;
        
        // Handle background training status check
        if (data.training_active && !state.trainingActive) {
            startTrainingPolling();
        }
    } catch (err) {
        console.error("Failed to fetch system status:", err);
    }
}

// LOAD SYNTHETIC BRAINS DROPDOWN
async function loadSyntheticList() {
    try {
        const response = await fetch(`${API_BASE}/api/synthetic/list`);
        const data = await response.json();
        
        DOM.syntheticSelect.innerHTML = "";
        
        if (data.length === 0) {
            const opt = document.createElement("option");
            opt.value = "";
            opt.textContent = "-- No brains generated yet --";
            DOM.syntheticSelect.appendChild(opt);
            return;
        }
        
        const defaultOpt = document.createElement("option");
        defaultOpt.value = "";
        defaultOpt.textContent = "-- Choose synthetic brain --";
        DOM.syntheticSelect.appendChild(defaultOpt);
        
        data.forEach(brain => {
            const opt = document.createElement("option");
            opt.value = brain.filename;
            opt.textContent = `Synthetic Patient (Simulated Age: ${brain.age})`;
            DOM.syntheticSelect.appendChild(opt);
        });
        
        if (state.selectedSyntheticFile) {
            DOM.syntheticSelect.value = state.selectedSyntheticFile;
        }
    } catch (err) {
        console.error("Failed to load synthetic brains:", err);
    }
}

// EVENT LISTENERS
function initEventListeners() {
    // Generate Slider
    DOM.genAgeSlider.addEventListener("input", (e) => {
        DOM.genAgeVal.textContent = `${e.target.value} yrs`;
    });
    
    // Epochs Slider
    DOM.epochsInput.addEventListener("input", (e) => {
        DOM.epochsVal.textContent = e.target.value;
    });
    
    // Generate Button
    DOM.btnGenerateBrain.addEventListener("click", generateSyntheticBrain);
    
    // File Browse/Drag Drop
    DOM.btnBrowseFile.addEventListener("click", () => DOM.fileInput.click());
    DOM.fileInput.addEventListener("change", handleFileSelect);
    
    DOM.dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        DOM.dropZone.classList.add("dragover");
    });
    
    DOM.dropZone.addEventListener("dragleave", () => {
        DOM.dropZone.classList.remove("dragover");
    });
    
    DOM.dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        DOM.dropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            setUploadedFile(e.dataTransfer.files[0]);
        }
    });
    
    // Selection Dropdown change
    DOM.syntheticSelect.addEventListener("change", (e) => {
        state.selectedSyntheticFile = e.target.value;
        if (e.target.value) {
            // Clear uploaded file if synthetic selected
            clearUploadedFile();
        }
        updateAnalyzeButtonState();
    });
    
    // Chronological Age change
    DOM.chronoAgeInput.addEventListener("input", (e) => {
        state.chronologicalAge = parseInt(e.target.value) || 45;
    });
    
    // Analyze Button
    DOM.btnAnalyze.addEventListener("click", runPredictionAnalysis);
    
    // Training Button
    DOM.btnStartTraining.addEventListener("click", startModelTraining);
    
    // Slice Slider
    DOM.sliceSlider.addEventListener("input", (e) => {
        state.currentSliceIdx = parseInt(e.target.value);
        DOM.sliceNum.textContent = state.currentSliceIdx;
        DOM.sliceIndicator.textContent = state.currentSliceIdx;
        renderSliceImage();
    });
    
    // Tabs
    DOM.viewTabs.forEach(tab => {
        tab.addEventListener("click", (e) => {
            DOM.viewTabs.forEach(t => t.classList.remove("active"));
            e.target.classList.add("active");
            state.activeAxis = e.target.dataset.axis;
            DOM.viewingPlane.textContent = e.target.textContent;
            
            // Adjust slider max based on plane dimensions
            const maxVal = state.maxSlices[state.activeAxis] - 1;
            DOM.sliceSlider.max = maxVal;
            if (state.currentSliceIdx > maxVal) {
                state.currentSliceIdx = Math.floor(maxVal / 2);
            }
            DOM.sliceSlider.value = state.currentSliceIdx;
            DOM.sliceNum.textContent = state.currentSliceIdx;
            DOM.sliceIndicator.textContent = state.currentSliceIdx;
            
            renderSliceImage();
        });
    });
    
    // Saliency Toggles
    DOM.saliencyToggle.addEventListener("change", (e) => {
        state.saliencyToggled = e.target.checked;
        DOM.opacitySlider.disabled = !state.saliencyToggled;
        DOM.saliencyLegend.style.opacity = state.saliencyToggled ? "1" : "0.3";
        renderSliceImage();
    });
    
    DOM.opacitySlider.addEventListener("input", (e) => {
        state.saliencyOpacity = parseFloat(e.target.value);
        renderSliceImage();
    });
}

// FILE SELECTION ACTIONS
function handleFileSelect(e) {
    if (e.target.files.length > 0) {
        setUploadedFile(e.target.files[0]);
    }
}

function setUploadedFile(file) {
    state.selectedFile = file;
    state.selectedSyntheticFile = "";
    DOM.syntheticSelect.value = "";
    
    DOM.selectedFileName.textContent = file.name;
    DOM.fileNameDisplay.style.display = "flex";
    
    updateAnalyzeButtonState();
}

function clearUploadedFile() {
    state.selectedFile = null;
    DOM.fileInput.value = "";
    DOM.fileNameDisplay.style.display = "none";
    updateAnalyzeButtonState();
}

function updateAnalyzeButtonState() {
    if (state.selectedFile || state.selectedSyntheticFile) {
        DOM.btnAnalyze.disabled = false;
    } else {
        DOM.btnAnalyze.disabled = true;
    }
}

// GENERATE SYNTHETIC BRAIN
async function generateSyntheticBrain() {
    const age = DOM.genAgeSlider.value;
    DOM.btnGenerateBrain.disabled = true;
    DOM.btnGenerateBrain.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Generating Volume...`;
    
    try {
        const response = await fetch(`${API_BASE}/api/synthetic/generate?age=${age}`, {
            method: "POST"
        });
        const data = await response.json();
        
        if (data.success) {
            state.selectedSyntheticFile = data.filename;
            await loadSyntheticList();
            clearUploadedFile();
            updateAnalyzeButtonState();
        }
    } catch (err) {
        alert("Failed to generate brain: " + err.message);
    } finally {
        DOM.btnGenerateBrain.disabled = false;
        DOM.btnGenerateBrain.innerHTML = `<i class="fa-solid fa-plus"></i> Generate Synthetic MRI`;
        checkSystemStatus();
    }
}

// RUN BRAIN AGE ESTIMATION
async function runPredictionAnalysis() {
    DOM.btnAnalyze.disabled = true;
    DOM.btnAnalyze.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Analysing Volume...`;
    DOM.loadingOverlay.style.display = "flex";
    DOM.viewerPlaceholder.style.display = "none";
    
    const formData = new FormData();
    formData.append("chronological_age", state.chronologicalAge);
    
    if (state.selectedFile) {
        formData.append("file", state.selectedFile);
    } else if (state.selectedSyntheticFile) {
        formData.append("filename", state.selectedSyntheticFile);
    }
    
    try {
        const response = await fetch(`${API_BASE}/api/predict`, {
            method: "POST",
            body: formData
        });
        
        if (!response.ok) {
            const errDetails = await response.json();
            throw new Error(errDetails.detail || "Server error running prediction");
        }
        
        const data = await response.json();
        
        // Save to state
        state.activeSessionId = data.session_id;
        state.predictedAge = data.predicted_age;
        state.brainAgeGap = data.brain_age_gap;
        state.classification = data.classification;
        
        state.maxSlices.sagittal = data.dimensions.sagittal;
        state.maxSlices.coronal = data.dimensions.coronal;
        state.maxSlices.axial = data.dimensions.axial;
        
        // Reset slider to mid-point
        state.currentSliceIdx = Math.floor(state.maxSlices[state.activeAxis] / 2);
        DOM.sliceSlider.max = state.maxSlices[state.activeAxis] - 1;
        DOM.sliceSlider.value = state.currentSliceIdx;
        DOM.sliceSlider.disabled = false;
        DOM.saliencyToggle.disabled = false;
        DOM.opacitySlider.disabled = !state.saliencyToggled;
        
        DOM.sliceNum.textContent = state.currentSliceIdx;
        DOM.sliceIndicator.textContent = state.currentSliceIdx;
        DOM.scanSessionId.textContent = state.activeSessionId.substring(0, 8);
        
        // Update view
        updateResultsUI(data);
        renderSliceImage();
        
    } catch (err) {
        alert("Inference failed: " + err.message);
        DOM.loadingOverlay.style.display = "none";
        DOM.viewerPlaceholder.style.display = "flex";
    } finally {
        DOM.btnAnalyze.disabled = false;
        DOM.btnAnalyze.innerHTML = `<i class="fa-solid fa-wand-magic-sparkles"></i> Run Brain Age Prediction`;
    }
}

// RENDER IMAGE SLICE
function renderSliceImage() {
    if (!state.activeSessionId) return;
    
    DOM.sliceImage.style.display = "none";
    
    // Construct query path
    const url = `${API_BASE}/api/slice/${state.activeSessionId}/${state.activeAxis}/${state.currentSliceIdx}?overlay=${state.saliencyToggled}&alpha=${state.saliencyOpacity}`;
    
    // Set source
    DOM.sliceImage.src = url;
    DOM.sliceImage.style.display = "block";
    DOM.loadingOverlay.style.display = "none";
}

// UPDATE RESULT VISUALS
function updateResultsUI(data) {
    // 1. Predicted Age Circular Gauge
    DOM.predictedAgeDisplay.textContent = Math.round(data.predicted_age);
    
    // Animate radial progress ring
    // Full dash array is 440 (2 * pi * radius = 2 * 3.1415 * 70 = 440)
    // Scale it: assume maximum brain age display is 100
    const agePercent = Math.min(100, Math.max(0, data.predicted_age)) / 100;
    const dashOffset = 440 - (440 * agePercent);
    DOM.gaugeFill.style.strokeDashoffset = dashOffset;
    
    // Update color of circular ring based on gap
    if (data.brain_age_gap < -3) {
        DOM.gaugeFill.style.stroke = "var(--color-healthy)";
    } else if (data.brain_age_gap > 3) {
        DOM.gaugeFill.style.stroke = "var(--color-danger)";
    } else {
        DOM.gaugeFill.style.stroke = "var(--color-normal)";
    }

    // 2. Brain Age Gap Box
    DOM.gapBox.className = "gap-display-box"; // reset
    if (data.classification === "young") {
        DOM.gapBox.classList.add("status-young");
        DOM.gapStatusLbl.textContent = "Youthful Brain";
    } else if (data.classification === "accelerated") {
        DOM.gapBox.classList.add("status-accelerated");
        DOM.gapStatusLbl.textContent = "Accelerated Aging";
    } else {
        DOM.gapBox.classList.add("status-normal");
        DOM.gapStatusLbl.textContent = "Normal Aging";
    }
    
    const sign = data.brain_age_gap >= 0 ? "+" : "";
    DOM.gapValue.textContent = `${sign}${data.brain_age_gap}y`;
    
    // 3. Grid Table
    DOM.chronoDisplay.textContent = `${data.chronological_age} years`;
    DOM.gapDisplayYears.textContent = `${sign}${data.brain_age_gap} years`;
    DOM.classificationDesc.textContent = data.description;
    
    // 4. Update Cohort Bell Curve Chart
    updateCohortChart(data.chronological_age, data.predicted_age);
    
    // 5. Update Recommendations
    generateRecommendations(data.brain_age_gap, data.classification);
}

// DYNAMIC REC GENERATION
function generateRecommendations(gap, classification) {
    DOM.recommendationsList.innerHTML = "";
    
    let items = [];
    if (classification === "young") {
        items = [
            { text: "Outstanding neural health. Maintain current cardio-respiratory fitness routine (150+ mins/week).", warn: false },
            { text: "Continue diet rich in omega-3 fatty acids, polyphenols, and green leafy vegetables (Mediterranean profile).", warn: false },
            { text: "Promote cognitive reserve by starting a new complex skill or second language.", warn: false }
        ];
    } else if (classification === "accelerated") {
        items = [
            { text: "Critical: Target sleep architecture. Prioritize 7-8 hours nightly to facilitate CSF-glymphatic waste clearance.", warn: true },
            { text: "Cardiovascular integration: Interval aerobic training is shown to promote hippocampus BDNF (brain-derived neurotrophic factor) expression.", warn: true },
            { text: "Dietary intervention: Reduce processed sugars and saturated fats. Switch to a DASH/MIND neuroprotective diet.", warn: true },
            { text: "Vascular risk screen: Consult a physician to check arterial blood pressure and lipid panel scores.", warn: true }
        ];
    } else {
        items = [
            { text: "Neural structures are aging at the expected trajectory. Stay mentally active with reading, puzzles, or new hobbies.", warn: false },
            { text: "Incorporate regular structural resistance training to mitigate age-related cerebral grey matter volume decline.", warn: false },
            { text: "Monitor sleep hygiene and optimize restorative deep-sleep cycles.", warn: false }
        ];
    }
    
    items.forEach(item => {
        const li = document.createElement("li");
        li.textContent = item.text;
        if (item.warn) li.className = "warn";
        DOM.recommendationsList.appendChild(li);
    });
}

// MODEL TRAINING ACTIONS
async function startModelTraining() {
    const epochs = DOM.epochsInput.value;
    DOM.btnStartTraining.disabled = true;
    
    try {
        const response = await fetch(`${API_BASE}/api/train/start?epochs=${epochs}`, {
            method: "POST"
        });
        const data = await response.json();
        
        if (data.success) {
            startTrainingPolling();
        } else {
            alert(data.message);
            DOM.btnStartTraining.disabled = false;
        }
    } catch (err) {
        alert("Failed to start training: " + err.message);
        DOM.btnStartTraining.disabled = false;
    }
}

function startTrainingPolling() {
    state.trainingActive = true;
    DOM.trainingProgressContainer.style.display = "block";
    DOM.btnStartTraining.disabled = true;
    
    // Clear previous chart if exists
    initTrainingChart();
    
    // Start interval
    state.trainingTimer = setInterval(pollTrainingStatus, 1500);
}

async function pollTrainingStatus() {
    try {
        const response = await fetch(`${API_BASE}/api/train/status`);
        const data = await response.json();
        
        DOM.trainStatusText.textContent = data.message;
        DOM.currEpoch.textContent = data.current_epoch;
        DOM.totalEpochs.textContent = data.total_epochs;
        
        if (data.mae_losses && data.mae_losses.length > 0) {
            const currentMAE = data.mae_losses[data.mae_losses.length - 1];
            DOM.currentMae.textContent = `MAE: ${currentMAE.toFixed(1)} years`;
        } else {
            DOM.currentMae.textContent = `MAE: -`;
        }
        
        // Calculate progress percentage
        if (data.total_epochs > 0) {
            const percent = (data.current_epoch / data.total_epochs) * 100;
            DOM.trainProgressBar.style.width = `${percent}%`;
        }
        
        // Update Chart
        if (data.train_losses && data.train_losses.length > 0) {
            updateTrainingChart(data.train_losses, data.val_losses);
        }
        
        if (data.status === "completed" || data.status === "failed") {
            clearInterval(state.trainingTimer);
            state.trainingActive = false;
            DOM.btnStartTraining.disabled = false;
            
            if (data.status === "completed") {
                alert("Model training completed successfully!");
            } else {
                alert("Training failed: " + data.message);
            }
            
            // Reload status to update Trained badge
            checkSystemStatus();
        }
    } catch (err) {
        console.error("Error polling training status:", err);
    }
}

// CHART.JS INITIALIZATIONS
function initCohortChart() {
    const ctx = document.getElementById("cohort-chart").getContext("2d");
    
    // Generate empty normal curve data centered at 0
    const points = [];
    const labels = [];
    // Normal curve helper
    const std = 4;
    for (let x = -15; x <= 15; x += 1) {
        const y = (1 / (std * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * Math.pow(x / std, 2));
        points.push(y);
        const sign = x > 0 ? "+" : "";
        labels.push(x === 0 ? "Normal" : `${sign}${x}y`);
    }
    
    cohortChart = new Chart(ctx, {
        type: "line",
        data: {
            labels: labels,
            datasets: [
                {
                    label: "Healthy Controls",
                    data: points,
                    borderColor: "rgba(0, 242, 254, 0.4)",
                    backgroundColor: "rgba(0, 242, 254, 0.05)",
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0
                },
                {
                    label: "Patient Score",
                    data: Array(points.length).fill(null),
                    borderColor: "#ef4444",
                    backgroundColor: "#ef4444",
                    pointStyle: 'circle',
                    pointRadius: 6,
                    pointHoverRadius: 8,
                    showLine: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: { enabled: true }
            },
            scales: {
                x: {
                    grid: { color: "rgba(255, 255, 255, 0.04)" },
                    ticks: { color: "#6b7280", font: { size: 9, family: 'Space Grotesk' } }
                },
                y: {
                    display: false
                }
            }
        }
    });
}

function updateCohortChart(chronoAge, predAge) {
    if (!cohortChart) return;
    
    const gap = Math.round(predAge - chronoAge);
    // Find closest index matching gap
    // labels range from -15 to +15 (indices 0 to 30)
    let markerIndex = gap + 15;
    markerIndex = Math.max(0, Math.min(30, markerIndex));
    
    // Build values array: all null except the marker index
    const markerData = Array(31).fill(null);
    // Standard normal distribution formula for matching height
    const std = 4;
    const yVal = (1 / (std * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * Math.pow(gap / std, 2));
    markerData[markerIndex] = yVal;
    
    // Change color based on severity
    let markerColor = "var(--color-normal)";
    if (gap > 3) markerColor = "var(--color-danger)";
    else if (gap < -3) markerColor = "var(--color-healthy)";
    
    cohortChart.data.datasets[1].data = markerData;
    cohortChart.data.datasets[1].borderColor = markerColor;
    cohortChart.data.datasets[1].backgroundColor = markerColor;
    cohortChart.update();
}

function initTrainingChart() {
    const ctx = document.getElementById("train-chart").getContext("2d");
    
    if (trainingChart) {
        trainingChart.destroy();
    }
    
    trainingChart = new Chart(ctx, {
        type: "line",
        data: {
            labels: [],
            datasets: [
                {
                    label: "Train Loss",
                    data: [],
                    borderColor: "var(--color-purple)",
                    borderWidth: 1.5,
                    tension: 0.3,
                    pointRadius: 0
                },
                {
                    label: "Val Loss",
                    data: [],
                    borderColor: "var(--color-cyan)",
                    borderWidth: 1.5,
                    tension: 0.3,
                    pointRadius: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: "#9ca3af", font: { size: 9, family: 'Space Grotesk' } },
                    position: 'top',
                    align: 'end'
                }
            },
            scales: {
                x: {
                    grid: { color: "rgba(255, 255, 255, 0.02)" },
                    ticks: { color: "#6b7280", font: { size: 9, family: 'Space Grotesk' } }
                },
                y: {
                    grid: { color: "rgba(255, 255, 255, 0.04)" },
                    ticks: { color: "#6b7280", font: { size: 9, family: 'Space Grotesk' } }
                }
            }
        }
    });
}

function updateTrainingChart(trainLosses, valLosses) {
    if (!trainingChart) return;
    
    const epochs = trainLosses.length;
    const labels = Array.from({ length: epochs }, (_, i) => i + 1);
    
    trainingChart.data.labels = labels;
    trainingChart.data.datasets[0].data = trainLosses;
    trainingChart.data.datasets[1].data = valLosses;
    trainingChart.update();
}

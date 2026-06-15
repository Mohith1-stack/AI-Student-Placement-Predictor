document.addEventListener("DOMContentLoaded", () => {
    // Initialize Lucide Icons
    lucide.createIcons();

    // Elements
    const navItems = document.querySelectorAll(".nav-item");
    const tabContents = document.querySelectorAll(".tab-content");
    const pageTitle = document.getElementById("page-title");
    const pageSubtitle = document.getElementById("page-subtitle");
    
    // Date Handler
    const dateString = document.getElementById("date-string");
    const options = { year: 'numeric', month: 'long', day: 'numeric' };
    dateString.textContent = new Date().toLocaleDateString('en-US', options);

    // Form Range Sliders
    const sliders = [
        { id: "academic_perf", valId: "academic_perf_val", suffix: "/10" },
        { id: "comm_skills", valId: "comm_skills_val", suffix: "/10" },
        { id: "extra_curr", valId: "extra_curr_val", suffix: "/10" }
    ];

    sliders.forEach(slider => {
        const input = document.getElementById(slider.id);
        const valueDisplay = document.getElementById(slider.valId);
        if (input && valueDisplay) {
            input.addEventListener("input", (e) => {
                valueDisplay.textContent = e.target.value + slider.suffix;
            });
        }
    });

    // Internship Toggle Switch Text
    const internshipSwitch = document.getElementById("internship");
    const internshipText = document.getElementById("internship-text");
    if (internshipSwitch && internshipText) {
        internshipSwitch.addEventListener("change", (e) => {
            internshipText.textContent = e.target.checked ? "Yes, Completed" : "No Experience";
        });
    }

    // Chart Globals to avoid duplicates
    let gaugeChartInstance = null;
    let xaiChartInstance = null;
    let comparisonChartInstance = null;
    let rocChartInstance = null;

    // --- Tab Switching ---
    navItems.forEach(item => {
        item.addEventListener("click", () => {
            const targetTab = item.getAttribute("data-tab");
            
            navItems.forEach(nav => nav.classList.remove("active"));
            tabContents.forEach(content => content.classList.remove("active"));
            
            item.classList.add("active");
            document.getElementById(`${targetTab}-tab`).classList.add("active");

            // Header titles
            if (targetTab === "predictor") {
                pageTitle.textContent = "Placement Probability Predictor";
                pageSubtitle.textContent = "Predict placement probability and receive tailored academic advice";
            } else if (targetTab === "metrics") {
                pageTitle.textContent = "Model Analytics Dashboard";
                pageSubtitle.textContent = "Detailed evaluation metrics, comparison curves, and confusion matrix of classifiers";
                // Render dashboard metrics on tab open
                loadDashboardMetrics();
            } else if (targetTab === "about") {
                pageTitle.textContent = "About Placement.AI";
                pageSubtitle.textContent = "Underlying dataset details, feature engineering, and grid search configuration";
            }
        });
    });

    // --- Form Submission & Inference ---
    const predictionForm = document.getElementById("prediction-form");
    const btnPredict = document.querySelector(".btn-predict");
    
    // Result Elements
    const emptyResultsCard = document.getElementById("empty-results-card");
    const resultsCard = document.getElementById("results-card");
    const suggestionsCard = document.getElementById("suggestions-card");
    const probNum = document.getElementById("prob-num");
    const verdictBadge = document.getElementById("verdict-badge");
    const verdictIcon = document.getElementById("verdict-icon");
    const verdictText = document.getElementById("verdict-text");
    const confidenceBadge = document.getElementById("confidence-badge");
    const suggestionsListBox = document.getElementById("suggestions-list-box");

    if (predictionForm) {
        predictionForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            
            // Show loading state
            const btnOriginalHTML = btnPredict.innerHTML;
            btnPredict.disabled = true;
            btnPredict.innerHTML = `
                <span class="spinner"></span>
                <span>Running Inference Engine...</span>
            `;

            // Build request object
            const formData = new FormData(predictionForm);
            const inputData = {
                CGPA: parseFloat(formData.get("CGPA")),
                Prev_Sem_Result: parseFloat(formData.get("Prev_Sem_Result")),
                Academic_Performance: parseInt(formData.get("Academic_Performance")),
                Projects_Completed: parseInt(formData.get("Projects_Completed")),
                Internship_Experience: formData.get("Internship_Experience") ? "Yes" : "No",
                IQ: parseInt(formData.get("IQ")),
                Communication_Skills: parseInt(formData.get("Communication_Skills")),
                Extra_Curricular_Score: parseInt(formData.get("Extra_Curricular_Score"))
            };

            try {
                const response = await fetch("/predict", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify(inputData)
                });

                const result = await response.json();
                
                if (!response.ok) {
                    throw new Error(result.error || "Failed to make prediction");
                }

                // Smooth Reveal
                emptyResultsCard.classList.add("hidden");
                resultsCard.classList.remove("hidden");
                suggestionsCard.classList.remove("hidden");

                // Update verdict badge styling & text
                const isPlaced = result.probability >= 50.0;
                
                if (isPlaced) {
                    verdictBadge.className = "verdict-badge placed";
                    verdictIcon.setAttribute("data-lucide", "check-circle");
                    verdictText.textContent = "Likely to be Placed";
                    confidenceBadge.textContent = `${result.probability}%`;
                    confidenceBadge.style.color = "var(--success)";
                } else {
                    verdictBadge.className = "verdict-badge unplaced";
                    verdictIcon.setAttribute("data-lucide", "alert-circle");
                    verdictText.textContent = "Placement Unlikely";
                    confidenceBadge.textContent = `${result.probability}%`;
                    confidenceBadge.style.color = "var(--danger)";
                }
                
                // Re-draw icons
                lucide.createIcons();

                // Text output
                probNum.textContent = `${result.probability}%`;

                // Animate Probability Gauge Chart
                drawProbabilityGauge(result.probability, isPlaced);

                // Render Feature Contributions Bar Chart
                drawXAIChart(result.feature_importance);

                // Populate Suggestions List
                suggestionsListBox.innerHTML = "";
                result.suggestions.forEach((suggestion, index) => {
                    const cleanText = suggestion.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
                    const item = document.createElement("div");
                    item.className = "suggestion-item";
                    item.innerHTML = `
                        <div class="suggestion-bullet">${index + 1}</div>
                        <div class="suggestion-text">${cleanText}</div>
                    `;
                    suggestionsListBox.appendChild(item);
                });

                // Scroll results into view on mobile
                if (window.innerWidth < 1200) {
                    resultsCard.scrollIntoView({ behavior: 'smooth' });
                }

            } catch (err) {
                alert(`Error: ${err.message}`);
                console.error(err);
            } finally {
                btnPredict.disabled = false;
                btnPredict.innerHTML = btnOriginalHTML;
                lucide.createIcons();
            }
        });
    }

    // --- Chart Renderers ---
    
    // 1. Doughnut Gauge Chart
    function drawProbabilityGauge(prob, isPlaced) {
        const ctx = document.getElementById("probabilityGauge").getContext("2d");
        
        if (gaugeChartInstance) {
            gaugeChartInstance.destroy();
        }

        const color = isPlaced ? "#10b981" : "#ef4444";
        const emptyColor = "rgba(255, 255, 255, 0.05)";

        gaugeChartInstance = new Chart(ctx, {
            type: 'doughnut',
            data: {
                datasets: [{
                    data: [prob, 100 - prob],
                    backgroundColor: [color, emptyColor],
                    borderWidth: 0,
                    borderRadius: [10, 0],
                    hoverOffset: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '80%',
                rotation: -90,
                circumference: 180,
                plugins: {
                    legend: { display: false },
                    tooltip: { enabled: false }
                }
            }
        });
    }

    // 2. Horizontal Feature Contributions Chart
    function drawXAIChart(importances) {
        const ctx = document.getElementById("xaiImportanceChart").getContext("2d");

        if (xaiChartInstance) {
            xaiChartInstance.destroy();
        }

        const labels = Object.keys(importances);
        const data = Object.values(importances).map(v => v * 100); // Scale to %

        // Create elegant background gradients
        const gradient = ctx.createLinearGradient(0, 0, 400, 0);
        gradient.addColorStop(0, '#8b5cf6');
        gradient.addColorStop(1, '#3b82f6');

        xaiChartInstance = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels.map(l => l.replace(/_/g, ' ')),
                datasets: [{
                    label: 'Feature Weight (%)',
                    data: data,
                    backgroundColor: gradient,
                    borderRadius: 6,
                    borderWidth: 0,
                    barThickness: 14
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: '#1f2937',
                        titleFont: { family: 'Plus Jakarta Sans', size: 12, weight: 'bold' },
                        bodyFont: { family: 'Plus Jakarta Sans', size: 12 },
                        borderColor: 'rgba(255,255,255,0.08)',
                        borderWidth: 1,
                        padding: 10,
                        callbacks: {
                            label: function(context) {
                                return ` Importance: ${context.parsed.x.toFixed(2)}%`;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255, 255, 255, 0.04)', drawBorder: false },
                        ticks: { color: '#9ca3af', font: { family: 'Plus Jakarta Sans', size: 10 } }
                    },
                    y: {
                        grid: { display: false },
                        ticks: { color: '#f3f4f6', font: { family: 'Plus Jakarta Sans', size: 10, weight: 500 } }
                    }
                }
            }
        });
    }

    // --- Dashboard Analytics Loader ---
    let metricsLoaded = false;
    async function loadDashboardMetrics() {
        if (metricsLoaded) return; // Prevent double load
        
        try {
            const response = await fetch("/metadata");
            if (!response.ok) throw new Error("Metadata unavailable");
            const data = await response.json();
            
            if (Object.keys(data).length === 0) return;

            // Update stats labels
            document.getElementById("cm-accuracy-val").textContent = `${(data.rf_metrics.accuracy * 100).toFixed(1)}%`;
            
            // Populate Confusion Matrix Numbers
            document.getElementById("cm-tn").textContent = data.confusion_matrix.tn;
            document.getElementById("cm-fp").textContent = data.confusion_matrix.fp;
            document.getElementById("cm-fn").textContent = data.confusion_matrix.fn;
            document.getElementById("cm-tp").textContent = data.confusion_matrix.tp;

            // Populate Classification Report Table
            const reportBody = document.getElementById("report-table-body");
            reportBody.innerHTML = "";
            
            // Fill classes
            for (const key of ["0", "1"]) {
                const classLabel = key === "0" ? "Placement Unlikely (0)" : "Likely to be Placed (1)";
                const metrics = data.classification_report[key];
                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td><strong>${classLabel}</strong></td>
                    <td>${metrics.precision.toFixed(3)}</td>
                    <td>${metrics.recall.toFixed(3)}</td>
                    <td>${metrics['f1-score'].toFixed(3)}</td>
                    <td>${metrics.support}</td>
                `;
                reportBody.appendChild(tr);
            }
            
            // Fill overall accuracy
            const accTr = document.createElement("tr");
            accTr.className = "highlight-row";
            accTr.innerHTML = `
                <td><strong>Accuracy</strong></td>
                <td colspan="3" class="text-center">${data.rf_metrics.accuracy.toFixed(3)}</td>
                <td>${data.classification_report['macro avg'].support}</td>
            `;
            reportBody.appendChild(accTr);

            // Render Accuracy Comparison Chart
            drawAccuracyComparisonChart(data.model_accuracies);

            // Render ROC Curve Chart
            drawROCCurveChart(data.roc_points);

            metricsLoaded = true;

        } catch (err) {
            console.error("Error loading model metrics:", err);
        }
    }

    // 3. Model Accuracy Comparison Chart
    function drawAccuracyComparisonChart(accuracies) {
        const ctx = document.getElementById("accuracyComparisonChart").getContext("2d");
        
        if (comparisonChartInstance) {
            comparisonChartInstance.destroy();
        }

        const labels = Object.keys(accuracies);
        const values = Object.values(accuracies).map(v => v * 100);

        const gradient = ctx.createLinearGradient(0, 0, 0, 300);
        gradient.addColorStop(0, 'rgba(139, 92, 246, 0.85)');
        gradient.addColorStop(1, 'rgba(59, 130, 246, 0.4)');

        comparisonChartInstance = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    data: values,
                    backgroundColor: gradient,
                    borderColor: 'rgba(139, 92, 246, 0.8)',
                    borderWidth: 1,
                    borderRadius: 8,
                    barThickness: 35
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: '#1f2937',
                        titleFont: { family: 'Plus Jakarta Sans', size: 12, weight: 'bold' },
                        bodyFont: { family: 'Plus Jakarta Sans', size: 12 },
                        borderColor: 'rgba(255,255,255,0.08)',
                        borderWidth: 1,
                        padding: 10,
                        callbacks: {
                            label: function(context) {
                                return ` Accuracy: ${context.parsed.y.toFixed(2)}%`;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: { color: '#f3f4f6', font: { family: 'Plus Jakarta Sans', size: 11, weight: 500 } }
                    },
                    y: {
                        min: 70, // Focus on comparative range
                        max: 100,
                        grid: { color: 'rgba(255, 255, 255, 0.04)', drawBorder: false },
                        ticks: { color: '#9ca3af', font: { family: 'Plus Jakarta Sans', size: 10 } }
                    }
                }
            }
        });
    }

    // 4. ROC Curve Chart
    function drawROCCurveChart(rocPoints) {
        const ctx = document.getElementById("rocCurveChart").getContext("2d");
        
        if (rocChartInstance) {
            rocChartInstance.destroy();
        }

        const dataPoints = rocPoints.map(p => ({ x: p.fpr, y: p.tpr }));

        rocChartInstance = new Chart(ctx, {
            type: 'line',
            data: {
                datasets: [
                    {
                        label: 'Random Forest (AUC = 1.00)',
                        data: dataPoints,
                        borderColor: '#10b981',
                        borderWidth: 2,
                        backgroundColor: 'rgba(16, 185, 129, 0.05)',
                        fill: true,
                        tension: 0.1,
                        pointRadius: 1,
                        pointHoverRadius: 5
                    },
                    {
                        label: 'Random Guess',
                        data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
                        borderColor: 'rgba(255, 255, 255, 0.2)',
                        borderWidth: 1.5,
                        borderDash: [6, 6],
                        fill: false,
                        pointRadius: 0
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { color: '#9ca3af', font: { family: 'Plus Jakarta Sans', size: 10 } }
                    },
                    tooltip: {
                        backgroundColor: '#1f2937',
                        borderColor: 'rgba(255,255,255,0.08)',
                        borderWidth: 1,
                        padding: 10
                    }
                },
                scales: {
                    x: {
                        type: 'linear',
                        min: 0,
                        max: 1,
                        title: { display: true, text: 'False Positive Rate (FPR)', color: '#9ca3af', font: { family: 'Plus Jakarta Sans', size: 10 } },
                        grid: { color: 'rgba(255, 255, 255, 0.04)', drawBorder: false },
                        ticks: { color: '#9ca3af', font: { family: 'Plus Jakarta Sans', size: 9 } }
                    },
                    y: {
                        min: 0,
                        max: 1,
                        title: { display: true, text: 'True Positive Rate (TPR)', color: '#9ca3af', font: { family: 'Plus Jakarta Sans', size: 10 } },
                        grid: { color: 'rgba(255, 255, 255, 0.04)', drawBorder: false },
                        ticks: { color: '#9ca3af', font: { family: 'Plus Jakarta Sans', size: 9 } }
                    }
                }
            }
        });
    }
});

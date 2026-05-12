

  // Per-case highlight colors
  const caseColors = { 1: '#e05252', 2: '#52b4e0', 3: '#7be052' };
  const caseData = { 1: {}, 2: {}, 3: {} };
  let activeCase = 1;

  function getActiveCase() {
	return parseInt(document.querySelector('input[name="caseSelect"]:checked').value);
  }
  for (let i = 1; i <= 5; i++) {
	const val = document.getElementById(`customRange${i}`).value;
	caseData[1][`customRange${i}`] = val;
	caseData[2][`customRange${i}`] = val;
	caseData[3][`customRange${i}`] = val;
  }

  function updateCaseValueSpans(rangeId) {
	for (let c = 1; c <= 3; c++) {
	  const span = document.querySelector(`.case-value[data-range="${rangeId}"][data-case="${c}"]`);
	  if (span) {
		span.textContent = caseData[c][rangeId] ?? '';
		span.style.color = (c === activeCase) ? caseColors[c] : '';
		span.style.fontWeight = (c === activeCase) ? 'bold' : '';
	  }
	}
  }
  function refreshAllHighlights() {
	for (let i = 1; i <= 5; i++) {
	  updateCaseValueSpans(`customRange${i}`);
	}
  }

  function loadCaseIntoSliders(caseNum) {
	for (let i = 1; i <= 5; i++) {
	  const rangeId = `customRange${i}`;
	  const slider = document.getElementById(rangeId);
	  if (slider && caseData[caseNum][rangeId] !== undefined) {
		slider.value = caseData[caseNum][rangeId];
		document.getElementById(`rangeValue${i}`).textContent = slider.value;
	  }
	}
  }

  function bindRangeToOutput(rangeId, outputId) {
	const rangeInput = document.getElementById(rangeId);
	const rangeOutput = document.getElementById(outputId);
	if (!rangeInput || !rangeOutput) {
	  console.warn(`bindRangeToOutput: could not find elements for rangeId="${rangeId}", outputId="${outputId}"`);
	  return;
	}
	rangeOutput.textContent = rangeInput.value;
	rangeInput.addEventListener('input', function() {
	  rangeOutput.textContent = this.value;
	  // Save value to active case
	  caseData[activeCase][rangeId] = this.value;
	  updateCaseValueSpans(rangeId);
	});
  }

  for (let i = 1; i <= 15; i++) {
	bindRangeToOutput(`customRange${i}`, `rangeValue${i}`);
  }


  refreshAllHighlights();


  document.querySelectorAll('input[name="caseSelect"]').forEach(radio => {
	radio.addEventListener('change', function() {
	  activeCase = parseInt(this.value);
	  loadCaseIntoSliders(activeCase);
	  refreshAllHighlights();
	});
  });



function updateNumCases(change) {
  const input = document.getElementById('numCases');
  const display = document.getElementById('numCasesDisplay');
  const decrementBtn = document.getElementById('decrementCases');
  const incrementBtn = document.getElementById('incrementCases');
  
  let currentValue = parseInt(input.value);
  let newValue = currentValue + change;
  
  // Enforce min/max bounds
  if (newValue < 1) newValue = 1;
  if (newValue > 3) newValue = 3;
  
  // Update value
  input.value = newValue;
  display.textContent = newValue;
  
  // Update button states
  if (newValue <= 1) {
    decrementBtn.classList.add('disabled');
    decrementBtn.disabled = true;
  } else {
    decrementBtn.classList.remove('disabled');
    decrementBtn.disabled = false;
  }
  
  if (newValue >= 3) {
    incrementBtn.classList.add('disabled');
    incrementBtn.disabled = true;
  } else {
    incrementBtn.classList.remove('disabled');
    incrementBtn.disabled = false;
  }
}

// Initialize button states on page load
document.addEventListener('DOMContentLoaded', function() {
  updateNumCases(0); // This will set initial button states without changing value
});


// async function fetchPlots(endpoint, tstmp) {
  // try {
    // const response = await fetch(`${endpoint}?tstmp=${tstmp}`);
    
    // // Check if response is OK
    // if (!response.ok) {
      // console.error(`Server error: ${response.status} ${response.statusText}`);
      // const text = await response.text();
      // console.error('Response body:', text);
      // return;
    // }
    
    // // Check if response is actually JSON
    // const contentType = response.headers.get("content-type");
    // if (!contentType || !contentType.includes("application/json")) {
      // const text = await response.text();
      // console.error('Expected JSON but got:', contentType, text);
      // return;
    // }
    
    // const result = await response.json();
    // if (result.plots) renderPlots(result.plots);
    
  // } catch (error) {
    // console.error('Fetch error:', error);
    // // Optionally show user-friendly error message
  // }
// }

// const debouncedFetch = debounce(fetchPlots, 200);

// Generic slider init — works for any slider/label/container triple
function initSlider(containerId, sliderId, labelId, endpoint) {
  const container = document.getElementById(containerId);
  const slider    = document.getElementById(sliderId);
  const label     = document.getElementById(labelId);

  container.style.display = "block";

  const debouncedFetch = debounce(
    (val) => fetchPlots(endpoint, val),
    200
  );

  slider.addEventListener("input", () => {
    label.textContent = slider.value;
    debouncedFetch(parseInt(slider.value));
  });
}

// for all

async function computeResult() {
	// Show spinner at the start
	const spinner = document.getElementById("while-phys-compute");
	if (spinner) spinner.classList.remove("d-none");

	try {
		const spans = document.querySelectorAll('.case-value');
		// const numCases = Math.max(...[...spans].map(s => parseInt(s.dataset.case)));
		// const numCases = 1
		const numCases = parseFloat(document.getElementById("numCases").value);
		console.log("numCases:", numCases);
		const numRanges = Math.max(...[...spans].map(s => parseInt(s.dataset.range.replace('customRange', ''))));
		console.log("numRanges:", numRanges);
		const data = Array.from({ length: numRanges }, () => Array(numCases).fill(null));
		
		
		console.log("Total spans found:", spans.length);
		
		
		
		spans.forEach(span => {
			const rangeIdx = parseInt(span.dataset.range.replace('customRange', '')) - 1;
			const caseIdx = parseInt(span.dataset.case) - 1;
			console.log(`Processing: rangeIdx=${rangeIdx}, caseIdx=${caseIdx}, numCases=${numCases}, included=${caseIdx < numCases}`);
			    if (caseIdx < numCases) {
					console.log(`Added data[${rangeIdx}][${caseIdx}] = ${data[rangeIdx][caseIdx]}`);
					data[rangeIdx][caseIdx] = parseFloat(span.textContent); //|| 0;
				}
			// data[rangeIdx][caseIdx] = parseFloat(span.textContent) || 0;
		});
		
		const maxSingleRange = Math.max(...Array.from(document.querySelectorAll('input[id^="customRange"]')).map(el => parseInt(el.id.replace('customRange', ''))));
		const singleData = Array.from({ length: maxSingleRange - numRanges }, (_, i) => {
			const el = document.getElementById(`customRange${numRanges + i + 1}`);
			return el ? parseFloat(el.value) || 0 : null;
			
		});

		const response = await fetch("/compute", {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({ data, singleData })
		});
		const result = await response.json();

		console.log("Full result keys:", Object.keys(result));
		console.log("Plots object:", result.plots);
		console.log("plot_bact present:", !!result.plot_bact, result.plot_bact?.slice(0, 30));
		console.log("Status:", result.status);

		if (result.plots) {
			for (const [key, value] of Object.entries(result.plots)) {
				console.log(`Plot ${key}: type=${typeof value}, length=${value?.length}, preview=${String(value).slice(0, 100)}`);
			}
		}

		// Existing scatter plot
		const img = document.getElementById("plot-img");
		img.src = "data:image/png;base64," + result.plot;
		img.style.display = "block";
		//document.getElementById("result").textContent = result.status;

		// Bacteria plot
		const imgBact = document.getElementById("plot-img-bact");
		imgBact.src = "data:image/png;base64," + result.plot_bact;
		imgBact.style.display = "block";

		// Multiple contour plots (SVG)
		if (result.plots) {
			for (const [key, svgString] of Object.entries(result.plots)) {
				const plotDiv = document.getElementById(`${key}`);
				if (plotDiv) {
					plotDiv.innerHTML = svgString;
					plotDiv.style.display = "block";
				}
			}
		}

		// Multiple bacteria contour plots (SVG)
		if (result.plots_bact) {
			for (const [key, svgString] of Object.entries(result.plots_bact)) {
				const plotDiv = document.getElementById(`${key}`);
				if (plotDiv) {
					plotDiv.innerHTML = svgString;
					plotDiv.style.display = "block";
				}
			}
		}
	} catch (error) {
		console.error("Compute error:", error);
		// Optionally show error to user
		// document.getElementById("result").textContent = "Error: " + error.message;
	} finally {
		// Hide spinner after everything completes (or if error occurs)
		if (spinner) spinner.classList.add("d-none");
	}
}

// function renderPlots(plots) {
	// for (const [containerId, svg] of Object.entries(plots)) {
		// const container = document.getElementById(containerId);
		// if (container) {
			// container.innerHTML = svg;
		// } else {
			// console.warn(`No container found for plot: ${containerId}`);
		// }
	// }
// }


// related to the timestamp slider
function debounce(fn, delay) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delay);
  };
}
// Function to fetch updated contour plots for a specific timestamp
async function updateContourPlots(timestamp) {
    console.log("=== updateContourPlots called with timestamp:", timestamp);
    
    // Check if the contour plot container has an SVG (meaning a contour plot is displayed)
    const contourContainer = document.getElementById('plot-container-T');
    console.log("contourContainer found:", !!contourContainer);
    
    const hasContourDisplayed = contourContainer && contourContainer.querySelector('svg');
    console.log("hasContourDisplayed (SVG present):", !!hasContourDisplayed);
    
    if (!hasContourDisplayed) {
        console.log("No contour displayed, exiting early");
        return; // No contour plot displayed, do nothing
    }
    console.log("Fetching updated contours from /update_contours");
    
    try {
        const response = await fetch("/update_contours", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ timestamp: timestamp })
        });
        
        const result = await response.json();
        console.log("Result received:", result);
        
        // Update regular contour plots
        if (result.plots) {
            for (const [key, svgString] of Object.entries(result.plots)) {
                const plotDiv = document.getElementById(`${key}`);
                console.log(`Updating ${key}`);
                if (plotDiv && plotDiv.style.display !== "none") {
                    plotDiv.innerHTML = svgString;
                }
            }
        }
    } catch (error) {
        console.error("Error updating contour plots:", error);
    }
}

// Function to fetch updated bacteria contour plots for a specific timestamp
async function updateContourPlotsBact(timestamp) {
    console.log("=== updateContourPlotsBact called with timestamp:", timestamp);
    
    // Check if the bacteria contour plot container has an SVG
    const contourContainerBact = document.getElementById('plot-container-bigelow');
    console.log("contourContainerBact found:", !!contourContainerBact);
    
    const hasContourDisplayedBact = contourContainerBact && contourContainerBact.querySelector('svg');
    console.log("hasContourDisplayedBact (SVG present):", !!hasContourDisplayedBact);
    
    if (!hasContourDisplayedBact) {
        console.log("No bacteria contour displayed, exiting early");
        return; // No contour plot displayed, do nothing
    }
    console.log("Fetching updated bacteria contours from /update_contours_bact");
    
    try {
        const response = await fetch("/update_contours_bact", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ timestamp: timestamp })
        });
        
        const result = await response.json();
        console.log("Result received:", result);
        
        // Update bacteria contour plots
        if (result.plots_bact) {
            for (const [key, svgString] of Object.entries(result.plots_bact)) {
                const plotDiv = document.getElementById(`${key}`);
                console.log(`Updating ${key}`);
                if (plotDiv && plotDiv.style.display !== "none") {
                    plotDiv.innerHTML = svgString;
                    console.log(`successfully updated ${key}`);
                }
            }
        }
    } catch (error) {
        console.error("Error updating bacteria contour plots:", error);
    }
}

// Debounced versions for the sliders
const debouncedUpdateContours = debounce(updateContourPlots, 300);
const debouncedUpdateContoursBact = debounce(updateContourPlotsBact, 300);

// Attach to your timestamp sliders
document.addEventListener('DOMContentLoaded', function() {
    const timestampSlider1 = document.getElementById('timestamp-slider1');
    
    if (timestampSlider1) {
        // Use 'change' event to trigger only on release
        timestampSlider1.addEventListener('change', function() {
            const timestamp = parseInt(this.value);
            updateContourPlots(timestamp);
        });
    }
    
    const timestampSlider2 = document.getElementById('timestamp-slider2');
    
    if (timestampSlider2) {
        // Use 'change' event to trigger only on release
        timestampSlider2.addEventListener('change', function() {
            const timestamp = parseInt(this.value);
            updateContourPlotsBact(timestamp);
        });
    }
});
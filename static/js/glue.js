

  // Per-case highlight colors
  const caseColors = { 1: '#e05252', 2: '#52b4e0', 3: '#7be052' };

  // Stored values per case per range: caseData[caseNum][rangeId] = value
  const caseData = { 1: {}, 2: {}, 3: {} };

  // Track active case
  let activeCase = 1;

  function getActiveCase() {
	return parseInt(document.querySelector('input[name="caseSelect"]:checked').value);
  }

  // Initialize caseData with default slider values for all cases
  for (let i = 1; i <= 5; i++) {
	const val = document.getElementById(`customRange${i}`).value;
	caseData[1][`customRange${i}`] = val;
	caseData[2][`customRange${i}`] = val;
	caseData[3][`customRange${i}`] = val;
  }

  // Update all case-value spans for a given rangeId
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

  // Refresh highlights across all spans (called on case switch)
  function refreshAllHighlights() {
	for (let i = 1; i <= 5; i++) {
	  updateCaseValueSpans(`customRange${i}`);
	}
  }

  // Load the active case's stored values into the sliders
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

  // Bind sliders
  for (let i = 1; i <= 5; i++) {
	bindRangeToOutput(`customRange${i}`, `rangeValue${i}`);
  }

  // Initial render of all case value spans
  refreshAllHighlights();

  // Handle case switching
  document.querySelectorAll('input[name="caseSelect"]').forEach(radio => {
	radio.addEventListener('change', function() {
	  activeCase = parseInt(this.value);
	  loadCaseIntoSliders(activeCase);
	  refreshAllHighlights();
	});
  });


// related to the timestamp slider
function debounce(fn, delay) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delay);
  };
}

async function fetchPlots(tstmp) {
  const response = await fetch(`/plotcont?tstmp=${tstmp}`);
  const result = await response.json();
  if (result.plots) {
    renderPlots(result.plots);
  }
}

const debouncedFetch = debounce(fetchPlots, 150);

function initSlider() {
  const sliderContainer = document.getElementById("tst-container");
  const slider = document.getElementById("timestamp1");
  const valueLabel = document.getElementById("timestampValue1");

  sliderContainer.style.display = "block";

  slider.addEventListener("input", () => {
    valueLabel.textContent = slider.value;
    debouncedFetch(parseInt(slider.value));
  });
}

// for all

async function computeResult() {
	const spans = document.querySelectorAll('.case-value');
	const numCases = Math.max(...[...spans].map(s => parseInt(s.dataset.case)));
	const numRanges = Math.max(...[...spans].map(s => parseInt(s.dataset.range.replace('customRange', ''))));
	const data = Array.from({ length: numRanges }, () => Array(numCases).fill(null));
	spans.forEach(span => {
		const rangeIdx = parseInt(span.dataset.range.replace('customRange', '')) - 1;
		const caseIdx  = parseInt(span.dataset.case) - 1;
		data[rangeIdx][caseIdx] = parseFloat(span.textContent) || 0;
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
	document.getElementById("result").textContent = result.status;
	
	// Bacteria plot
    const imgBact = document.getElementById("plot-img-bact");
    imgBact.src = "data:image/png;base64," + result.plot_bact;
    imgBact.style.display = "block";


	// Render all SVG plots — no separate fetch calls needed
	renderPlots(result.plots);
	initSlider(); 
}

function renderPlots(plots) {
	for (const [containerId, svg] of Object.entries(plots)) {
		const container = document.getElementById(containerId);
		if (container) {
			container.innerHTML = svg;
		} else {
			console.warn(`No container found for plot: ${containerId}`);
		}
	}
}

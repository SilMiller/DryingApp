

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


// related to the timestamp slider
function debounce(fn, delay) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delay);
  };
}

async function fetchPlots(endpoint, tstmp) {
  try {
    const response = await fetch(`${endpoint}?tstmp=${tstmp}`);
    
    // Check if response is OK
    if (!response.ok) {
      console.error(`Server error: ${response.status} ${response.statusText}`);
      const text = await response.text();
      console.error('Response body:', text);
      return;
    }
    
    // Check if response is actually JSON
    const contentType = response.headers.get("content-type");
    if (!contentType || !contentType.includes("application/json")) {
      const text = await response.text();
      console.error('Expected JSON but got:', contentType, text);
      return;
    }
    
    const result = await response.json();
    if (result.plots) renderPlots(result.plots);
    
  } catch (error) {
    console.error('Fetch error:', error);
    // Optionally show user-friendly error message
  }
}

const debouncedFetch = debounce(fetchPlots, 200);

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
	renderPlots(result.plots_bact);
	initSlider("tst-container",  "timestamp1", "timestampValue1", "/plotcont");
	initSlider("tst-container2", "timestamp2", "timestampValue2", "/plotbact");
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

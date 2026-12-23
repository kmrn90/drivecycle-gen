// Exercises the static (GitHub Pages) build of docs/index.html outside a browser and prints what
// happened as JSON. Used by tests/test_drivecycle_gen.py.
//
// The static page is a viewer of results the Python simulator produced ahead of time: it has no Run
// button, and nothing a visitor does may alter a result. This lifts the page's real functions out of
// the HTML (no copies), gives them a stand-in for the form controls, puts the page into viewer mode,
// loads each preset from docs/demo_data.json the way the page does, changes several settings, calls
// the Run handler anyway and reports whether the displayed result is still the preset.
// Usage: node static_demo_harness.js <docs dir>
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const docsDir = process.argv[2] || path.join(__dirname, '..', 'docs');
const html = fs.readFileSync(path.join(docsDir, 'index.html'), 'utf8');
const bundle = JSON.parse(fs.readFileSync(path.join(docsDir, 'demo_data.json'), 'utf8'));

// Top-level declarations in the page end with a closing brace in column 0.
function extract(name) {
  const fn = new RegExp(`^(?:async )?function ${name}\\(`, 'm').exec(html);
  if (fn) return html.slice(fn.index, html.indexOf('\n}\n', fn.index) + 3);
  const decl = new RegExp(`^(?:const|let) ${name} = .*$`, 'm').exec(html);
  if (!decl) return null;
  if (decl[0].trimEnd().endsWith(';')) return decl[0] + '\n';
  return html.slice(decl.index, html.indexOf('\n};\n', decl.index) + 4);
}

const NAMES = [
  'SEGMENT_DEFAULT_ETW_LBS', 'STATIC_RUN_HINT', 'KM_TO_MI', 'MI_TO_KM',
  'isImp', 'distInputGet', 'distInputSet', 'setEvRangeUi', 'setAutoStopsUi',
  'SPEED_SETTINGS', 'speedDeltaShown', 'setSpeedSettingUi', 'OWN_CAR', 'ownCarShown', 'ownCarValue', 'setOwnCarUi', 'setOwnCarFrom',
  'getSelectedVehicleEtwLbs', 'ensureProfileRangeFields', 'setStatus', 'setCliText', 'refreshCliCommand',
  'applyViewerMode', 'loadPreset', 'runSimulation',
];
const parts = NAMES.map((name) => {
  const src = extract(name);
  if (!src) throw new Error(`docs/index.html does not define ${name}`);
  return src;
});

const prelude = `
var demoBundle = __bundle, appConfig = __bundle.config, isLive = false;
var currentPayload = null, currentFleet = null;
var unitSystem = 'imperial', speedUnitOverride = 'auto', activePresetId = null, activeMode = 'trip', preferredRegion = null, activeSimJob = null;
var originPt = null, destPt = null, customStops = [], pinsDirty = false, ptIdx = 0, hoverIdx = null;
var __controls = { seedInput: { value: '83' } };
function $(id) {
  if (!__controls[id]) {
    const el = { value: '', checked: false, textContent: '', title: '', hidden: false, dataset: {}, querySelector: () => null };
    el.classList = { add: () => { el.hidden = true; }, remove: () => { el.hidden = false; }, contains: () => el.hidden };
    __controls[id] = el;
  }
  return __controls[id];
}
function cancelActiveSimulation() {}
function findAnchorById() { return null; }
function setPickingTarget() {}
function syncModeUI() {}
function highlightPills() {}
function syncWaypointInputs() {}
function syncDefaultAuxSlidersForPowertrain() {}
function updateLoadLabel() {}
function updateVehicleSettingsReadouts() {}
function resetZoom() {}
function renderRoutePayload() {}
function buildCliCommand() {
  return ['drivecycle-gen', activeMode, '--style', $('styleSel').value, '--traffic', $('trafficSel').value,
    '--weather', $('weatherSel').value, '--vehicle-type', $('vehTypeSel').value, '--seed', $('seedInput').value].join(' ');
}
`;

const scenario = `
(async function () {
  const shown = () => JSON.stringify([currentPayload.summary, currentPayload.prof, currentPayload.segs, currentPayload.stops]);
  const out = { presets: {} };
  $('localRunBox').hidden = true;  // as in the page markup
  applyViewerMode();
  out.run_button_hidden = $('runRow').hidden;
  out.command_box_hidden = $('localRunBox').hidden;
  out.badge = $('modeBadge').textContent;
  for (const pr of demoBundle.presets) {
    loadPreset(pr.preset_id);
    const original = JSON.stringify([pr.summary, pr.prof, pr.segs, pr.stops]);
    $('styleSel').value = 'aggressive';
    $('trafficSel').value = 'free_flow';
    $('weatherSel').value = 'detroit_extreme_cold';
    $('vehTypeSel').value = 'ice';
    $('seedInput').value = '99';
    refreshCliCommand();  // what the settings panel's change listener calls
    await runSimulation();
    await runSimulation();
    out.presets[pr.preset_id] = {
      shown_is_the_preset: shown() === original,
      command: $('localRunCmd').textContent,
      command_matches_advanced_panel: $('localRunCmd').textContent === $('cliCode').textContent,
    };
  }
  setStatus('Pin placed (42.1, -83.2). Click Run Simulation to route.');
  out.pin_prompt = $('statusMsg').textContent;
  return JSON.stringify(out);
})()
`;

const sandbox = { __bundle: bundle, structuredClone, console };
vm.runInNewContext(prelude + parts.join('\n') + scenario, sandbox, { filename: 'index.html (extracted)' })
  .then((result) => { process.stdout.write(result + '\n'); })
  .catch((err) => { console.error(err); process.exit(1); });

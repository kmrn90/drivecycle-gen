// Exercises pieces of docs/index.html that need no map or canvas, outside a browser, and prints what
// happened as JSON. Used by tests/test_drivecycle_gen.py (the medium web findings of the bug report).
//
// Like static_demo_harness.js this lifts the page's real functions out of the HTML (no copies) and
// gives them stand-ins for the form controls, fetch, the clipboard and the functions that draw.
// Usage: node ui_page_harness.js <docs dir>
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const docsDir = process.argv[2] || path.join(__dirname, '..', 'docs');
const html = fs.readFileSync(path.join(docsDir, 'index.html'), 'utf8');
const bundle = JSON.parse(fs.readFileSync(path.join(docsDir, 'demo_data.json'), 'utf8'));

// Top-level declarations in the page end with a closing brace (or bracket) in column 0.
function extract(name) {
  const fn = new RegExp(`^(?:async )?function ${name}\\(`, 'm').exec(html);
  if (fn) return html.slice(fn.index, html.indexOf('\n}\n', fn.index) + 3);
  const decl = new RegExp(`^(?:const|let) ${name} = .*$`, 'm').exec(html);
  if (!decl) return null;
  if (decl[0].trimEnd().endsWith(';')) return decl[0] + '\n';
  const end = /\n[}\]][^\n]*;\n/.exec(html.slice(decl.index));
  return html.slice(decl.index, decl.index + end.index + end[0].length);
}

const NAMES = [
  'STATIC_RUN_HINT', 'FLEET_EXPIRED_MSG', 'MIN_AUX_POWER_KW', '_CRC32_TABLE', 'ROUTE_SHARED_CONTROL_IDS',
  'snapshotRouteControls', 'restoreRouteControls',
  'setStatus', 'setCliText', 'refreshCliCommand', 'crc32Bytes', 'buildZipBlob',
  'clientHvacAuxPowerKw', 'legacyCopyText', 'copyCliWithFeedback',
  'syncFleetExportOptions', 'exportFleetBundle', 'selectFleetDriver',
  'markPinsChanged', 'loadFleetPreset', 'switchMode', 'rerenderActiveForUnits',
  // the low-severity web findings (W26-W31)
  'KM_TO_MI', 'MI_TO_KM', 'isImp', 'distUnit', 'convDistKm', 'fmtDist', 'fmtSignedPct', 'drawChartHeader',
  'distInputGet', 'distInputSet', 'evRangeMiFromUi', 'setEvRangeUi', 'autoStopsKmFromUi', 'setAutoStopsUi',
  'syncDistanceInputUnits', 'setUnitSystem', 'cliNum', 'handleGlobalEscape', 'mapHoverBound', 'bindLayerHoverOnce',
];
const parts = NAMES.map((name) => {
  const src = extract(name);
  if (!src) throw new Error(`docs/index.html does not define ${name}`);
  return src;
});

const prelude = `
var demoBundle = __bundle, appConfig = __bundle.config, isLive = true;
var currentPayload = null, currentFleet = null, lastRoutePayload = null, lastRoutePresetId = null;
var activePresetId = null, activeMode = 'trip', preferredRegion = null, activeSimJob = null;
var originPt = null, destPt = null, customStops = [], pinsDirty = false, ptIdx = 0, hoverIdx = null;
var selectedFleetDriverId = null, mapGl = null, mapGlReady = false, mapUseFallback = true;
var zoomMinF = 0.0, zoomMaxF = 1.0, routeControlsSnapshot = null;
var unitSystem = 'imperial', pickingTarget = null, mapPopup = { remove() {} }, __cancels = [];
var __calls = [], __downloads = [], __fetchStatus = 404, __controls = {};
function __option(value, textContent) { return { value, textContent, disabled: false }; }
__controls.fleetExportFmtSel = {
  value: 'csv_zip',
  options: [
    __option('csv_zip', 'CSV Bundle (.zip)'), __option('mat_csv_zip', 'MATLAB .mat + CSV (.zip)'),
    __option('npz_csv_zip', 'NumPy .npz + CSV (.zip)'), __option('all_zip', 'All Formats: CSV+MAT+NPZ (.zip)'),
    __option('summary_csv', 'Drivers Summary (.csv)'), __option('fleet_json', 'Fleet Analytics (.json)'),
  ],
};
function $(id) {
  if (!__controls[id]) {
    const el = { value: '', checked: false, textContent: '', title: '', hidden: false, disabled: false, dataset: {}, querySelector: () => ({}) };
    el.classList = { add: () => { el.hidden = true; }, remove: () => { el.hidden = false; }, contains: () => el.hidden };
    __controls[id] = el;
  }
  return __controls[id];
}
async function fetch(url) { __calls.push('fetch ' + url); return { ok: __fetchStatus === 200, status: __fetchStatus, json: async () => ({}), blob: async () => new Blob(['x']) }; }
function downloadBlob(blob, name) { __downloads.push({ name, blob }); }
function cancelActiveSimulation(msg) { __cancels.push(msg); }
function setPickingTarget(v) { pickingTarget = v; }
function syncModeUI() {}
function highlightPills() {}
function syncWaypointInputs() {}
function refreshDraggableMarkers() {}
function updatePreviewLine() {}
function noteInputChangedWhileRunning() {}
function syncDefaultAuxSlidersForPowertrain() {}
function updateVehicleSettingsReadouts() {}
function updateLoadLabel() {}
function updateConfigSummaryCards() {}
function updateZoomStatus() {}
function ensureProfileRangeFields() {}
function resetZoom() { zoomMinF = 0.0; zoomMaxF = 1.0; }
function buildPlotProfileCsv() { return 'profile'; }
function buildFleetDriversSummaryCsv() { return 'summary'; }
function buildCliCommand() { return 'drivecycle-gen ' + activeMode + ' --to ' + (destPt ? destPt.name : 'preset'); }
function renderFleet(data, opts) { currentFleet = data; __calls.push('renderFleet ' + JSON.stringify(opts || {})); syncFleetExportOptions(); }
function renderRoutePayload(payload) { lastRoutePayload = payload; __calls.push('renderRoutePayload ' + payload.title); }
function loadPreset(pid) {
  const pr = demoBundle.presets.find(p => p.preset_id === pid);
  activePresetId = pid; activeMode = (pr.params && pr.params.mode) || 'trip'; currentPayload = pr;
  lastRoutePresetId = pid; renderRoutePayload(pr);
}
`;

const scenario = `
(async function () {
  const out = {};
  const status = () => $('statusMsg').textContent;
  const opts = () => $('fleetExportFmtSel').options.map(o => o.textContent + (o.disabled ? ' [disabled]' : ''));

  // W22: 0 degC is a temperature
  out.hvac_kw = { at_0c: clientHvacAuxPowerKw(0, 'bev'), at_20c: clientHvacAuxPowerKw(20, 'bev'), no_value: clientHvacAuxPowerKw(null, 'bev') };

  // W9: the controls describe another fleet, then the fleet preset is loaded
  $('regionSel').value = 'metro_detroit_north'; $('vehTypeSel').value = 'ice'; $('condSel').value = 'snow';
  $('fleetTowRange').value = '50'; $('fleetDrivers').value = '12'; $('fleetDays').value = '3'; $('fleetStartDate').value = '2026-08-01';
  loadFleetPreset();
  out.fleet_preset = {
    mode: activeMode, region: $('regionSel').value, segment: $('vehSegSel').value, vehicle_type: $('vehTypeSel').value,
    ev_range: $('evRangeInput').value, condition: $('condSel').value, towing_pct: $('fleetTowRange').value,
    drivers: $('fleetDrivers').value, days: $('fleetDays').value, start_date: $('fleetStartDate').value,
    has_params: Boolean(demoBundle.sample_fleet.params),
  };

  // W13: a precomputed fleet has no fleet id, so the simulator cannot write MAT / NPZ for it
  out.sample_fleet_export_options = opts();
  $('fleetExportFmtSel').value = 'mat_csv_zip';
  await exportFleetBundle();
  out.sample_fleet_mat_export = { status: status(), downloads: __downloads.length };

  // W11: what the browser packages is named for what it is, and the entries carry a real date
  $('fleetExportFmtSel').value = 'csv_zip';
  await exportFleetBundle();
  const zip = __downloads[__downloads.length - 1];
  const bytes = new Uint8Array(await zip.blob.arrayBuffer());
  const dv = new DataView(bytes.buffer);
  const names = [];
  for (let off = 0; dv.getUint32(off, true) === 0x04034b50;) {
    const n = dv.getUint16(off + 26, true);
    names.push(new TextDecoder().decode(bytes.slice(off + 30, off + 30 + n)));
    off += 30 + n + dv.getUint32(off + 18, true);
  }
  out.browser_zip = { file: zip.name, names, dos_date: dv.getUint16(12, true), year: 1980 + (dv.getUint16(12, true) >> 9), status: status() };
  const fixed = new DataView(await buildZipBlob([{ name: 'a.txt', data: 'a' }], new Date(2026, 11, 15, 10, 30, 8)).arrayBuffer());
  out.zip_stamp = { date: fixed.getUint16(12, true), time: fixed.getUint16(10, true) };

  // W10: leaving the Fleet tab shows a route again, entering it shows a fleet
  activeMode = 'trip';
  loadPreset('detroit_rush');
  $('vehTypeSel').value = 'ice'; $('condSel').value = 'rain';  // what the route on screen was made with
  __calls.length = 0;
  loadFleetPreset();
  const in_fleet = { mode: activeMode, vehicle_type: $('vehTypeSel').value, condition: $('condSel').value, calls: __calls.slice() };
  currentPayload = { title: 'driver week' };  // what selecting a driver leaves on the plots
  __calls.length = 0;
  switchMode('trip');
  out.tabs = { in_fleet, back: {
    mode: activeMode, shown: currentPayload.title, preset: activePresetId, calls: __calls.slice(),
    vehicle_type: $('vehTypeSel').value, condition: $('condSel').value,
  } };

  // W20: a units change re-labels the fleet without resetting the view
  switchMode('fleet');
  __calls.length = 0;
  rerenderActiveForUnits();
  out.units_change = __calls.slice();

  // W14: the simulator no longer holds this fleet
  renderFleet(Object.assign({}, demoBundle.sample_fleet, { fleet_id: 'gone', driver_payloads: {} }));
  out.held_fleet_export_options = opts();
  await selectFleetDriver(currentFleet.fleet.drivers[0].driver_id, false);
  out.expired_driver = { status: status(), selected: selectedFleetDriverId };
  $('fleetExportFmtSel').value = 'npz_csv_zip';
  await exportFleetBundle();
  out.expired_export = status();
  __fetchStatus = 500;
  await selectFleetDriver(currentFleet.fleet.drivers[0].driver_id, false);
  out.failed_driver = status();

  // W21: the copy button reports what happened
  const btn = $('copyCliBtn');
  $('cliCode').textContent = 'drivecycle-gen trip';
  __clip.mode = 'ok'; await copyCliWithFeedback(btn, 'Copy'); const ok = btn.textContent;
  __clip.mode = 'missing'; __clip.exec = true; await copyCliWithFeedback(btn, 'Copy'); const fallback = btn.textContent;
  __clip.mode = 'missing'; __clip.exec = false; await copyCliWithFeedback(btn, 'Copy'); const none = btn.textContent;
  __clip.mode = 'reject'; await copyCliWithFeedback(btn, 'Copy'); const rejected = btn.textContent;
  out.copy = { ok, fallback, none, rejected, written: __clip.written, status: status() };

  // W16: the viewer says the result on screen is still the preset
  isLive = false;
  loadPreset('eisenhower_unladen');
  destPt = { lat: 39.74, lon: -104.99, name: 'my_pin' };
  markPinsChanged('Pin placed. Click Run Simulation to route.');
  out.viewer_pin = { status: status(), shown: currentPayload.title, command: $('cliCode').textContent };

  // ---- Low-severity web findings ----
  // W28: a grade is printed with one sign
  out.signed_pct = [fmtSignedPct(-0.1), fmtSignedPct(4.24), fmtSignedPct(-0.04), fmtSignedPct(0)];

  // W27: on a narrow chart the two header labels share the width instead of overprinting
  const header = (width) => {
    const drawn = [];
    const ctx = { textAlign: '', fillStyle: '', measureText: (t) => ({ width: 6.5 * t.length }), fillText: (t, x, y, maxW) => drawn.push({ x, w: Math.min(maxW, 6.5 * t.length) }) };
    const k = drawChartHeader(ctx, 50, width - 50, 15, [['DEM Elevation (ft)', '#111']], [['Speed (mph)  ·  - - Limit  ·  - - Base', '#222']]);
    return { k, left_end: drawn[0].x + drawn[0].w, right_start: drawn[1].x, right_end: drawn[1].x + drawn[1].w, x1: width - 50 };
  };
  out.chart_header = { phone: header(390), desktop: header(1200) };

  // W31: the two distance inputs follow the Units setting, and the simulator still gets miles and km
  isLive = true; activeMode = 'road-trip'; currentPayload = null; currentFleet = null;
  unitSystem = 'imperial';
  setEvRangeUi(280); setAutoStopsUi(null); syncDistanceInputUnits();
  const imp = { label: $('evRangeLbl').textContent, stop_label: $('autoKmLbl').textContent, shown: $('evRangeInput').value };
  setUnitSystem('metric');
  const met = { label: $('evRangeLbl').textContent, stop_label: $('autoKmLbl').textContent, shown: $('evRangeInput').value, miles: evRangeMiFromUi() };
  $('evRangeInput').value = '500'; $('autoKmInput').value = '200';   // typed while the page shows km
  const typed = { miles: evRangeMiFromUi(), stop_km: autoStopsKmFromUi() };
  setUnitSystem('imperial');
  const again = { shown: $('evRangeInput').value, stop_shown: $('autoKmInput').value, stop_km: autoStopsKmFromUi() };
  setEvRangeUi(280); setUnitSystem('metric'); setUnitSystem('imperial'); setUnitSystem('metric'); setUnitSystem('imperial');
  out.unit_inputs = { imp, met, typed, again, round_trip: { shown: $('evRangeInput').value, miles: evRangeMiFromUi() } };

  // W31: Esc in a text box does not cancel the running simulation; elsewhere it does
  activeSimJob = { id: 'job1' }; pickingTarget = null; __cancels.length = 0;
  handleGlobalEscape({ key: 'Escape', target: { tagName: 'INPUT' } });
  const while_typing = __cancels.length;
  handleGlobalEscape({ key: 'Escape', target: { tagName: 'BODY' } });
  out.escape = { while_typing, elsewhere: __cancels.length };
  activeSimJob = null;

  // W26: a hover handler is registered once however often the map style reloads
  const registered = [];
  mapGl = { on: (type, layer) => registered.push(type + ' ' + layer), getCanvas: () => ({ style: {} }) };
  for (let i = 0; i < 7; i++) { bindLayerHoverOnce('stops-circle', () => {}); bindLayerHoverOnce('fleet-pois-circle', () => {}); }
  out.hover_handlers = registered;
  mapGl = null;
  return JSON.stringify(out);
})()
`;

const clip = { mode: 'ok', exec: true, written: [] };
const navigatorStub = {};
Object.defineProperty(navigatorStub, 'clipboard', {
  get() {
    if (clip.mode === 'missing') return undefined;
    return {
      writeText: (text) => {
        if (clip.mode === 'reject') return Promise.reject(new Error('NotAllowedError'));
        clip.written.push(text);
        return Promise.resolve();
      },
    };
  },
});
const documentStub = {
  body: { appendChild() {}, removeChild() {} },
  createElement: () => ({ style: {}, setAttribute() {}, select() {} }),
  execCommand: () => clip.exec,
};
const sandbox = {
  __bundle: bundle, __clip: clip, structuredClone, console, Blob, TextEncoder, TextDecoder,
  navigator: navigatorStub, document: documentStub, setTimeout: () => 0,
};
vm.runInNewContext(prelude + parts.join('\n') + scenario, sandbox, { filename: 'index.html (extracted)' })
  .then((result) => { process.stdout.write(result + '\n'); })
  .catch((err) => { console.error(err); process.exit(1); });

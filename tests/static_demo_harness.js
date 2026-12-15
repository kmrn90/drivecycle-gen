// Runs the static-demo "Run" path of docs/index.html outside a browser and prints what it did as JSON.
//
// Used by tests/test_drivecycle_gen.py. It lifts the real functions out of the page (no copies), gives
// them a stand-in for the form controls, loads each preset from docs/demo_data.json the way the page
// does, presses Run, and reports the before/after numbers. Usage: node static_demo_harness.js <docs dir>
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

const REQUIRED = [
  'COND_PARAMS', 'STYLE_MULT', 'TRAFFIC_MULT', 'KM_TO_MI', 'KPH_TO_MPH', 'WEATHER_BASE_TEMP',
  'SEGMENT_DEFAULT_ETW_LBS', 'MIN_AUX_POWER_KW', 'DEFAULT_AUX_COLD_PEAK_KW', 'DEFAULT_AUX_HOT_PEAK_KW', 'TRAILER_AERO_MULT',
  'getSelectedVehicleEtwLbs', 'getTrailerWeightLbs', 'getLoadFactorFromUi', 'saeJ2807FrontalAreaSqft',
  'clientTowingRoadLoadMult70', 'getMinAuxPowerKw', 'getDefaultAuxColdPeakKw', 'getDefaultAuxHotPeakKw',
  'getVehicleThermalSettings', 'clientColdRoadLoadMult', 'clientHvacAuxPowerKw', '_towGradeTrimKph', '_mulberry32',
  'ensureProfileRangeFields', 'loadPreset', 'resynthesizeClientDemo',
];
// Present only once the fix is in; optional so the harness can also show the behaviour of older pages.
const OPTIONAL = [
  'CLIENT_DEFAULT_SEG_CFG', 'readClientDemoInputs', 'deriveClientBaseInputs', 'clientSteadyWheelPowerKw',
  'clientStepBurnMi', 'clientSeedSpeedVariation',
];

const parts = [];
for (const name of REQUIRED) {
  const src = extract(name);
  if (!src) throw new Error(`docs/index.html no longer defines ${name}`);
  parts.push(src);
}
for (const name of OPTIONAL) {
  const src = extract(name);
  if (src) parts.push(src);
}

const prelude = `
var demoBundle = __bundle, appConfig = __bundle.config, isLive = false;
var basePayload = null, clientBaseInputs = null, currentPayload = null;
var activePresetId = null, activeMode = 'trip', preferredRegion = null, activeSimJob = null;
var originPt = null, destPt = null, customStops = [], pinsDirty = false, ptIdx = 0, hoverIdx = null;
var auxColdCustom = false, auxHotCustom = false, unitSystem = 'us', lastStatus = '';
var __controls = { seedInput: { value: '83' } };
function $(id) {
  if (!__controls[id]) __controls[id] = { value: '', checked: false, querySelector: () => null };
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
function buildCliCommand() { return 'drivecycle-gen (rebuilt)'; }
function setStatus(msg) { lastStatus = msg; }
`;

const scenario = `
(function () {
  const sum = (a) => Math.round((a || []).reduce((x, y) => x + y, 0) * 10) / 10;
  const full = () => JSON.stringify([currentPayload.summary, currentPayload.prof, currentPayload.segs, currentPayload.cli_command]);
  const snap = () => {
    const s = currentPayload.summary, f = currentPayload.prof, n = f.time_s.length;
    return {
      max_speed_kph: s.max_speed_kph, mean_speed_kph: s.mean_speed_kph, drive_min: s.drive_min,
      distance_km: s.distance_km, amb_temp_mean_c: s.amb_temp_mean_c, end_range_mi: s.end_range_mi,
      time_end_min: f.time_s[n - 1] / 60, time_start_s: f.time_s[0],
      prof_max_kph: Math.max(...f.speed_kph),
      n_slow: f.speed_kph.filter(v => v >= 3 && v < 18).length,
      speed_sum: sum(f.speed_kph), wheel_power_sum: sum(f.wheel_power_kw), range_sum: sum(f.est_range_mi),
      time_monotonic: f.time_s.every((v, i) => i === 0 || v >= f.time_s[i - 1]),
      all_finite: Object.values(f).every(a => a.every(v => typeof v !== 'number' || Number.isFinite(v))),
    };
  };
  const firstDiff = (a, b) => {
    const A = JSON.parse(a), B = JSON.parse(b);
    for (const k of Object.keys(B[0])) if (JSON.stringify(A[0][k]) !== JSON.stringify(B[0][k])) return 'summary.' + k + ': ' + A[0][k] + ' -> ' + B[0][k];
    for (const k of Object.keys(B[1])) if (JSON.stringify(A[1][k]) !== JSON.stringify(B[1][k])) return 'prof.' + k;
    return 'segs or cli_command';
  };
  const out = { unchanged: {}, cases: {} };

  // 1. Run on every preset with nothing changed, twice.
  for (const pr of demoBundle.presets) {
    loadPreset(pr.preset_id);
    const before = full();
    const a = snap();
    resynthesizeClientDemo();
    resynthesizeClientDemo();
    const after = full();
    out.unchanged[pr.preset_id] = { identical: before === after, first_difference: before === after ? null : firstDiff(before, after), before: a, after: snap() };
  }

  // 2. One setting changed at a time on the rush-hour commute, then put back.
  const run = (label, id, value) => { $(id).value = value; resynthesizeClientDemo(); out.cases[label] = snap(); return full(); };
  loadPreset('detroit_rush');
  const base = full();
  out.cases.base = snap();
  run('traffic_auto', 'trafficSel', 'auto');
  out.cases.traffic_reverted_identical = run('traffic_back', 'trafficSel', 'rush_hour') === base;
  run('style_calm', 'styleSel', 'calm');
  loadPreset('detroit_rush');
  run('seed_84', 'seedInput', '84');
  run('seed_85', 'seedInput', '85');
  out.cases.seed_reverted_identical = run('seed_back', 'seedInput', '83') === base;
  loadPreset('detroit_rush');
  run('extreme_cold', 'weatherSel', 'detroit_extreme_cold');

  // 3. A named weather scenario changed to another keeps the altitude / time-of-day offset.
  loadPreset('eisenhower_snow');
  out.cases.snow_base = snap();
  run('snow_to_summer', 'weatherSel', 'denver_summer');
  return JSON.stringify(out);
})()
`;

const sandbox = { __bundle: bundle, structuredClone, console };
const result = vm.runInNewContext(prelude + parts.join('\n') + scenario, sandbox, { filename: 'index.html (extracted)' });
process.stdout.write(result + '\n');

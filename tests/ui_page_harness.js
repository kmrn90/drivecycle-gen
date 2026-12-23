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
  'KM_TO_MI', 'MI_TO_KM', 'OWN_CAR', 'STATIC_RUN_HINT', 'FLEET_EXPIRED_MSG', 'MIN_AUX_POWER_KW', '_CRC32_TABLE', 'ROUTE_SHARED_CONTROL_IDS',
  'snapshotRouteControls', 'restoreRouteControls',
  'setStatus', 'setCliText', 'refreshCliCommand', 'crc32Bytes', 'buildZipBlob',
  'clientHvacAuxPowerKw', 'legacyCopyText', 'copyCliWithFeedback',
  'syncFleetExportOptions', 'exportFleetBundle', 'selectFleetDriver',
  'markPinsChanged', 'loadFleetPreset', 'switchMode', 'rerenderActiveForUnits',
  // the low-severity web findings (W26-W31)
  'isImp', 'distUnit', 'convDistKm', 'fmtDist', 'fmtSignedPct', 'drawChartHeader',
  // typed places and result notices
  'escHtml', 'resolveTypedPlace', 'resolveTypedPlaces', 'resolveSharedWorkplacePt', 'routeNotices', 'DELAY_KINDS', 'delaySentence', 'fmtHrMin', 'ferryNotice', 'STOP_SOURCES', 'stopSourceText', 'stopPowerText', 'elevationNotice', 'driversRanEmpty',
  'fleetNotices', 'renderNotices', '_haversineKm', 'dropScenarioStops', 'keepScenarioStop', 'pinMoved',
  'distInputGet', 'distInputSet', 'evRangeMiFromUi', 'setEvRangeUi', 'autoStopsKmFromUi', 'setAutoStopsUi',
  'ownCarShown', 'ownCarValue', 'setOwnCarUi', 'setOwnCarFrom', 'ownCarParams', 'ownRoadLoad', 'ownCarCliFlags', 'syncOwnCarInputs',
  'SEGMENT_DEFAULT_ETW_LBS', 'getSelectedVehicleEtwLbs',
  'SPEED_SETTINGS', 'speedDeltaShown', 'keepSpeedSettingsAcross', 'speedSettingMph', 'setSpeedSettingUi', 'normalizeSpeedSetting', 'speedSettingsSummary', 'syncSpeedSettingInputs', 'speedCliFlags',
  'syncDistanceInputUnits', 'syncEvRangeLimits', 'vehicleTypeChanged', 'MAP_FALLBACK_NOTICE', 'setUnitSystem', 'cliNum', 'handleGlobalEscape', 'mapHoverBound', 'bindLayerHoverOnce',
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
var unitSystem = 'imperial', speedUnitOverride = 'auto', pickingTarget = null, mapPopup = { remove() {} }, __cancels = [];
var __toggled = {}, __calls = [], __downloads = [], __fetchStatus = 404, __controls = {};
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
    el.classList = { add: () => { el.hidden = true; }, remove: () => { el.hidden = false; }, contains: () => el.hidden, toggle: (_c, on) => { __toggled[id] = on; } };
    __controls[id] = el;
  }
  return __controls[id];
}
async function fetch(url) { __calls.push('fetch ' + url); return { ok: __fetchStatus === 200, status: __fetchStatus, json: async () => ({}), blob: async () => new Blob(['x']) }; }
function downloadBlob(blob, name) { __downloads.push({ name, blob }); }
function cancelActiveSimulation(msg) { __cancels.push(msg); }
var scenarioStops = null, fleetCenterPt = null, fleetSharedWorkPt = null, fleetLocMode = 'city', __places = {}, __lookups = [];
async function fetchGeocode(q) { __lookups.push(q); return __places[q.toLowerCase()] || []; }
function updateFleetControlVisibility() {}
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

  // The driver's own cruising and passing speeds: blank is the style's, the simulator gets mph in any unit
  const speedFields = () => ({
    cruise: $('cruiseOverInput').value, pass: $('passBoostInput').value,
    cruise_mph: speedSettingMph('cruiseOverInput'), pass_mph: speedSettingMph('passBoostInput'),
    labels: [$('cruiseOverLbl').textContent, $('passBoostLbl').textContent],
    hints: [$('cruiseOverInput').placeholder, $('passBoostInput').placeholder],
    summary: speedSettingsSummary(),
  });
  activeMode = 'trip'; $('styleSel').value = 'aggressive';
  setSpeedSettingUi('cruiseOverInput', null); setSpeedSettingUi('passBoostInput', null); syncSpeedSettingInputs();
  const blank = { ...speedFields(), cli: speedCliFlags() };
  $('cruiseOverInput').value = '5'; $('passBoostInput').value = '0';       // typed in mph
  normalizeSpeedSetting('cruiseOverInput'); normalizeSpeedSetting('passBoostInput');
  const set_mph = { ...speedFields(), cli: speedCliFlags() };
  setUnitSystem('metric');
  const in_kph = speedFields();
  $('cruiseOverInput').value = '100'; $('passBoostInput').value = '-3';    // out of range, typed in km/h
  normalizeSpeedSetting('cruiseOverInput'); normalizeSpeedSetting('passBoostInput');
  const clamped = speedFields();
  setSpeedSettingUi('cruiseOverInput', 5); setSpeedSettingUi('passBoostInput', 6);
  setUnitSystem('imperial'); setUnitSystem('metric'); setUnitSystem('imperial');
  const back = speedFields();
  // a visit to the Fleet tab, whose preset clears them, does not lose the route's own
  snapshotRouteControls();
  setSpeedSettingUi('cruiseOverInput', null); setSpeedSettingUi('passBoostInput', null);
  const in_fleet_tab = [speedSettingMph('cruiseOverInput'), speedSettingMph('passBoostInput')];
  restoreRouteControls();
  const after_fleet_tab = [speedSettingMph('cruiseOverInput'), speedSettingMph('passBoostInput')];
  activeMode = 'fleet'; syncSpeedSettingInputs();
  const fleet = { ...speedFields(), cli: speedCliFlags(), note: $('speedSetNote').textContent };
  $('styleSel').value = 'sample'; activeMode = 'road-trip'; syncSpeedSettingInputs();
  const drawn = { hints: [$('cruiseOverInput').placeholder, $('passBoostInput').placeholder], cli: speedCliFlags() };
  setSpeedSettingUi('cruiseOverInput', null); setSpeedSettingUi('passBoostInput', null); $('styleSel').value = 'moderate';
  out.speed_settings = { blank, set_mph, in_kph, clamped, back, in_fleet_tab, after_fleet_tab, fleet, drawn };

  // The figures of the user's own car: blank is the segment's average, the simulator gets pounds and lbf in any unit
  const ownIds = Object.keys(OWN_CAR);
  const own = () => ({
    shown: ownIds.map(id => $(id).value), hints: ownIds.map(id => $(id).placeholder), labels: ownIds.map(id => $(OWN_CAR[id].lbl).textContent),
    sent: ownCarParams(), cli: ownCarCliFlags(), state: $('ownCarState').textContent, warn: !__toggled.ownCarWarn,
    battery_hidden: __toggled.ownBattField, range_hint: $('evRangeInput').placeholder, weight_used: getSelectedVehicleEtwLbs(),
  });
  activeMode = 'trip'; $('vehSegSel').value = 'midsize_car'; $('vehTypeSel').value = 'bev';
  setOwnCarFrom(null); syncOwnCarInputs();
  const own_blank = own();
  ['4250', '75', '27.02', '0.2873', '0.0122'].forEach((v, i) => { $(ownIds[i]).value = v; });
  syncOwnCarInputs();
  const own_set = own();
  setUnitSystem('metric');
  const own_metric = own();
  $('ownWeightInput').value = '2000'; syncOwnCarInputs();
  const own_typed_kg = own().sent.test_weight_lbs;
  setOwnCarUi('ownWeightInput', 4250); setUnitSystem('imperial'); setUnitSystem('metric'); setUnitSystem('imperial');
  const own_back = own();
  snapshotRouteControls(); setOwnCarFrom({}); const own_in_fleet = own().cli; restoreRouteControls();
  const own_after_fleet = own().cli;
  $('ownRlBInput').value = ''; syncOwnCarInputs();
  const own_two_of_three = own();
  setOwnCarUi('ownRlBInput', -0.2);
  $('vehTypeSel').value = 'ice'; vehicleTypeChanged(); syncOwnCarInputs();
  const own_gas = own();
  setOwnCarFrom(null); $('vehTypeSel').value = 'bev'; $('vehSegSel').value = 'midsize_suv'; syncOwnCarInputs();
  out.own_car = { own_blank, own_set, own_metric, own_typed_kg, own_back, own_in_fleet, own_after_fleet, own_two_of_three, own_gas };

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

  // ---- Places typed without picking a suggestion ----
  isLive = true; activeMode = 'road-trip';
  __places = { 'memphis, tn': [{ short_name: 'Memphis, Tennessee', lat: 35.15, lon: -90.05 }, { short_name: 'Memphis, Missouri', lat: 40.46, lon: -92.17 }] };
  originPt = { lat: 36.16, lon: -86.78, name: 'Nashville, TN' };
  destPt = { lat: 35.93, lon: -86.87, name: 'Franklin, TN' };
  customStops = [];
  $('originInput').value = 'nashville, tn '; $('destInput').value = 'Memphis, TN';
  await resolveTypedPlaces();
  const typed_dest = { origin: originPt.name, dest: destPt.name, lat: destPt.lat, lookups: __lookups.slice() };
  const attempt = async () => { try { await resolveTypedPlaces(); return null; } catch (e) { return e.message; } };
  $('originInput').value = 'Nashville, TN'; $('destInput').value = 'Nowhereville';
  const not_found = { error: await attempt(), dest: destPt.name };
  $('destInput').value = '';
  const empty_box = await attempt();
  activeMode = 'fleet'; $('fleetLocModeSel').value = 'city'; $('fleetDispModeSel').value = 'both';
  fleetCenterPt = { lat: 30.27, lon: -97.74, name: 'Austin, TX' };
  $('fleetCityInput').value = 'Nowhereville';
  const fleet_city = { error: await attempt(), city: fleetCenterPt.name };
  $('fleetCityInput').value = 'Austin, TX'; $('fleetDispModeSel').value = 'residential_only';
  fleetSharedWorkPt = { lat: 30.4, lon: -97.7, name: 'Old Office' }; $('fleetSharedWorkInput').value = 'No Such Office';
  const shared = await attempt();
  out.typed_places = { typed_dest, not_found, empty_box, fleet_city, shared };

  // ---- A scenario's stops and stop settings end with its route ----
  activeMode = 'road-trip';
  const scenario = () => {
    const tunnel = { lat: 39.68, lon: -105.9, name: 'Tunnel', mode: 'park', dwell_min: 5 };
    originPt = { lat: 39.74, lon: -104.99, name: 'Denver, CO' }; destPt = { lat: 39.63, lon: -106.07, name: 'Silverthorne, CO' };
    customStops = [tunnel]; $('stopModeSel').value = 'park'; setAutoStopsUi(null);
    scenarioStops = { stops: [tunnel], stopMode: 'park', stopKm: 0 };
    $('originInput').value = originPt.name; $('destInput').value = destPt.name;
    return tunnel;
  };
  const state = () => [customStops.map(s => s.name), $('stopModeSel').value];
  scenario(); await resolveTypedPlaces(); const same_route = state();
  scenario(); $('destInput').value = 'Memphis, TN'; await resolveTypedPlaces(); const new_route = state();
  const edited = scenario(); keepScenarioStop(edited); keepScenarioStop(null);
  $('destInput').value = 'Memphis, TN'; await resolveTypedPlaces(); const user_kept = state();
  out.scenario_stops = { same_route, new_route, user_kept };

  // ---- Notices ----
  const trip = { legs: [{}], destination_name: 'Seattle <b>', ran_empty: [{ energy: 'charge', at_km: 607.2, leg_driven_km: 607.2, leg_planned_km: 3300 }], elevation_substitute: 'flat' };
  renderNotices(routeNotices(trip));
  const shown_box = { html: $('noticeBox').innerHTML, hidden: __toggled.noticeBox };
  renderNotices(routeNotices({ legs: [{}], ran_empty: [], elevation_substitute: null }));
  const real = { plugged_in: true, stop_type: 'charge', source: 'afdc', made_up: false };
  const invented = { plugged_in: true, stop_type: 'charge', source: 'anchor', made_up: true };
  const motel = { plugged_in: false, refueled: false, stop_type: 'hotel', source: 'anchor', made_up: true };
  const withSearch = (station_search, stops, ran_empty = []) => routeNotices({ legs: [{}], destination_name: 'B', stops, ran_empty, station_search });
  out.station_notices = {
    all_real: withSearch({ live: true, complete: true }, [real, motel]),
    outage: withSearch({ live: true, complete: false }, [real, invented, invented]),
    one: withSearch({ live: true }, [invented, real]),
    none_known: withSearch({ live: true, complete: true, partial_list: true }, [invented, real]),
    off: withSearch({ live: false }, [invented]),
    gap: withSearch({ live: true, complete: true, no_charger_in_reach: true }, [real], trip.ran_empty),
    gap_in_europe: withSearch({ live: true, complete: true, no_charger_in_reach: true, partial_list: true }, [real], trip.ran_empty),
    labels: [real, invented, motel, { plugged_in: true, source: 'photon' }, { source: 'anchor' }].map(st => stopSourceText(st)),
    power: [
      { plugged_in: true, charger_kw: 350, charge_avg_kw: 131.8 }, { plugged_in: true, charger_kw: 7.2 }, { plugged_in: false, charger_kw: 350 },
    ].map(st => stopPowerText(st)),
    dated: stopSourceText(real, { list_dates: { afdc: '2026-12-17' } }),
    dated_in_europe: stopSourceText({ ...real, source: 'osm_eu' }, { list_dates: { afdc: '2026-12-17', osm_eu: '2026-12-20' } }),
    dated_registers: ['bnetza', 'irve', 'bfe'].map(source => stopSourceText({ ...real, source }, { list_dates: { [source]: '2026-12-08' } })),
  };
  out.notices = {
    trip: routeNotices(trip), shown_box, clean_hidden: __toggled.noticeBox, old_payload: routeNotices({ legs: [{}] }),
    fleet: fleetNotices({
      fleet: { n_drivers: 6, drivers: [{ ran_empty_trips: 3 }, { ran_empty_trips: 0 }, { ran_empty_trips: 2 }], summary: { total_ran_empty_trips: 5 }, elevation_fallback_used: true },
      fleet_map: { poi_source: 'synthetic', n_invented_places: 25, n_places: 25 },
    }),
    fleet_some: fleetNotices({ fleet: { n_drivers: 1, drivers: [{}] }, fleet_map: { poi_source: 'osm_photon', n_invented_places: 3, n_places: 25 } }),
    fleet_clean: fleetNotices({ fleet: demoBundle.sample_fleet.fleet, fleet_map: demoBundle.sample_fleet.fleet_map }),
    no_map: routeNotices({ legs: [{}], map_fallback: true }),
    ferry: routeNotices({ legs: [{}], summary: { ferry_km: 177.4, ferry_min: 425 } }),
    delays: [
      delaySentence({}), delaySentence({ traffic_delays: [] }),
      delaySentence({ traffic_delays: [{ kind: 'crash', at_km: 40, near: 'Gary', delay_min: 14.2 }] }),
      delaySentence({ traffic_delays: [
        { kind: 'breakdown', at_km: 10, near: null, delay_min: 7 }, { kind: 'roadworks', at_km: 120.7, near: null, delay_min: 9 },
        { kind: 'crash', at_km: 40, near: 'Gary', delay_min: 72 }, { kind: 'crash', at_km: 300, near: null, delay_min: 6 },
      ] }),
    ],
    fleet_no_map: fleetNotices({ fleet: { n_drivers: 1, drivers: [{}] }, map_fallback: true }),
  };

  // The range typed for an EV does not stay behind for the plug-in hybrid chosen after it
  unitSystem = 'imperial'; $('vehTypeSel').value = 'bev'; setEvRangeUi(280); syncEvRangeLimits();
  const as_ev = { shown: $('evRangeInput').value, max: $('evRangeInput').max };
  $('vehTypeSel').value = 'phev'; vehicleTypeChanged(); syncEvRangeLimits();
  out.type_change = { as_ev, shown: $('evRangeInput').value, miles: evRangeMiFromUi(), max: $('evRangeInput').max };
  $('vehTypeSel').value = 'bev'; syncEvRangeLimits();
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
  body: { appendChild() {}, removeChild() {} }, querySelectorAll: () => [],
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

"""Map-based synthetic drive cycle and multi-day commute generator."""

from drivecycle_gen.export import export_cycle_geo_json, export_cycle_mat, export_cycle_npz, export_schedule
from drivecycle_gen.kinematics import DRIVING_STYLES, TRAFFIC_PROFILES, synthesize_drive_cycle
from drivecycle_gen.map_view import build_map_viewer_html, extract_vector_basemap, write_map_viewer
from drivecycle_gen.models import (
    DriveCycle,
    DrivingStyle,
    GeoPoint,
    RegionSpec,
    Route,
    RouteSegment,
    ScheduleManifest,
    SoakEventRecord,
    TrafficProfile,
    TripEventRecord,
)
from drivecycle_gen.personas import PERSONAS, PersonaSpec, get_persona
from drivecycle_gen.regions import METRO_DETROIT_NORTH, REGIONS, get_region
from drivecycle_gen.routing import OSMnxRouteProvider, RouteProvider, ValhallaRouteProvider
from drivecycle_gen.scheduler import GeneratedSchedule, generate_schedule
from drivecycle_gen.weather import SEASON_PRESETS, DiurnalTemperatureModel, get_temperature_model

__all__ = [
    "DRIVING_STYLES",
    "METRO_DETROIT_NORTH",
    "PERSONAS",
    "REGIONS",
    "SEASON_PRESETS",
    "TRAFFIC_PROFILES",
    "DiurnalTemperatureModel",
    "DriveCycle",
    "DrivingStyle",
    "GeneratedSchedule",
    "GeoPoint",
    "OSMnxRouteProvider",
    "PersonaSpec",
    "RegionSpec",
    "Route",
    "RouteProvider",
    "RouteSegment",
    "ScheduleManifest",
    "SoakEventRecord",
    "TrafficProfile",
    "TripEventRecord",
    "ValhallaRouteProvider",
    "build_map_viewer_html",
    "export_cycle_geo_json",
    "export_cycle_mat",
    "export_cycle_npz",
    "export_schedule",
    "extract_vector_basemap",
    "generate_schedule",
    "get_persona",
    "get_region",
    "get_temperature_model",
    "synthesize_drive_cycle",
    "write_map_viewer",
]

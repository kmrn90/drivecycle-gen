"""Map-based synthetic drive cycle and multi-day commute generator."""

from drivecycle_gen.export import export_cycle_geo_json, export_cycle_mat, export_cycle_npz, export_schedule
from drivecycle_gen.kinematics import (
    DRIVING_STYLES,
    TRAFFIC_PROFILES,
    get_driving_style,
    sample_driver_style,
    synthesize_drive_cycle,
)
from drivecycle_gen.map_view import build_map_viewer_html, extract_vector_basemap, write_map_viewer
from drivecycle_gen.models import (
    BottleneckZone,
    DriveCycle,
    DrivingStyle,
    GeoPoint,
    RegionSpec,
    Route,
    RouteSegment,
    RoutingCostConfig,
    ScheduleManifest,
    SoakEventRecord,
    TrafficProfile,
    TripEventRecord,
)
from drivecycle_gen.personas import PERSONAS, PersonaSpec, get_persona
from drivecycle_gen.regions import COLORADO_I70_CORRIDOR, GREAT_LAKES_CORRIDOR, METRO_DETROIT_NORTH, REGIONS, get_region
from drivecycle_gen.routing import OSMnxRouteProvider, RouteProvider, ValhallaRouteProvider, decode_polyline6
from drivecycle_gen.scheduler import GeneratedFleet, GeneratedSchedule, generate_fleet, generate_road_trip, generate_schedule
from drivecycle_gen.traffic import (
    VirtualLeadVehicle,
    compute_route_congestion,
    idm_follow_accel,
    time_of_day_weights,
)
from drivecycle_gen.weather import (
    DENVER_MONTHLY_NORMALS_C,
    DETROIT_MONTHLY_NORMALS_C,
    SEASON_PRESETS,
    ClimatologyTemperatureModel,
    DiurnalTemperatureModel,
    OpenMeteoTemperatureProvider,
    get_temperature_model,
)

__all__ = [
    "COLORADO_I70_CORRIDOR",
    "DENVER_MONTHLY_NORMALS_C",
    "DETROIT_MONTHLY_NORMALS_C",
    "DRIVING_STYLES",
    "GREAT_LAKES_CORRIDOR",
    "METRO_DETROIT_NORTH",
    "PERSONAS",
    "REGIONS",
    "SEASON_PRESETS",
    "TRAFFIC_PROFILES",
    "BottleneckZone",
    "ClimatologyTemperatureModel",
    "DiurnalTemperatureModel",
    "DriveCycle",
    "DrivingStyle",
    "GeneratedFleet",
    "GeneratedSchedule",
    "GeoPoint",
    "OSMnxRouteProvider",
    "OpenMeteoTemperatureProvider",
    "PersonaSpec",
    "RegionSpec",
    "Route",
    "RouteProvider",
    "RouteSegment",
    "RoutingCostConfig",
    "ScheduleManifest",
    "SoakEventRecord",
    "TrafficProfile",
    "TripEventRecord",
    "ValhallaRouteProvider",
    "VirtualLeadVehicle",
    "build_map_viewer_html",
    "compute_route_congestion",
    "decode_polyline6",
    "export_cycle_geo_json",
    "export_cycle_mat",
    "export_cycle_npz",
    "export_schedule",
    "extract_vector_basemap",
    "generate_fleet",
    "generate_road_trip",
    "generate_schedule",
    "get_driving_style",
    "get_persona",
    "get_region",
    "get_temperature_model",
    "idm_follow_accel",
    "sample_driver_style",
    "synthesize_drive_cycle",
    "time_of_day_weights",
    "write_map_viewer",
]

"""Built-in real-world map regions and geographic anchor sets."""

from __future__ import annotations

from drivecycle_gen.models import BottleneckZone, GeoPoint, RegionSpec


METRO_DETROIT_NORTH = RegionSpec(
    name="metro_detroit_north",
    display_name="Metro Detroit -> Royal Oak -> Troy -> Auburn Hills",
    # Covers Downtown/Midtown Detroit north along Woodward & I-75 through Royal Oak,
    # Troy, Rochester Hills, and Auburn Hills (including I-75 / M-59 / I-696 corridors).
    north=42.712,
    south=42.320,
    east=-83.025,
    west=-83.335,
    default_season="detroit_spring",
    reference_elevation_m=195.0,
    bottlenecks=[
        BottleneckZone(
            id="downtown_detroit_approaches",
            name="Downtown / Midtown Detroit Approaches (I-75 / M-1)",
            lat=42.3480,
            lon=-83.0600,
            radius_m=2400.0,
            road_classes=["motorway", "motorway_link", "trunk", "primary"],
            am_severity=0.88,
            pm_severity=0.90,
            midday_severity=0.35,
            am_peak_bearing_deg=180.0,  # Southbound inbound heavy in AM, northbound outbound in PM
        ),
        BottleneckZone(
            id="i75_i696_interchange",
            name="I-75 & I-696 Interchange",
            lat=42.4820,
            lon=-83.1120,
            radius_m=1800.0,
            road_classes=["motorway", "motorway_link"],
            am_severity=0.86,
            pm_severity=0.92,
            midday_severity=0.30,
            am_peak_bearing_deg=180.0,
        ),
        BottleneckZone(
            id="woodward_royal_oak",
            name="Woodward Ave Corridor (Royal Oak / 11-12 Mile)",
            lat=42.4970,
            lon=-83.1550,
            radius_m=1500.0,
            road_classes=["trunk", "trunk_link", "primary", "secondary"],
            am_severity=0.68,
            pm_severity=0.80,
            midday_severity=0.38,
            am_peak_bearing_deg=145.0,  # Southeastbound toward Detroit in AM
        ),
        BottleneckZone(
            id="woodward_birmingham",
            name="Woodward Ave & Maple Rd (Birmingham)",
            lat=42.5467,
            lon=-83.2113,
            radius_m=1300.0,
            road_classes=["trunk", "trunk_link", "primary", "secondary"],
            am_severity=0.62,
            pm_severity=0.82,
            midday_severity=0.45,
            am_peak_bearing_deg=None,
        ),
        BottleneckZone(
            id="i75_big_beaver",
            name="I-75 & Big Beaver Rd (Troy)",
            lat=42.5620,
            lon=-83.1490,
            radius_m=1700.0,
            road_classes=["motorway", "motorway_link", "primary"],
            am_severity=0.80,
            pm_severity=0.88,
            midday_severity=0.30,
            am_peak_bearing_deg=None,
        ),
        BottleneckZone(
            id="i75_square_lake_m59",
            name="I-75 / Square Lake / M-59 Merge",
            lat=42.6180,
            lon=-83.2180,
            radius_m=2200.0,
            road_classes=["motorway", "motorway_link", "trunk"],
            am_severity=0.78,
            pm_severity=0.86,
            midday_severity=0.28,
            am_peak_bearing_deg=180.0,
        ),
        BottleneckZone(
            id="i75_university_auburn_hills",
            name="I-75 & University Dr (Auburn Hills)",
            lat=42.6710,
            lon=-83.2260,
            radius_m=1300.0,
            road_classes=["motorway", "motorway_link", "primary"],
            am_severity=0.72,
            pm_severity=0.80,
            midday_severity=0.22,
            am_peak_bearing_deg=0.0,  # Inbound to Auburn Hills offices in AM
        ),
    ],
    anchors={
        "downtown_detroit": GeoPoint(
            id="downtown_detroit",
            name="Downtown Detroit (Woodward & Campus Martius)",
            lat=42.3316,
            lon=-83.0466,
            location_type="work",
            charger_kw=7.2,
        ),
        "midtown_detroit": GeoPoint(
            id="midtown_detroit",
            name="Midtown Detroit (Warren & Woodward)",
            lat=42.3565,
            lon=-83.0660,
            location_type="home",
            charger_kw=0.0,
        ),
        "ferndale_home": GeoPoint(
            id="ferndale_home",
            name="Ferndale Residential (9 Mile & Pinecrest)",
            lat=42.4608,
            lon=-83.1440,
            location_type="home",
            charger_kw=7.2,
        ),
        "royal_oak_home": GeoPoint(
            id="royal_oak_home",
            name="Royal Oak Residential (12 Mile & Crooks)",
            lat=42.5048,
            lon=-83.1642,
            location_type="home",
            charger_kw=7.2,
        ),
        "royal_oak_errands": GeoPoint(
            id="royal_oak_errands",
            name="Royal Oak Downtown / Retail (Main & 11 Mile)",
            lat=42.4895,
            lon=-83.1446,
            location_type="errand",
            charger_kw=0.0,
        ),
        "birmingham_errands": GeoPoint(
            id="birmingham_errands",
            name="Birmingham Retail (Woodward & Maple)",
            lat=42.5467,
            lon=-83.2113,
            location_type="errand",
            charger_kw=0.0,
        ),
        "troy_office": GeoPoint(
            id="troy_office",
            name="Troy Corporate Corridor (Big Beaver & Crooks)",
            lat=42.5625,
            lon=-83.1645,
            location_type="work",
            charger_kw=7.2,
        ),
        "troy_somerset": GeoPoint(
            id="troy_somerset",
            name="Troy Shopping / Errands (Big Beaver & Coolidge)",
            lat=42.5618,
            lon=-83.1846,
            location_type="errand",
            charger_kw=0.0,
        ),
        "troy_home": GeoPoint(
            id="troy_home",
            name="Troy Residential (Wattles & Livernois)",
            lat=42.5920,
            lon=-83.1475,
            location_type="home",
            charger_kw=7.2,
        ),
        "auburn_hills_office": GeoPoint(
            id="auburn_hills_office",
            name="Auburn Hills Office District (University Dr & I-75)",
            lat=42.6685,
            lon=-83.2285,
            location_type="work",
            charger_kw=7.2,
        ),
        "rochester_hills_errands": GeoPoint(
            id="rochester_hills_errands",
            name="Rochester Hills (Walton & Adams)",
            lat=42.6775,
            lon=-83.2080,
            location_type="errand",
            charger_kw=0.0,
        ),
        "great_lakes_crossing": GeoPoint(
            id="great_lakes_crossing",
            name="Auburn Hills North / Great Lakes Crossing (I-75 & Baldwin)",
            lat=42.7005,
            lon=-83.3020,
            location_type="highway_dest",
            charger_kw=50.0,
        ),
    },
)


REGIONS: dict[str, RegionSpec] = {
    METRO_DETROIT_NORTH.name: METRO_DETROIT_NORTH,
}


def get_region(name: str) -> RegionSpec:
    if name not in REGIONS:
        available = ", ".join(sorted(REGIONS))
        raise KeyError(f"Unknown region {name!r}. Available regions: {available}")
    return REGIONS[name]

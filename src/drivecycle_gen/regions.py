"""Built-in real-world map regions and geographic anchor sets."""

from __future__ import annotations

from drivecycle_gen.models import GeoPoint, RegionSpec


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

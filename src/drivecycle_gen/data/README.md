# Bundled data

`scripts/build_station_lists.py` downloads the station lists again. Each of them carries the day its data was taken.

## `city_congestion.csv`

The Travel Time Index of 101 urban areas in 2024: how much longer a trip takes in the peak (6 to 10 am and 3 to 7 pm on weekdays) than in light traffic. It covers freeways and main streets together, and both directions.

Source: Table 1 of the 2025 Urban Mobility Report, Texas A&M Transportation Institute with INRIX, [report (PDF)](https://static.tti.tamu.edu/tti.tamu.edu/documents/mobility-report-2025.pdf). The positions are approximate city centres, added by hand.

## `fuel_stations.npz`

Fuel stations in the US, Canada and Mexico: position and name.

© OpenStreetMap contributors. This list is a database derived from [OpenStreetMap](https://www.openstreetmap.org/copyright) and is available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/), not under the MIT licence of the code. It was extracted with [QLever](https://qlever.dev/osm-planet).

## `fuel_stations_eu.npz`, `fast_chargers_eu.npz` and `level2_chargers_eu.npz`

Fuel stations, fast chargers and Level 2 (AC, Type 2) chargers in Europe, taken from OpenStreetMap as of 2026-12-20: about 181,000, 29,700 and 123,500. The area is the mainland up to 45° east with Turkey, Iceland and the islands (the Azores, Madeira and the Canary Islands too), and the strip of North Africa and the Middle East north of 34.5°.

© OpenStreetMap contributors, extracted with [QLever](https://qlever.dev/osm-planet). Like the list above, these three are available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/), not under the MIT licence of the code.

**What is in the charger lists.** Chargers open to the public that a car can use, one entry for each site. Private ones are left out, and so are those for bicycles, buses or lorries alone and those with nothing but a CHAdeMO or a household plug. A fast charger's plugs are CCS2, CHAdeMO and Tesla. "Tesla" is a Tesla site; one that other cars can use as well also has CCS2. A Level 2 charger counts as a place to stay when a hotel, guest house, hostel or campsite is within 75 m of it.

**Missing power and plugs.** Many entries in OpenStreetMap lack them:

| | Fast chargers | Level 2 chargers |
|---|---|---|
| Power given | 79% | 38% |
| Power taken from the network's other sites (their median, where at least ten give one) | 13% | - |
| Power assumed | 8%: 50 kW, or 150 kW at a Tesla site | 62%: 11 kW |
| Plug not given | 5%, listed as fast because of the power or because the network has fast chargers only | 45%, taken to fit every car |

Checked against the registers of the next section: where 50 kW was assumed, the registers have a median of 150 kW in central Germany and 50 kW in central France. A power taken from the network is more than 20% too high at about a fifth of the sites, and more than 20% too low at about a third.

**These charger lists alone are far from complete.** In Germany, France and Switzerland they have fewer than half of the fast-charging places in the official registers, so the lists of the next section are added there. The rest of Europe was not checked and is likely to have gaps as well. A trip can miss a charger that exists, and may be reported as out of reach of one when it is not. The page says so when that happens.

## `fast_chargers_de.npz`, `fast_chargers_fr.npz`, `fast_chargers_ch.npz` and the same three for `level2_chargers`

The chargers in the official registers of Germany, France and Switzerland. **They are not under the MIT licence of the code**, and each has its own terms:

| Files | Source and credit | Date | Licence |
|---|---|---|---|
| `…_de.npz` | [Bundesnetzagentur.de](https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/E-Mobilitaet/Ladesaeulenkarte/start.html), Ladesäulenregister | 2026-12-08 | [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `…_fr.npz` | [Base Nationale des Points de Recharge pour Véhicules Électriques en France (IRVE)](https://www.data.gouv.fr/datasets/beta-bases-nationales-des-points-de-recharge-pour-vehicules-electriques-en-france-irve), Point d'Accès National transport.data.gouv.fr | 2026-12-20 | [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/) |
| `…_ch.npz` | Swiss Federal Office of Energy, [Charging points for electric cars](https://opendata.swiss/dataset/ladestationen-fuer-elektroautos) | 2026-12-21 | [Open use, source must be given; **commercial use requires permission of the data owner**](https://opendata.swiss/terms-of-use#terms_by_ask) (ich-tanke-strom@bfe.admin.ch) |

For commercial use without that permission, delete the two `…_ch.npz` files. The package then uses OpenStreetMap alone in Switzerland.

**Changes made to the data.** Single charging points were put together into sites, and only position, operator, town, plugs, number of points, highest power and a mark for hotels were kept. A fast charger here has a CCS2 plug, a Level 2 one a Type 2 plug. Power is limited to 400 kW and 22 kW. It is missing for few (1% of the French fast sites, 3% of the French Level 2 ones, almost none elsewhere) and filled in as described above. Points for two-wheelers or lorries and points outside the country are left out. French points marked "Accès réservé" are kept: public car parks and motorway sites are among them, and OpenStreetMap has the fast ones of them more often (61%) than the others (41%).

**Two sources, each site once.** Every file holds the data of one source only. They are put together in memory when they are first used: a site of OpenStreetMap within 150 m (fast) or 100 m (Level 2) of one in a register is left out, except that a Tesla site only counts as the same as another Tesla site. If OpenStreetMap has a Level 2 charger at a hotel, the register's entry for it counts as one too.

**How complete they are**, from `scripts/check_charger_coverage.py` on 2026-12-21. A place is all the register's chargers within 100 m of each other; it is listed if there is a site within 200 m.

| | Places in the register | OpenStreetMap has | of those from 150 kW | Sites in OpenStreetMap | The register has | Estimate for both together |
|---|---|---|---|---|---|---|
| Germany, fast | 15,860 | 39% | 45% | 6,708 | 92% | 95% |
| France, fast | 12,478 | 31% | 38% | 4,195 | 87% | 91% |
| Switzerland, fast | 1,311 | 39% | 52% | 692 | 77% | 86% |
| Germany, Level 2 | 48,976 | 50% | | 29,244 | 83% | 92% |
| France, Level 2 | 33,195 | 44% | | 17,325 | 83% | 91% |
| Switzerland, Level 2 | 4,634 | 38% | | 2,632 | 65% | 78% |

With the registers added, all of their places are listed, which says nothing about what the registers lack. The last column is a rough estimate of that: it takes being in one source to have nothing to do with being in the other. Some of the sites that only OpenStreetMap has may be closed, which would make the lists more complete than it says.

The Swiss register changed its technology in late 2026 and some networks are not back in it yet, among them MOVE and TCS; Tesla's sites are not in it either. OpenStreetMap has part of them. That is why the page still warns of gaps in Switzerland, but not in Germany and France.

## `register_area.npz`

Outlines of the three countries, simplified to about 1 km. They tell where the charger lists are close to complete. © OpenStreetMap contributors, [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/), from [Nominatim](https://nominatim.org/).

## `fast_chargers.npz` and `level2_chargers.npz`

Public DC fast chargers and Level 2 chargers in the US and Canada: position, name, network, power, plugs and number of ports, and for Level 2 whether it is at a hotel, inn or campground (by the facility type the source gives, or else by the name). Where the source gives no power, 150 kW is assumed for Tesla fast chargers, 50 kW for other fast chargers and 7.2 kW for Level 2.

OpenStreetMap is not used for these two countries because it has far fewer: about 21,000 charging stations of all kinds in the two countries in December 2026, most without a power.

Source: [Alternative Fuel Stations](https://developer.nlr.gov/docs/transportation/alt-fuel-stations-v1/) database, credit to the U.S. Department of Energy (DOE)/NLR/ALLIANCE. The notice below applies to both files.

> Access to or use of any data or software made available on this server ("Data") shall
> impose the following obligations on the user, and use of the Data constitutes user's
> agreement to these terms. The user is granted the right, without any fee or cost,
> to use or copy the Data, provided that this entire notice appears in all copies of
> the Data. Further, the user agrees to credit the U.S. Department of Energy (DOE)/NLR/ALLIANCE
> in any publication that results from the use of the Data. The names DOE/NLR/ALLIANCE,
> however, may not be used in any advertising or publicity to endorse or promote any
> products or commercial entities unless specific written permission is obtained from
> DOE/NLR/ ALLIANCE. The user also understands that DOE/NLR/ALLIANCE are not obligated
> to provide the user with any support, consulting, training or assistance of any kind
> with regard to the use of the Data or to provide the user with any updates, revisions
> or new versions thereof. DOE, NLR, and ALLIANCE do not guarantee or endorse any results
> generated by use of the Data, and user is entirely responsible for the results and
> any reliance on the results or the Data in general.
>
> USER AGREES TO INDEMNIFY DOE/NLR/ALLIANCE AND ITS SUBSIDIARIES, AFFILIATES, OFFICERS,
> AGENTS, AND EMPLOYEES AGAINST ANY CLAIM OR DEMAND, INCLUDING REASONABLE ATTORNEYS'
> FEES, RELATED TO USER’S USE OF THE DATA. THE DATA ARE PROVIDED BY DOE/NLR/ALLIANCE
> "AS IS," AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING BUT NOT LIMITED TO THE IMPLIED
> WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
> IN NO EVENT SHALL DOE/NLR/ALLIANCE BE LIABLE FOR ANY SPECIAL, INDIRECT OR CONSEQUENTIAL
> DAMAGES OR ANY DAMAGES WHATSOEVER, INCLUDING BUT NOT LIMITED TO CLAIMS ASSOCIATED
> WITH THE LOSS OF DATA OR PROFITS, THAT MAY RESULT FROM AN ACTION IN CONTRACT, NEGLIGENCE
> OR OTHER TORTIOUS CLAIM THAT ARISES OUT OF OR IN CONNECTION WITH THE ACCESS, USE OR
> PERFORMANCE OF THE DATA.

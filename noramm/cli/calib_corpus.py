"""
Self-Contained Generic Built-In Calibration Corpus for Zero-Manual-Tuning Compilation.

Covers 12 diverse technical, scientific, historical, and programming domains (botany,
orbital mechanics, metallurgy, cartography, acoustics, civil engineering, typography,
oceanography, lexer/parser code, SQL window analytics, signal processing, marine ecology).
Designed to provide clean, broad activation statistics for Mean-Folding (P4B), dynamic-skip
calibration, and 2-fold CV MCKP mixed-precision selection with ZERO overlap with benchmark
evaluation sets or generation prompts.
"""

from __future__ import annotations

from typing import Any

BUILTIN_CALIB_TEXTS: tuple[dict[str, str], ...] = (
    {
        "id": "botany_stomata",
        "text": (
            "Vascular plants regulate gas exchange through microscopic epidermal pores called stomata, "
            "each flanked by a pair of specialized guard cells. When sunlight triggers proton pumps in "
            "the guard cell plasma membrane, potassium ions accumulate inside the vacuole, lowering water "
            "potential and driving osmotic turgor pressure that bows the cells outward to open the pore. "
            "During drought stress, abscisic acid synthesized in the roots signals chloride and potassium "
            "efflux, causing the guard cells to lose turgor and close before excessive transpiration wilts "
            "the mesophyll tissue. Balancing carbon dioxide uptake against evaporative water loss remains "
            "a central evolutionary constraint across arid and temperate biomes."
        ),
    },
    {
        "id": "astronomy_kepler",
        "text": (
            "In celestial mechanics, a spacecraft transferring between two coplanar circular orbits around "
            "a central body often follows a Hohmann transfer ellipse tangent to both the departure and "
            "arrival radii. The maneuver requires two impulsive velocity changes aligned with the orbital "
            "velocity vector: the first burn at periapsis raises the apoapsis to the outer orbit, and the "
            "second burn at apoapsis circularizes the trajectory. Because orbital speed decreases inversely "
            "with the square root of the semi-major axis, bi-elliptic transfers can consume less total "
            "delta-v than a direct Hohmann transfer whenever the ratio of final to initial radius exceeds "
            "eleven point nine four."
        ),
    },
    {
        "id": "metallurgy_steel",
        "text": (
            "Heat treatment governs the microstructure and mechanical toughness of carbon steel alloys. "
            "Heating hypo-eutectoid steel above its upper critical temperature dissolves ferrite and "
            "cementite into a uniform face-centered cubic austenite phase. Rapid water or oil quenching "
            "suppresses carbon diffusion, trapping interstitial atoms in a strained body-centered tetragonal "
            "martensite lattice that exhibits extreme hardness but pronounced brittleness. Subsequent "
            "tempering at intermediate temperatures precipitates fine carbide dispersions, relieving internal "
            "residual stresses and trading a modest fraction of peak hardness for substantial impact toughness."
        ),
    },
    {
        "id": "cartography_proj",
        "text": (
            "Mapping the curved ellipsoid of the Earth onto a flat sheet inevitably distorts at least one "
            "metric property among area, shape, distance, or bearing. Conformal projections such as the "
            "Transverse Mercator preserve local angles and small-scale shapes, making them standard for "
            "topographic quadrangle sheets and maritime navigation charts. Equal-area projections such as "
            "Albers conic preserve regional surface proportions at the expense of angular skew near the "
            "edges of the graticule. Modern geographic information systems store coordinates in geodetic "
            "datum frames and reproject geometries dynamically to match each analytical measurement."
        ),
    },
    {
        "id": "acoustics_waveguide",
        "text": (
            "Sound propagation inside a rigid rectangular duct decomposes into discrete transverse modes "
            "determined by the boundary condition that normal particle velocity vanishes along each wall. "
            "Below the lowest nonzero cutoff frequency, only the fundamental plane wave travels freely "
            "without exponential attenuation, while higher-order modes decay as evanescent near-fields. "
            "Acoustic liners perforated with Helmholtz resonator cavities add controlled complex impedance "
            "at targeted tonal frequencies, dissipating viscous shear energy inside the narrow neck orifices "
            "and reducing narrowband fan noise in ventilation ducts and turbofan nacelles."
        ),
    },
    {
        "id": "civil_suspension",
        "text": (
            "Long-span suspension bridges carry roadway deck loads upward through vertical steel hanger "
            "ropes into parabolic main cables draped over tall compression towers and anchored into massive "
            "gravity abutments or solid bedrock. Under uniform dead load per horizontal unit length, the "
            "main cable follows a quadratic parabola whose horizontal tension component remains constant "
            "from tower to tower. Aerodynamic deck cross-sections with streamlined box girders and vented "
            "fairings suppress vortex-induced oscillation and torsional flutter across extreme crosswind "
            "velocities, maintaining serviceability over spans exceeding two kilometers."
        ),
    },
    {
        "id": "code_lexer_parser",
        "text": (
            "def tokenize_expr(source: str) -> list[tuple[str, str]]:\n"
            "    tokens = []\n"
            "    i = 0\n"
            "    n = len(source)\n"
            "    while i < n:\n"
            "        ch = source[i]\n"
            "        if ch.isspace():\n"
            "            i += 1\n"
            "            continue\n"
            "        if ch.isdigit():\n"
            "            j = i\n"
            "            while j < n and (source[j].isdigit() or source[j] == '.'):\n"
            "                j += 1\n"
            "            tokens.append(('NUM', source[i:j]))\n"
            "            i = j\n"
            "        elif ch.isalpha() or ch == '_':\n"
            "            j = i\n"
            "            while j < n and (source[j].isalnum() or source[j] == '_'):\n"
            "                j += 1\n"
            "            tokens.append(('IDENT', source[i:j]))\n"
            "            i = j\n"
            "        else:\n"
            "            tokens.append(('OP', ch))\n"
            "            i += 1\n"
            "    return tokens\n"
        ),
    },
    {
        "id": "sql_window_analytics",
        "text": (
            "WITH daily_telemetry AS (\n"
            "    SELECT station_id, obs_date, AVG(wind_mps) AS mean_wind, MAX(gust_mps) AS peak_gust\n"
            "    FROM weather_readings\n"
            "    WHERE quality_flag = 'VALID'\n"
            "    GROUP BY station_id, obs_date\n"
            ")\n"
            "SELECT station_id, obs_date, mean_wind,\n"
            "       AVG(mean_wind) OVER (\n"
            "           PARTITION BY station_id ORDER BY obs_date\n"
            "           ROWS BETWEEN 6 PRECEDING AND CURRENT ROW\n"
            "       ) AS rolling_7d_wind,\n"
            "       DENSE_RANK() OVER (PARTITION BY obs_date ORDER BY peak_gust DESC) AS gust_rank\n"
            "FROM daily_telemetry\n"
            "ORDER BY obs_date DESC, gust_rank ASC;\n"
        ),
    },
    {
        "id": "oceanography_currents",
        "text": (
            "Global thermohaline circulation links surface wind-driven gyres with abyssal water masses "
            "formed at high latitudes. As warm saline currents travel poleward in the North Atlantic, "
            "radiative cooling and brine rejection during sea-ice formation increase surface density until "
            "convective plumes sink several thousand meters to form North Atlantic Deep Water. This dense "
            "layer flows southward along western continental slopes, mixes gradually into the Antarctic "
            "Circumpolar Current, and eventually upwells across the Indian and Pacific basins over "
            "centuries, transporting heat and dissolved inorganic carbon across hemispheres."
        ),
    },
    {
        "id": "dsp_fir_filter",
        "text": (
            "Finite impulse response digital filters compute each output sample as a weighted moving dot "
            "product of the most recent input samples and fixed tap coefficients. Whenever the impulse "
            "response is symmetric around its midpoint, the filter guarantees exact linear phase response "
            "across the entire Nyquist band, preventing waveform dispersion in communications receivers "
            "and biomedical electrocardiogram processing. Designing taps with the Parks-McClellan equiripple "
            "algorithm minimizes the worst-case weighted Chebyshev deviation in both passband and stopband "
            "for a given filter order."
        ),
    },
    {
        "id": "typography_linewrap",
        "text": (
            "High-quality paragraph justification evaluates line breaks across an entire paragraph rather "
            "than committing greedily at the end of each individual line. In the Knuth-Plass dynamic "
            "programming model, each box represents an indivisible glyph cluster, glue represents stretchable "
            "or shrinkable whitespace, and penalties encode hyphenation or forced break costs. Minimizing "
            "the sum of squared badness across all lines eliminates unsightly rivers of white space and "
            "balances optical gray density from top to bottom of the printed column."
        ),
    },
    {
        "id": "marine_coral_symbiosis",
        "text": (
            "Reef-building scleractinian corals thrive in nutrient-poor tropical waters through an obligate "
            "endosymbiosis with photosynthetic dinoflagellates housed within gastrodermal cells. The algal "
            "symbionts translocate glycerol, glucose, and amino acids to the coral host, supplying the "
            "majority of the metabolic energy needed to precipitate aragonite calcium carbonate skeletons. "
            "Prolonged thermal anomalies disrupt photosystem electron transport, generating reactive oxygen "
            "species that force the coral to expel its symbionts in a stress response known as bleaching."
        ),
    },
)


def get_calibration_token_batches(
    tokenizer: Any,
    *,
    max_tokens_per_text: int = 128,
    bos_token_id: int | None = None,
    n_folds: int = 2,
) -> tuple[list[list[int]], list[list[list[int]]]]:
    """
    Tokenize BUILTIN_CALIB_TEXTS deterministically into:
      - all_seqs: list of token-ID lists (each length <= max_tokens_per_text)
      - folds   : list of `n_folds` disjoint subsets for zero-leakage CV MCKP
    """
    all_seqs: list[list[int]] = []
    for entry in BUILTIN_CALIB_TEXTS:
        ids = tokenizer.encode(entry["text"], add_special_tokens=False)
        if bos_token_id is not None and (not ids or ids[0] != bos_token_id):
            ids = [int(bos_token_id)] + [int(t) for t in ids]
        else:
            ids = [int(t) for t in ids]
        ids = ids[: max(2, int(max_tokens_per_text))]
        if len(ids) >= 2:
            all_seqs.append(ids)

    nf = max(1, int(n_folds))
    folds: list[list[list[int]]] = [[] for _ in range(nf)]
    for i, seq in enumerate(all_seqs):
        folds[i % nf].append(seq)
    return all_seqs, folds

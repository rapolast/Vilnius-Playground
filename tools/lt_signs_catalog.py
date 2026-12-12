"""lt_signs_catalog.py: the Vilnius KET sign catalogue (Pass 3): which Mapillary detections become which Lithuanian sign,
from which Wikimedia drawing (or a generated plate), with which plate shape, physical size and atlas band.

Shared by tools/lt_signs_atlas.py (the 4096 x 4096 PBR atlas), tools/build_lt_signs.py (the plate / mount meshes),
server/vilniussigns.py (placement) and scripts/qc_lt_signs.py. Written out as data/lithuania/city/ket_map.json.

Codes follow the Lithuanian road traffic rules (KET, priedas 2: 1xx warning, 2xx priority, 3xx prohibitory,
4xx mandatory, 5xx information, 6xx service / direction, 7xx facilities, 8xx additional plates).
"""

# physical sizes (m), Vilnius street size group (KET standard group II, as on city streets)
TRI_W, CIRCLE_D, OCT_W, DIAMOND_W, SQ_W, SUB_W, BOARD_W, PLAQUE_W = 0.90, 0.60, 0.70, 0.70, 0.60, 0.60, 1.60, 0.70

# key: dict(src=<svg file in ket_svg/> or None (generated), gen=<generator id + args>, code, shape, w (m), band,
#           mly=[Mapillary values], role)
#   shape: tri | tri_inv | circle | oct | diamond | rect      band: sq | sub | board | plaque
SIGNS = {}


def _add(key, code, shape, w, band="sq", src=None, gen=None, mly=(), role="sign"):
    SIGNS[key] = dict(code=code, shape=shape, w=w, band=band, src=src, gen=gen, mly=list(mly), role=role)


def _svg(code):
    return "%s__LT_road_sign_%s.svg" % (code, code)


def _svgl(code):
    return "%s__Lithuania_road_sign_%s.svg" % (code, code)


# ---- warning (triangles)
for code, mly in (("101", ["warning--railroad-crossing-with-barriers--g1"]),
                  ("102", ["warning--railroad-crossing-without-barriers--g1",
                           "warning--railroad-crossing-without-barriers--g3"]),
                  ("106", ["warning--roadworks--g1", "warning--roadworks--g2", "warning--roadworks--g3"]),
                  ("110", ["warning--junction-with-a-side-road-perpendicular-right--g1"]),
                  ("111", ["warning--roundabout--g1"]),
                  ("112", ["warning--traffic-signals--g1", "warning--traffic-signals--g3"]),
                  ("113", ["warning--curve-right--g1"]),
                  ("114", ["warning--curve-left--g1"]),
                  ("119", ["warning--slippery-road-surface--g1", "warning--icy-road--g1"]),
                  ("120", ["warning--uneven-road--g1", "warning--uneven-roads-ahead--g1"]),
                  ("123", ["warning--road-narrows--g1"]),
                  ("124", ["warning--road-narrows-right--g1"]),
                  ("125", ["warning--road-narrows-left--g1"]),
                  ("126", ["warning--two-way-traffic--g1"]),
                  ("127", ["warning--pedestrians-crossing--g1", "warning--pedestrians-crossing--g4"]),
                  ("129", ["warning--bicycles-crossing--g1", "warning--bicycles-crossing--g4"]),
                  ("131", ["warning--wild-animals--g1"]),
                  ("137", ["warning--other-danger--g1"]),
                  ("151", ["warning--road-bump--g1", "warning--road-bump--g2"])):
    _add("k" + code, code, "tri", TRI_W, src=_svg(code), mly=mly)
_add("k105a", "105a", "rect", SQ_W + 0.1, src=_svg("105a"), mly=["warning--children--g1", "warning--children--g2"])
# fluorescent yellow-green backings (Vilnius): composites of the triangle on a square backing
for code, mly in (("127", ["warning--pedestrians-crossing--g5"]), ("129", []), ("113", [])):
    _add("k%sf" % code, code + "f", "rect", TRI_W + 0.1, gen=("fluoro", _svg(code)), mly=mly)

# ---- priority
_add("k201", "201", "diamond", DIAMOND_W, src=_svg("201"), mly=["regulatory--priority-road--g1",
                                                                 "regulatory--priority-road--g4"])
_add("k202", "202", "diamond", DIAMOND_W, src=_svg("202"), mly=["regulatory--end-of-priority-road--g1"])
_add("k203", "203", "tri_inv", TRI_W, src=_svg("203"), mly=["regulatory--yield--g1"])
_add("k204", "204", "oct", OCT_W, src=_svg("204"), mly=["regulatory--stop--g1"])
_add("k205", "205", "circle", CIRCLE_D, src=_svg("205"), mly=["regulatory--give-way-to-oncoming-traffic--g1",
                                                               "regulatory--give-way-to-oncoming-traffic--g2"])
_add("k206", "206", "rect", SQ_W, src=_svg("206"), mly=["regulatory--priority-over-oncoming-vehicles--g1",
                                                         "regulatory--priority-over-oncoming-vehicles--g2"])

# ---- prohibitory (circles)
for code, mly in (("301", ["regulatory--no-entry--g1"]),
                  ("302", ["regulatory--road-closed-to-vehicles--g1", "regulatory--road-closed--g1"]),
                  ("303", ["regulatory--no-motor-vehicles-except-motorcycles--g1",
                           "regulatory--no-motor-vehicles--g4"]),
                  ("304", ["regulatory--no-heavy-goods-vehicles--g1", "regulatory--no-heavy-goods-vehicles--g2"]),
                  ("309", ["regulatory--no-bicycles--g1"]),
                  ("310", ["regulatory--no-pedestrians--g1"]),
                  ("314", ["regulatory--weight-limit--g1"]),
                  ("316", ["regulatory--height-limit--g1"]),
                  ("322", ["regulatory--no-right-turn--g1"]),
                  ("323", ["regulatory--no-left-turn--g1"]),
                  ("324", ["regulatory--no-u-turn--g1"]),
                  ("325", ["regulatory--no-overtaking--g1", "regulatory--no-overtaking--g2"]),
                  ("332", ["regulatory--no-stopping--g1", "regulatory--no-stopping--g2"]),
                  ("333", ["regulatory--no-parking--g1", "regulatory--no-parking--g2"]),
                  ("336", ["regulatory--end-of-prohibition--g1"])):
    _add("k" + code, code, "circle", CIRCLE_D, src=_svg(code), mly=mly)
_add("k330", "330", "circle", CIRCLE_D, src="330-50__LT_road_sign_330-50.svg",
     mly=["regulatory--end-of-maximum-speed-limit--g1"])
for kmh in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 130):
    _add("k329_%d" % kmh, "329", "circle", CIRCLE_D, gen=("speed", kmh),
         mly=["regulatory--maximum-speed-limit-%d--g1" % kmh])

# ---- mandatory (blue circles)
for code, mly in (("401", ["regulatory--go-straight--g1"]),
                  ("402", ["regulatory--turn-right-ahead--g1", "regulatory--turn-right--g1"]),
                  ("403", ["regulatory--turn-left-ahead--g1", "regulatory--turn-left--g1"]),
                  ("404", ["regulatory--go-straight-or-turn-right--g1"]),
                  ("405", ["regulatory--go-straight-or-turn-left--g1"]),
                  ("406", ["regulatory--turn-left-or-right--g1"]),
                  ("407", ["regulatory--keep-right--g1", "regulatory--keep-right--g4"]),
                  ("408", ["regulatory--keep-left--g1"]),
                  ("409", ["regulatory--pass-on-either-side--g1", "regulatory--pass-on-either-side--g2"]),
                  ("410a", ["regulatory--roundabout--g1"]),
                  ("411", ["regulatory--bicycles-only--g1"]),
                  ("412", ["regulatory--pedestrians-only--g1"]),
                  ("413", ["regulatory--shared-path-pedestrians-and-bicycles--g1"]),
                  ("413a", ["regulatory--dual-path-bicycles-and-pedestrians--g1"]),
                  ("413b", ["regulatory--dual-path-pedestrians-and-bicycles--g1"])):
    _add("k" + code, code, "circle", CIRCLE_D, src=_svg(code), mly=mly)

# ---- information (rectangles)
for code, mly, w, band in (
        ("503", ["regulatory--one-way-straight--g1"], SQ_W, "sq"),
        ("505", ["regulatory--one-way-right--g1", "regulatory--one-way-right--g2"], 0.90, "sub"),
        ("506", ["regulatory--one-way-left--g1", "regulatory--one-way-left--g2"], 0.90, "sub"),
        ("507", [], 1.00, "sub"),
        ("508", ["regulatory--go-straight--g3"], 0.90, "sq"),
        ("511", ["information--go-straight-or-right--g1"], SQ_W, "sq"),
        ("512", ["information--go-straight-or-left--g1"], SQ_W, "sq"),
        ("515", ["information--traffic-merges-left--g1"], SQ_W, "sq"),
        ("516", ["information--traffic-merges-right--g1"], SQ_W, "sq"),
        ("527", ["regulatory--u-turn--g1"], SQ_W, "sq"),
        ("528", ["information--parking--g1", "information--parking--g5", "information--parking--g2"], SQ_W, "sq"),
        ("529", [], SQ_W, "sq"),
        ("533", [], SQ_W, "sq"),
        ("533a", ["information--pedestrians-crossing--g1", "information--pedestrians-crossing--g2"], SQ_W + 0.1, "sq"),
        ("534", [], SQ_W, "sq"),
        ("534a", [], SQ_W + 0.1, "sq"),
        ("542", [], SQ_W, "sq"),
        ("544", ["regulatory--end-of-parking-zone--g1"], SQ_W, "sq"),
        ("545", ["regulatory--end-of-speed-limit-zone--g1", "regulatory--end-of-speed-limit-zone--g2"], SQ_W, "sq"),
        ("548", ["information--bus-stop--g1"], SQ_W, "sq"),
        ("552", ["information--living-street--g1"], 0.90, "sub"),
        ("553", ["information--end-of-living-street--g1"], 0.90, "sub"),
        ("611", ["information--dead-end--g1", "information--dead-end-except-bicycles--g1"], SQ_W, "sq")):
    _add("k" + code, code, "rect", w, band=band, src=_svg(code), mly=mly)
# motorway / expressway (KET 501/502 automagistralė, 555 automobilių kelias)
_add("k501", "501", "rect", 0.90, src=_svg("501"), mly=["information--motorway--g1"])
_add("k502", "502", "rect", 0.90, src=_svg("502"), mly=["information--end-of-motorway--g1"])
_add("k555", "555", "rect", 0.90, src=_svg("555"), mly=["information--limited-access-road--g1"])
_add("k146", "146", "rect", 1.00, band="sub", src=_svg("146"), mly=["complementary--chevron-right--g5",
                                                                     "complementary--chevron-right--g1"])
_add("k147", "147", "rect", 1.00, band="sub", src=_svg("147"), mly=["complementary--chevron-left--g5",
                                                                     "complementary--chevron-left--g1"])
_add("k541z30", "542", "rect", SQ_W, gen=("zone", 30, False), mly=["regulatory--maximum-speed-limit-zone-30--g1"])
_add("k545z30", "545", "rect", SQ_W, gen=("zone", 30, True), mly=[])

# ---- additional plates (8xx), the sub-plate band
for code, mly in (("816", ["complementary--trucks--g1"]),
                  ("846", ["complementary--disabled-persons--g1"]),
                  ("848", []),
                  ("853", ["complementary--except-bicycles--g1", "complementary--except-bicycles--g2"]),
                  ("840", []),
                  ("840a", [])):
    _add("k" + code, code, "rect", SUB_W, band="sub", src=_svgl(code), mly=mly, role="sub")
_add("kd50", "801", "rect", SUB_W, band="sub", gen=("text_plate", "50 m"), mly=[], role="sub")
_add("kd100", "801", "rect", SUB_W, band="sub", gen=("text_plate", "100 m"),
     mly=["complementary--distance--g1", "complementary--distance--g2", "complementary--distance--g3"], role="sub")
_add("kd200", "801", "rect", SUB_W, band="sub", gen=("text_plate", "200 m"), mly=[], role="sub")
_add("klr", "813", "rect", SUB_W, band="sub", gen=("arrows_lr",),
     mly=["complementary--both-directions--g1", "complementary--both-directions--g2",
          "complementary--two-way-traffic--g4"], role="sub")
_add("kbus", "8xx", "rect", SUB_W, band="sub", gen=("text_plate", "AUTOBUSAMS"), mly=["complementary--buses--g1"],
     role="sub")
# JUDU paid parking (Vilnius): days / hours with the zone's colour band, under P 528
for zone, rgb in (("raudona", (200, 30, 40)), ("geltona", (240, 196, 0)), ("zalia", (30, 140, 70)),
                  ("melyna", (24, 80, 170))):
    _add("kjudu_" + zone, "8xx", "rect", SUB_W, band="sub", gen=("judu", rgb, "I–VI 8–20"), role="judu")
# traffic-light green right-turn arrow plate
_add("kgreen_arrow", "8xx", "rect", 0.35, gen=("green_arrow",), mly=[], role="signal_plate")

# ---- boards (fixed wording) and street-name plaques
BOARDS = {"kb_a1": ("blue", "A1  KAUNAS", "right"), "kb_apylanka": ("yellow", "APYLANKA", "right"),
          "kb_portal_a1": ("green", "A1  KAUNAS  KLAIP\u0116DA", "down"),
          "kb_portal_vakarinis": ("blue", "VAKARINIS APLINKKELIS", "down")}
for k, (col, text, arrow) in BOARDS.items():
    _add(k, "6xx", "rect", 3.6 if "portal" in k else BOARD_W, band="board", gen=("board", col, text, arrow), role="board")
PLAQUE_BLUE = (13, 59, 122)                  # Vilnius street-name plaques, #0D3B7A
PLAQUES = ["Justini\u0161ki\u0173 g.", "Gedimino pr.", "Konstitucijos pr.", "Ukmerg\u0117s g.", "Laisv\u0117s pr.",
           "Pilies g.", "Vilniaus g.", "Did\u017eioji g."]
for i, name in enumerate(PLAQUES):
    _add("kp%d" % i, "616", "rect", PLAQUE_W, band="plaque", gen=("plaque", name, "blue"), role="plaque")
# Old Town enamel plaques (framed, two-line: street name over the district), in the board band
for i, (name, sub) in enumerate((("Pilies g.", "SENAMIESTIS"), ("Did\u017eioji g.", "SENAMIESTIS"))):
    _add("kpe%d" % i, "616", "rect", 0.70, band="board", gen=("enamel", name, sub), role="plaque")

# ---- fingerpost arrow blades (pointed, two-faced: the same face on both sides, as Vilnius fingerposts)
#   colour: brown (heritage / monument), blue (city arterial wayfinding), anthracite (pedestrian wayfinding)
BLADE_W, BLADE_H, BLADE_TIP, BLADE_END, BLADE_T = 1.00, 0.22, 0.12, 0.025, 0.02
BLADES = {
    "kw_pilis": ("brown", "GEDIMINO PILIS", "castle"), "kw_katedra": ("brown", "KATEDRA", "temple"),
    "kw_uzupis": ("brown", "U\u017dUPIS", "monument"), "kw_ausros": ("brown", "AU\u0160ROS VARTAI", "gate"),
    "kw_rotuse": ("brown", "ROTU\u0160\u0116", "townhall"), "kw_valdovu": ("brown", "VALDOV\u0172 R\u016aMAI", "palace"),
    "kw_bernardinu": ("brown", "BERNARDIN\u0172 SODAS", "tree"), "kw_onos": ("brown", "\u0160V. ONOS BA\u017dNY\u010cIA", "church"),
    "kw_kryziai": ("brown", "TRYS KRY\u017dIAI", "crosses"), "kw_mo": ("brown", "MO MUZIEJUS", "museum"),
    "kw_centras": ("anthracite", "CENTRAS", "walk"), "kw_senamiestis": ("anthracite", "SENAMIESTIS", "walk"),
    "kw_stotis": ("blue", "STOTIS", "train"), "kw_krantine": ("anthracite", "NERIES KRANTIN\u0116", "waves"),
    "kw_gedimino": ("anthracite", "GEDIMINO PR.", "walk"), "kw_oro_uostas": ("blue", "ORO UOSTAS", "plane"),
}
for k, (col, text, icon) in BLADES.items():
    _add(k, "fingerpost", "blade", BLADE_W, band="blade", gen=("blade", col, text, icon), role="blade")
BLADE_COLOURS = {"brown": (120, 70, 40), "blue": (0, 92, 185), "anthracite": (46, 50, 54)}

# Mapillary values that stay with other systems or are not modelled (logged, not placed as KET plates)
SKIP = {"information--general-directions--g1": "dirsigns (OSM destination boards)",
        "information--lodging--g1": "service sign, not modelled",
        "warning--electricity--g1": "not a KET sign",
        "regulatory--texts-one-line--g1": "free text, not modelled",
        "complementary--texts-two-lines--g1": "free text, not modelled",
        "information--bicycles-crossing--g1": "not modelled",
        "information--stairs--g1": "not modelled",
        "information--highway-interchange--g1": "highwaysigns",
        "information--vehicles-on-rails--g1": "not modelled",
        "complementary--soft-shoulder--g1": "not modelled"}

BACKS = ("back_clean", "back_clamp", "back_grime")          # galvanised back faces
FLUORO = ("fluoro_a", "fluoro_b", "fluoro_c")               # yellow-green backing frames
SWATCHES = ("post_galv", "post_black", "board_back", "clamp_steel")
TIPS = ("tip_brown", "tip_blue", "tip_anthracite")          # blade tips + flat ends, per blade colour
# finishes matched to the street furniture kit (tools/lt_props_trim.py SWATCHES): rgb, roughness, metallic
FINISH = {"galv": ((152, 157, 160), 0.42, 0.85), "black9004": ((30, 31, 33), 0.55, 0.25),
          "steel_dark": ((72, 76, 80), 0.5, 0.6)}


def mly_lookup():
    out = {}
    for k, s in SIGNS.items():
        for v in s["mly"]:
            out.setdefault(v, k)
    return out

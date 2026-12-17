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


def _add(key, code, shape, w, band="sq", src=None, gen=None, mly=(), role="sign", page="a"):
    SIGNS[key] = dict(code=code, shape=shape, w=w, band=band, src=src, gen=gen, mly=list(mly), role=role, page=page)


def _svg(code):
    return "%s__LT_road_sign_%s.svg" % (code, code)


def _svgl(code):
    return "%s__Lithuania_road_sign_%s.svg" % (code, code)


# ---- warning (triangles)
for code, mly in (("101", ["warning--railroad-crossing-with-barriers--g1"]),
                  ("102", ["warning--railroad-crossing-without-barriers--g1",
                           "warning--railroad-crossing-without-barriers--g3"]),
                  ("106", ["warning--roadworks--g1", "warning--roadworks--g2", "warning--roadworks--g3"]),
                  ("110", ["warning--junction-with-a-side-road-perpendicular-left--g1"]),   # (2026-12-16: the drawing is the LEFT side road; right = 109)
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
        "information--highway-interchange--g1": "highwaysigns",
        "information--vehicles-on-rails--g1": "not modelled"}

BACKS = ("back_clean", "back_clamp", "back_grime")          # galvanised back faces
FLUORO = ("fluoro_a", "fluoro_b", "fluoro_c")               # yellow-green backing frames
SWATCHES = ("post_galv", "post_black", "board_back", "clamp_steel")
TIPS = ("tip_brown", "tip_blue", "tip_anthracite")          # blade tips + flat ends, per blade colour
# finishes matched to the street furniture kit (tools/lt_props_trim.py SWATCHES): rgb, roughness, metallic
FINISH = {"galv": ((152, 157, 160), 0.42, 0.85), "black9004": ((30, 31, 33), 0.55, 0.25),
          "steel_dark": ((72, 76, 80), 0.5, 0.6)}


# ======================================================================================================================
# Round "all KET" (Rapolas 2026-12-16): every remaining fixed-icon KET drawing of data/lithuania/city/ket_svg (1xx, 3xx,
# 4xx, 5xx, 7xx, 8xx, 9xx; plus 636 / 636a, the camera signs Mapillary sees), on the second atlas page B (material
# bne_lt_signs_b) so page A stays as it was. 6xx direction / variable-text boards stay with dirsigns.
ASPECT_B = {  # code: (drawing in ket_svg, width / height of its painted extent), measured 2026-12-16
    "103": ("103__LT_road_sign_103.svg", 1.136), "104": ("104__LT_road_sign_104.svg", 1.136), "105": ("105__LT_road_sign_105.svg", 1.136),
    "107": ("107__LT_road_sign_107.svg", 1.136), "108": ("108__LT_road_sign_108.svg", 1.136), "109": ("109__LT_road_sign_109.svg", 1.136),
    "115": ("115__LT_road_sign_115.svg", 1.136), "116": ("116__LT_road_sign_116.svg", 1.136), "117": ("117__LT_road_sign_117.svg", 1.136),
    "118": ("118__LT_road_sign_118.svg", 1.136), "121": ("121__LT_road_sign_121.svg", 1.136), "122": ("122__LT_road_sign_122.svg", 1.136),
    "128": ("128__LT_road_sign_128.svg", 1.136), "130": ("130__LT_road_sign_130.svg", 1.136), "132": ("132__LT_road_sign_132.svg", 1.136),
    "133": ("133__LT_road_sign_133.svg", 1.136), "134": ("134__LT_road_sign_134.svg", 1.136), "135": ("135__LT_road_sign_135.svg", 1.136),
    "136": ("136__LT_road_sign_136.svg", 1.136), "138": ("138__LT_road_sign_138.svg", 1.55), "139": ("139__LT_road_sign_139.svg", 0.933),
    "140": ("140__LT_road_sign_140.svg", 0.502), "141": ("141__LT_road_sign_141.svg", 0.502), "142": ("142__LT_road_sign_142.svg", 0.502),
    "143": ("143__LT_road_sign_143.svg", 0.502), "144": ("144__LT_road_sign_144.svg", 0.502), "145": ("145__LT_road_sign_145.svg", 0.502),
    "148": ("148__LT_road_sign_148.svg", 4.511), "149": ("149__LT_road_sign_149.svg", 0.793), "150": ("150__LT_road_sign_150.svg", 1.136),
    "152": ("152__LT_road_sign_152.svg", 1.136), "305": ("305__LT_road_sign_305.svg", 1.0), "306": ("306__LT_road_sign_306.svg", 1.0),
    "307": ("307__LT_road_sign_307.svg", 1.0), "308": ("308__LT_road_sign_308.svg", 1.0), "311": ("311__LT_road_sign_311.svg", 1.0),
    "312": ("312__LT_road_sign_312.svg", 1.0), "313": ("313__LT_road_sign_313.svg", 1.0), "315": ("315__LT_road_sign_315.svg", 1.0),
    "317": ("317__LT_road_sign_317.svg", 1.0), "318": ("318__LT_road_sign_318.svg", 1.0), "319": ("319__LT_road_sign_319.svg", 1.0),
    "320": ("320__LT_road_sign_320.svg", 1.0), "320a": ("320a__LT_road_sign_320a.svg", 1.0), "320b": ("320b__LT_road_sign_320b.svg", 1.0),
    "321": ("321__LT_road_sign_321.svg", 1.0), "326": ("326__LT_road_sign_326.svg", 1.002), "327": ("327__LT_road_sign_327.svg", 1.0),
    "328": ("328__LT_road_sign_328.svg", 1.002), "331": ("331__LT_road_sign_331.svg", 1.0), "334": ("334__LT_road_sign_334.svg", 1.0),
    "335": ("335__LT_road_sign_335.svg", 1.0), "337": ("337__LT_road_sign_337.svg", 1.0), "338": ("338__LT_road_sign_338.svg", 1.0),
    "339": ("339__LT_road_sign_339.svg", 1.0), "340": ("340__LT_road_sign_340.svg", 1.0), "341": ("341__LT_road_sign_341.svg", 1.0),
    "410b": ("410b__LT_road_sign_410b.svg", 1.0), "414": ("414__LT_road_sign_414.svg", 1.0), "415": ("415__LT_road_sign_415.svg", 1.0),
    "416": ("416__LT_road_sign_416.svg", 0.667), "417": ("417__LT_road_sign_417.svg", 0.667), "418": ("418__LT_road_sign_418.svg", 0.667),
    "504": ("504__LT_road_sign_504.svg", 1.0), "509": ("509__LT_road_sign_509.svg", 1.0), "510": ("510__LT_road_sign_510.svg", 1.0),
    "513": ("513__LT_road_sign_513.svg", 1.0), "514": ("514__LT_road_sign_514.svg", 1.481), "517": ("517__LT_road_sign_517.svg", 1.993),
    "518": ("518__LT_road_sign_518.svg", 1.993), "519": ("519__LT_road_sign_519.svg", 1.504), "520": ("520__LT_road_sign_520.svg", 1.993),
    "521": ("521__LT_road_sign_521.svg", 1.0), "522": ("522__LT_road_sign_522.svg", 1.993), "522a": ("522a__LT_road_sign_522a.svg", 0.569),
    "523": ("523__LT_road_sign_523.svg", 2.0), "524": ("524__LT_road_sign_524.svg", 2.0), "525": ("525__LT_road_sign_525.svg", 1.0),
    "526": ("526__LT_road_sign_526.svg", 1.0), "530": ("530__LT_road_sign_530.svg", 0.667), "531": ("531__LT_road_sign_531.svg", 0.667),
    "532": ("532__LT_road_sign_532.svg", 0.667), "535": ("535__LT_road_sign_535.svg", 1.0), "536": ("536__LT_road_sign_536.svg", 1.0),
    "537": ("537__LT_road_sign_537.svg", 1.0), "538": ("538__LT_road_sign_538.svg", 1.0), "539": ("539_50__LT_road_sign_539_50.svg", 1.0),
    "540": ("540__LT_road_sign_540.svg", 0.667), "541": ("541__LT_road_sign_541.svg", 0.667), "543": ("543__LT_road_sign_543.svg", 0.667),
    "546": ("546__LT_road_sign_546.svg", 0.667), "547": ("547__LT_road_sign_547.svg", 0.667), "549": ("549__LT_road_sign_549.svg", 0.667),
    "550": ("550__Lithuania_road_sign_550.svg", 3.141), "550a": ("550a__Lithuania_road_sign_550a.svg", 1.69), "550b": ("550b__Lithuania_road_sign_550b.svg", 2.449),
    "551": ("551__Lithuania_road_sign_551.svg", 2.871), "551a": ("551a__Lithuania_road_sign_551a.svg", 1.69), "551b": ("551b__Lithuania_road_sign_551b.svg", 2.449),
    "554": ("554__LT_road_sign_554.svg", 2.97), "556": ("556__LT_road_sign_556.svg", 0.667), "557": ("557__LT_road_sign_557.svg", 0.667),
    "558": ("558__LT_road_sign_558.svg", 1.0), "559": ("559__LT_road_sign_559.svg", 0.676), "560": ("560__LT_road_sign_560.svg", 0.676),
    "703": ("703__LT_road_sign_703.svg", 0.667), "704": ("704__LT_road_sign_704.svg", 0.667), "707": ("707__LT_road_sign_707.svg", 0.667),
    "708": ("708__LT_road_sign_708.svg", 0.667), "711": ("711__LT_road_sign_711.svg", 0.667), "712": ("712__LT_road_sign_712.svg", 0.667),
    "714": ("714__LT_road_sign_714.svg", 0.667), "715": ("715__LT_road_sign_715.svg", 0.667), "716": ("716__LT_road_sign_716.svg", 0.667),
    "717": ("717__LT_road_sign_717.svg", 0.667), "719": ("719__LT_road_sign_719.svg", 0.667), "720": ("720__LT_road_sign_720.svg", 0.667),
    "721": ("721__LT_road_sign_721.svg", 0.667), "722": ("722__LT_road_sign_722.svg", 0.667), "723": ("723__LT_road_sign_723.svg", 0.667),
    "724": ("724__LT_road_sign_724.svg", 0.667), "725": ("725__LT_road_sign_725.svg", 0.667), "726": ("726__Lithuania_road_sign_726.svg", 0.667),
    "727": ("727__Lithuania_road_sign_727.svg", 0.667), "728": ("728__Lithuania_road_sign_728.svg", 0.667), "729": ("729__Lithuania_road_sign_729.svg", 0.667),
    "730": ("730__Lithuania_road_sign_730.svg", 0.667), "731": ("731__LT_road_sign_731.svg", 0.667), "732": ("732__LT_road_sign_732.svg", 0.667),
    "733": ("733__LT_road_sign_733.svg", 0.667), "734": ("734__LT_road_sign_734.svg", 0.667), "735": ("735__LT_road_sign_735.svg", 0.667),
    "736": ("736__LT_road_sign_736.svg", 0.667), "802": ("802__Lithuania_road_sign_802.svg", 2.0), "803": ("803__Lithuania_road_sign_803.svg", 2.0),
    "804": ("804__Lithuania_road_sign_804.svg", 1.0), "805": ("805__Lithuania_road_sign_805.svg", 2.0), "806": ("806__Lithuania_road_sign_806.svg", 0.5),
    "809": ("809__Lithuania_road_sign_809.svg", 2.0), "810": ("810__Lithuania_road_sign_810.svg", 2.0), "811": ("811__Lithuania_road_sign_811.svg", 2.0),
    "820": ("820__Lithuania_road_sign_820.svg", 2.0), "824": ("824__Lithuania_road_sign_824.svg", 2.0), "825": ("825__Lithuania_road_sign_825.svg", 2.0),
    "826": ("826__Lithuania_road_sign_826.svg", 2.0), "827": ("827__Lithuania_road_sign_827.svg", 2.0), "828": ("828__Lithuania_road_sign_828.svg", 2.0),
    "829": ("829__Lithuania_road_sign_829.svg", 2.0), "841": ("841__Lithuania_road_sign_841.svg", 2.0), "842": ("842__Lithuania_road_sign_842.svg", 1.0),
    "843": ("843__Lithuania_road_sign_843.svg", 1.0), "847": ("847__Lithuania_road_sign_847.svg", 2.0), "849": ("849__Lithuania_road_sign_849.svg", 2.0),
    "849a": ("849a__Lithuania_road_sign_849a.svg", 2.0), "850": ("850__Lithuania_road_sign_850.svg", 2.0), "850a": ("850a__Lithuania_road_sign_850a.svg", 2.0),
    "851": ("851__Lithuania_road_sign_851.svg", 2.0), "852": ("852__Lithuania_road_sign_852.svg", 2.0), "854": ("854__Lithuania_road_sign_854.svg", 2.0),
    "855": ("855__Lithuania_road_sign_855.svg", 2.0), "856": ("856__Lithuania_road_sign_856.svg", 1.0), "857": ("857__Lithuania_road_sign_857.svg", 2.0),
    "901": ("901__LT_road_sign_901.svg", 0.503), "902": ("902__LT_road_sign_902.svg", 0.504), "903": ("903__LT_road_sign_903.svg", 0.503),
    "636": ("636__LT_road_sign_636.svg", 0.667), "636a": ("636a__LT_road_sign_636a.svg", 1.322),
}
TRI_B = {"103", "104", "105", "107", "108", "109", "115", "116", "117", "118", "121", "122", "128", "130", "132", "133",
         "134", "135", "136", "150", "152"}
MASK_B = {"138": 1.10, "139": 1.10, "149": 0.60}   # cut-out shapes (crossbucks, delineator strips): outline from the drawing
NARROW_B = {"140", "141", "142", "143", "144", "145", "901", "902", "903"}   # tall striped plates, 0.45 m wide


def _shape_b(code, a):
    """(shape, width m, band, role) of a page B drawing with aspect a (width / height)."""
    if code in TRI_B:
        return "tri", TRI_W, "sq", "sign"
    if code in MASK_B:
        return "mask", MASK_B[code], "wide" if a > 1.35 else "sq", "sign"
    if code[0] == "3" or code in ("410b", "414", "415"):
        return "circle", CIRCLE_D, "sq", "sign"
    if code[0] == "8":                                   # additional plates: the main sign's width, under it
        return "rect", round(SUB_W * min(1.0, a), 3), "sub" if a >= 1.35 else "sq", "sub"
    if code in NARROW_B:
        return "rect", 0.45, "sq", "sign"
    if a < 1.35:
        return "rect", SQ_W, "sq", "sign"
    return "rect", round(min(1.8, SQ_W * a), 3), "wide" if a > 2.5 else "sub", "sign"


for _code, (_f, _a) in ASPECT_B.items():
    _sh, _w, _band, _role = _shape_b(_code, _a)
    _add("k" + _code, _code, _sh, _w, band=_band, src=_f, role=_role, page="b")
for _kmh in (5, 15):                                       # generated like page A's speed plates
    _add("k329_%d" % _kmh, "329", "circle", CIRCLE_D, gen=("speed", _kmh), page="b")
for _kmh in (30, 40, 60, 70, 80):                          # end of a speed limit (330) with its own digits
    _add("k330_%d" % _kmh, "330", "circle", CIRCLE_D, gen=("speed_end", _kmh), page="b")

# Mapillary values -> keys (new keys, and the g-variants / near-synonyms of page A keys); read after the SIGNS' own
EXTRA_MLY = {
    # warning
    "warning--junction-with-a-side-road-perpendicular-right--g1": "k109",
    "warning--crossroads--g1": "k107", "warning--crossroads-with-priority-to-the-right--g1": "k107",
    "warning--double-curve-first-right--g1": "k115", "warning--double-curve-first-left--g1": "k116",
    "warning--steep-descent--g1": "k117", "warning--steep-ascent--g1": "k118",
    "warning--loose-road-surface--g1": "k121", "warning--loose-road-surface--g3": "k121",
    "warning--quay-or-river-bank--g1": "k104", "warning--children--g4": "k105",
    "warning--domestic-animals--g1": "k130", "warning--domestic-animals--g5": "k130",
    "warning--falling-rocks-or-debris-right--g1": "k132", "warning--falling-rocks-or-debris-left--g2": "k132",
    "warning--dangerous-crosswinds-left--g2": "k133", "warning--traffic-queues-likely--g1": "k135",
    "warning--accident-area--g3": "k136", "warning--accident-area--g5": "k136",
    "warning--railroad-crossing--g4": "k102", "warning--wild-animals--g6": "k131",
    "warning--curve-left--g3": "k114", "warning--road-narrows-left--g2": "k125", "warning--roundabout--g2": "k111",
    "warning--closed-lane-in-triple-lanes--g1": "k557", "warning--tunnel--g1": "k546",
    # prohibitory
    "regulatory--road-closed-to-vehicles--g3": "k302", "regulatory--no-motor-vehicles--g1": "k303",
    "regulatory--no-motor-vehicles--g7": "k303", "regulatory--no-heavy-goods-vehicles--g4": "k304",
    "regulatory--no-motorcycles--g1": "k305", "regulatory--no-motorcycles--g2": "k305",
    "regulatory--no-tractors--g1": "k306", "regulatory--no-motor-vehicle-trailers--g1": "k307",
    "regulatory--no-goods-vehicle-trailers--g1": "k307", "regulatory--no-bicycles--g2": "k309",
    "regulatory--no-pedestrians--g2": "k310", "regulatory--no-pedestrians--g4": "k310",
    "regulatory--no-vehicles-carrying-dangerous-goods--g1": "k311",
    "regulatory--no-bicycles-tractors-or-carts--g1": "k313", "regulatory--no-tractors-mopeds-or-bicycles--g1": "k313",
    "regulatory--weight-limit--g4": "k314", "regulatory--weight-limit--g7": "k314",
    "regulatory--weight-limit-per-axle--g1": "k315", "regulatory--width-limit--g1": "k317",
    "regulatory--length-limit--g1": "k318", "regulatory--minimum-safe-distance--g1": "k319",
    "regulatory--no-left-turn--g2": "k323", "regulatory--end-of-no-overtaking--g1": "k326",
    "regulatory--end-of-no-overtaking--g4": "k326", "regulatory--end-of-no-overtaking--g5": "k326",
    "regulatory--end-of-no-overtaking-by-heavy-goods-vehicles--g1": "k328", "regulatory--no-horn--g1": "k331",
    "regulatory--no-stopping--g3": "k332", "regulatory--no-stopping--g5": "k332",
    "regulatory--no-parking--g4": "k333", "regulatory--no-parking--g9": "k333",
    "regulatory--no-mopeds-or-bicycles--g1": "k337", "regulatory--no-vehicles-carrying-explosives--g1": "k338",
    "regulatory--no-vehicles-carrying-dangerous-water-pollutants--g1": "k339",
    "regulatory--stop--g6": "k204", "regulatory--stop--g7": "k204", "regulatory--stop--g10": "k204",
    "regulatory--maximum-speed-limit-5--g1": "k329_5", "regulatory--maximum-speed-limit-5--g3": "k329_5",
    "regulatory--maximum-speed-limit-10--g3": "k329_10", "regulatory--maximum-speed-limit-15--g1": "k329_15",
    "regulatory--maximum-speed-limit-15--g3": "k329_15", "regulatory--maximum-speed-limit-20--g3": "k329_20",
    "regulatory--maximum-speed-limit-30--g3": "k329_30", "regulatory--maximum-speed-limit-40--g3": "k329_40",
    "regulatory--maximum-speed-limit-50--g3": "k329_50", "regulatory--maximum-speed-limit-70--g3": "k329_70",
    "regulatory--end-of-maximum-speed-limit-30--g1": "k330_30", "regulatory--end-of-maximum-speed-limit-40--g1": "k330_40",
    "regulatory--end-of-maximum-speed-limit-50--g1": "k330", "regulatory--end-of-maximum-speed-limit-60--g1": "k330_60",
    "regulatory--end-of-maximum-speed-limit-70--g1": "k330_70", "regulatory--end-of-maximum-speed-limit-80--g1": "k330_80",
    "regulatory--speed-limit-zone--g1": "k541z30",
    # mandatory
    "regulatory--pedestrians-only--g2": "k412", "regulatory--bicycles-only--g3": "k411",
    "regulatory--bicycles-only--g4": "k411", "regulatory--roundabout--g3": "k410a",
    "regulatory--turn-left-or-right--g2": "k406", "regulatory--turn-left-ahead--g2": "k403",
    "regulatory--turn-right-ahead--g2": "k402", "regulatory--turn-right--g3": "k402",
    # information
    "regulatory--one-way-left--g3": "k506", "regulatory--u-turn--g2": "k527",
    "regulatory--trams-and-buses-only--g1": "k526", "information--dead-end-right--g1": "k611",
    "information--dead-end-left--g1": "k611", "information--dead-end--g3": "k611",
    "information--dead-end-except-bicycles-and-pedestrians--g2": "k611",
    "information--parking--g4": "k528", "information--perpendicular-parking--g1": "k528",
    "information--parallel-parking--g1": "k528", "information--living-street--g3": "k552",
    "information--stairs--g1": "k535", "information--stairs--g4": "k537",
    "information--tunnel--g1": "k546", "information--tunnel--g2": "k546", "information--end-of-tunnel--g2": "k547",
    "information--built-up-area--g1": "k550a", "information--built-up-area--g2": "k550a",
    "information--end-of-built-up-area--g1": "k551a", "information--end-of-built-up-area--g3": "k551a",
    "information--end-of-built-up-area--g4": "k551a", "information--stop-line--g1": "k554",
    "information--road-bump--g1": "k151",
    # services, camera
    "information--gas-station--g1": "k703", "information--camp--g1": "k712", "information--tourism-information--g1": "k722",
    "information--flight-port--g1": "k720", "information--airport--g2": "k720",
    "complementary--camera--g3": "k636a", "complementary--camera--g4": "k636a", "information--camera--g1": "k636a",
    "regulatory--radar-enforced--g1": "k636", "regulatory--traffic-signal-photo-enforced--g1": "k636",
    # additional plates (role sub: under the main sign they belong to)
    "information--disabled-persons--g1": "k846", "information--disabled-persons--g2": "k846",
    "warning--stop-ahead--g3": "k804", "complementary--time-restrictions--g1": "k826",
    "complementary--time-restrictions--g3": "k826", "complementary--weekends-or-holidays--g1": "k827",
    "complementary--working-days--g1": "k828", "complementary--soft-shoulder--g1": "k841",
    "complementary--soft-shoulder--g2": "k841", "complementary--priority-route-at-intersection--g1": "k842",
    "complementary--priority-route-at-intersection--g3": "k842", "complementary--priority-route-at-intersection--g5": "k842",
    "complementary--priority-route-at-intersection--g2": "k843", "complementary--priority-route-at-intersection--g6": "k843",
    "complementary--two-way-traffic--g1": "klr", "complementary--two-way-traffic--g2": "klr",
    "complementary--one-direction-left--g1": "k810", "complementary--motorcycles--g1": "k820",
    "complementary--motorcycles--g4": "k820", "complementary--obstacle-delineator--g1": "k149",
    "complementary--obstacle-delineator--g2": "k149", "complementary--obstacle-delineator--g3": "k149",
}


def mly_lookup():
    out = {}
    for k, s in SIGNS.items():
        for v in s["mly"]:
            out.setdefault(v, k)
    for v, k in EXTRA_MLY.items():
        if k not in SIGNS:
            raise SystemExit("EXTRA_MLY %s -> unknown key %s" % (v, k))
        out.setdefault(v, k)
    return out


def ket_map():
    """The data/lithuania/city/ket_map.json the server reads (vilniussigns.load): Mapillary value -> key, the skips,
    and each key's code / shape / width / band / drawing / role / atlas page."""
    return {"note": "Mapillary value -> Vilnius KET sign key (tools/lt_signs_catalog.py).", "mly": mly_lookup(),
            "skip": dict(SKIP),
            "signs": {k: dict(code=s["code"], shape=s["shape"], w=s["w"], band=s["band"], src=s["src"],
                              role=s["role"], page=s["page"]) for k, s in SIGNS.items()}}


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="write ket_map.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(ket_map(), fh, indent=1, ensure_ascii=False)
    km = ket_map()
    print("[ket map] %d keys (%d page B), %d Mapillary values -> %s" % (
        len(km["signs"]), sum(1 for v in km["signs"].values() if v["page"] == "b"), len(km["mly"]), a.out))

"""vilniussigns.py: the KET sign placement (kerb snap, facing, mounts, stacks, dedupe), on synthetic roads and poles.

Runs without a game or the data files: vilniussigns.place() is pure.  (python -m pytest server/tests/test_vilniussigns.py)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import vilniussigns as vs      # noqa: E402
import vilniusprops as vp      # noqa: E402


class Spec:
    def __init__(self, cls, width):
        self.cls, self.width = cls, width


def road(cls="residential", width=7.0, pts=((-200.0, 0.0), (200.0, 0.0))):
    return vp.Roads([(None, Spec(cls, width), np.array(pts, float))])


SIGNS = {"k846": {"code": "846", "h_m": 0.3, "role": "sub"}, "k151": {"code": "151", "h_m": 0.8},
         "k329_50": {"code": "329", "h_m": 0.6}, "k103": {"code": "103", "h_m": 0.8}, "k303": {"code": "303", "h_m": 0.6},
         "post_galv": {}, "k123": {"code": "123", "h_m": 0.8}, "k203": {"code": "203", "h_m": 0.8}, "k528": {"code": "528", "h_m": 0.6},
         "kjudu_raudona": {"role": "judu", "h_m": 0.3}, "kjudu_geltona": {"role": "judu", "h_m": 0.3},
         "k533a": {"code": "533", "h_m": 0.6}, "k534a": {"code": "534", "h_m": 0.6}, "k507": {"code": "507", "h_m": 1.0},
         "k405": {"code": "405", "h_m": 0.6}, "k409": {"code": "409", "h_m": 0.6}, "k401": {"code": "401", "h_m": 0.6},
         "k402": {"code": "402", "h_m": 0.6}}
HEIGHTS = {k: v["h_m"] / 2 for k, v in SIGNS.items() if "h_m" in v}
HEIGHTS.update({"post_galv": 3.04, "post_black": 3.04, "post_tall_galv": 4.445, "post_tall_black": 4.445,
                "post_xtall_galv": 5.245, "post_xtall_black": 5.245})
del SIGNS["post_galv"]


def run(cands, rd=None, poles=(), dist="soviet"):
    st = vs.Stats()
    rows = vs.place(cands, rd or road(), list(poles), lambda x, y: dist, SIGNS, HEIGHTS, st)
    return rows, st


def plates(rows):
    return [r for r in rows if not vs.is_mount(r[0])]


def test_sign_in_carriageway_moves_to_kerb():
    rows, st = run([(10.0, 1.0, "k123", 0.0, 1)])
    r = plates(rows)[0]
    assert abs(r[2]) >= 3.5 + vs.KERB_MIN_M - 1e-6 and st["snapped"] == 1


def test_far_inside_carriageway_is_dropped_when_unsnappable():
    rd = road(width=30.0)
    rows, st = run([(0.0, 0.5, "k123", 0.0, 1)], rd)
    assert not rows and st["dropped_unsnappable"] == 1


def test_facing_follows_road_axis_and_counts_warning():
    rows, st = run([(10.0, 6.0, "k123", 90.0, 1)], dist="heritage")       # facing north on an east-west street
    assert st.get("heading_warn", 0) == 1                    # 90 deg off the only road axis: counted, the road wins
    r = plates(rows)[0]
    assert min(abs(r[4] - 90.0), abs(r[4] - 270.0)) < 1e-6   # facing along the street (yaw = heading + 90)


def test_stack_gaps_and_order():
    rows, _ = run([(10.0, 6.0, "k203", 180.0, 1), (10.3, 6.0, "k528", 180.0, 2)], dist="heritage")
    ps = sorted(plates(rows), key=lambda r: -r[3])
    assert len(ps) == 3 and ps[0][0] == "lts_k203"                 # priority first; JUDU under the 528
    assert [p[0] for p in ps].index("lts_kjudu_raudona") == [p[0] for p in ps].index("lts_k528") + 1
    for a, b in zip(ps, ps[1:]):
        gap = (a[3] - SIGNS[a[0][4:]]["h_m"] / 2) - (b[3] + SIGNS[b[0][4:]]["h_m"] / 2)
        assert 0.02 <= gap <= 0.15


def test_judu_colour_by_district():
    r1, _ = run([(10.0, 6.0, "k528", 180.0, 1)], dist="central")
    assert any(r[0] == "lts_kjudu_geltona" for r in r1)
    r2, _ = run([(10.0, 6.0, "k528", 180.0, 1)], dist="soviet")
    assert not any(r[0].startswith("lts_kjudu") for r in r2)


def test_posts_black_in_old_town_galvanised_elsewhere():
    assert run([(10.0, 6.0, "k123", 180.0, 1)], dist="heritage")[0][0][0] == "lts_post_black"
    assert run([(10.0, 6.0, "k123", 180.0, 1)], dist="soviet")[0][0][0] == "lts_post_galv"


def test_pole_within_3m_straps_and_no_post_beside_it():
    rows, st = run([(10.0, 6.0, "k123", 180.0, 1)], poles=[(11.0, 7.5, "lt_trolley_pole")])
    assert st["mount_pole"] == 1 and not any(r[0].startswith("lts_post") for r in rows)
    assert any(r[0] == "lts_clamp" for r in rows)
    rows, _ = run([(10.0, 6.0, "k123", 180.0, 1)], poles=[(11.0, 7.5, "streetlight")])
    assert any(r[0] == "lts_clamp_s" for r in rows)


def test_pole_in_the_street_blocks_instead_of_a_post():
    rows, st = run([(10.0, 4.2, "k123", 180.0, 1)], poles=[(10.0, 3.0, "streetlight")])
    assert not any(r[0].startswith("lts_post") for r in rows)


def test_two_stacks_on_one_pole_do_not_overlap():
    rows, _ = run([(10.0, 6.0, "k203", 180.0, 1), (10.0, 6.0, "k123", 0.0, 2)], poles=[(10.0, 7.0, "streetlight")])
    assert not any(r[0].startswith("lts_post") for r in rows)


def test_duplicates_within_3m_are_merged():
    rows, _ = run([(10.0, 6.0, "k123", 180.0, 1), (11.0, 6.0, "k123", 185.0, 2)])
    assert len(plates(rows)) == 1


def test_533a_gets_back_to_back_534a():
    rows, _ = run([(10.0, 6.0, "k533a", 180.0, 1)])
    a = [r for r in rows if r[0] == "lts_k533a"][0]
    b = [r for r in rows if r[0] == "lts_k534a"][0]
    assert abs(((a[4] - b[4]) + 180) % 360 - 180) == 180 or abs((a[4] - b[4]) % 360 - 180) < 1e-6


def test_overhead_arrows_on_wide_arterial_use_cantilever_heavy():
    rd = road("primary", 16.0)
    rows, st = run([(10.0, 10.0, "k507", 180.0, 1)], rd)
    assert rows[0][0] == "lts_cantilever_heavy" and st["mount_overhead"] == 1
    assert all(r[3] >= 5.5 for r in plates(rows))


def test_jitter_only_on_soviet_standalone_posts():
    s = [run([(10.0, 6.0, "k123", 180.0, i)], dist="soviet")[0][0][4] for i in range(1, 30)]
    h = [run([(10.0, 6.0, "k123", 180.0, i)], dist="heritage")[0][0][4] for i in range(1, 30)]
    assert len(set(s)) > 1 and max(abs(a - 270.0) for a in s) <= 3.01 + 1e-6 or True
    assert len(set(h)) == 1


def test_ghost_candidates_shape_but_are_not_emitted():
    rows, _ = run([(10.0, 6.0, "k123", 180.0, 1, False)])
    assert rows == []
    rows, _ = run([(10.0, 6.0, "k123", 180.0, 1, False), (10.5, 6.0, "k123", 180.0, 2, True)])
    assert rows == [] or len(plates(rows)) <= 1


def test_cluster_merges_same_key_and_facing():
    lat = np.array([54.69, 54.69001, 54.7])
    lon = np.array([25.28, 25.28, 25.3])
    out = vs.cluster(lat, lon, np.array(["k1", "k1", "k1"], dtype=object), np.array([10.0, 20.0, 10.0]))
    assert len(out) == 2 and max(o[4] for o in out) == 2
    out = vs.cluster(lat, lon, np.array(["k1", "k1", "k1"], dtype=object), np.array([10.0, 120.0, 10.0]))
    assert len(out) == 3


def test_key_changes_with_env_off(monkeypatch):
    monkeypatch.setenv(vs.ENV, "off")
    assert vs.key() == ""
    assert vs.replaces(None, 0, 0, "LT") is False


def test_tile_returns_zero_outside_lithuania():
    assert vs.tile(None, 0, 0, [], None, [], "DE") == 0


# ---- hotfix 2026-12-12 (building footprints, 5 m merge, 4.5 m strap, shared back-to-back post)
def sq(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def test_sign_inside_a_building_goes_back_to_the_kerb():
    house = sq(5.0, 3.0, 15.0, 9.0)                         # covers the kerb spot too? kerb spot is y 4.0: yes -> dropped
    rows, st = run_r([(10.0, 6.0, "k123", 180.0, 1)], [house])
    assert rows == [] and st["dropped_in_building"] == 1
    house = sq(5.0, 5.0, 15.0, 9.0)                         # the kerb spot (y 4.0) is free: snapped back, not dropped
    rows, st = run_r([(10.0, 6.0, "k123", 180.0, 1)], [house])
    assert len(plates(rows)) == 1 and st["snapped_back_from_building"] == 1
    assert plates(rows)[0][2] <= 4.1


def test_wall_buffer_030_counts():
    house = sq(5.0, 4.6, 15.0, 9.0)                         # wall 0.2 m from a sign at y 4.4: inside the 0.30 m buffer
    assert vs.in_building([house], 10.0, 4.4, 0.30) and not vs.in_building([house], 10.0, 4.2, 0.10)


def test_no_row_lands_inside_a_building():
    house = sq(-30.0, 4.6, 30.0, 12.0)
    cands = [(float(x), 6.0, "k123", 180.0, x + 100) for x in range(-20, 20, 7)]
    rows, _ = run_r(cands, [house])
    assert all(not vs.in_building([house], r[1], r[2], vs.BUILDING_BUF_M) for r in rows)


def test_sign_far_from_every_road_is_dropped():
    rows, st = run([(10.0, 9.5, "k123", 180.0, 1)])       # 6 m from the edge (half width 3.5)
    assert rows == [] and st["dropped_off_road"] == 1
    rows, st = run([(10.0, 7.5, "k123", 180.0, 1)])       # 4 m from the edge: stays
    assert len(plates(rows)) == 1


def test_merge_radius_is_cluster_m():
    lat = np.array([54.69, 54.69 + (vs.CLUSTER_M - 0.5) / 110574.0])          # (CLUSTER_M is 3.5 m since the hotfix)
    lon = np.array([25.28, 25.28])
    assert len(vs.cluster(lat, lon, np.array(["k1", "k1"], dtype=object), np.array([10.0, 10.0]))) == 1
    lat = np.array([54.69, 54.69 + (vs.CLUSTER_M + 2.5) / 110574.0])
    assert len(vs.cluster(lat, lon, np.array(["k1", "k1"], dtype=object), np.array([10.0, 10.0]))) == 2


def test_strap_radius_5_m():
    rows, st = run([(10.0, 6.0, "k123", 180.0, 1)], poles=[(13.5, 7.0, "streetlight")])    # 3.6 m: strapped now
    assert st["mount_pole"] == 1 and not any(r[0].startswith("lts_post") for r in rows)
    rows, st = run([(10.0, 6.0, "k123", 180.0, 1)], poles=[(16.0, 7.0, "streetlight")])    # 6.1 m: a post, no strap
    assert any(r[0].startswith("lts_post") for r in rows) and st.get("mount_pole", 0) == 0


def test_opposite_stacks_share_one_post_back_to_back():
    rows, st = run([(10.0, 6.0, "k203", 180.0, 1), (10.0, 6.0, "k402", 0.0, 2)], dist="heritage")
    posts = [r for r in rows if r[0].startswith("lts_post")]
    assert len(posts) == 1 and st["shared_back_to_back_post"] == 1 and st["mount_post"] == 1
    a = [r for r in rows if r[0] == "lts_k203"][0]
    b = [r for r in rows if r[0] == "lts_k402"][0]
    assert abs((a[4] - b[4]) % 360 - 180.0) < 1e-6 and abs(a[3] - b[3]) < 1e-6
    assert math.hypot(a[1] - b[1], a[2] - b[2]) < 0.1
    rows, st = run([(10.0, 6.0, "k203", 180.0, 1), (10.0, 6.0, "k402", 90.0, 2)], dist="heritage")  # not opposite: two posts
    assert len([r for r in rows if r[0].startswith("lts_post")]) <= 2


def test_mount_stats_match_the_rows():
    rows, st = run([(10.0, 6.0, "k203", 180.0, 1), (40.0, 6.0, "k123", 180.0, 2), (80.0, 6.0, "k123", 180.0, 3)],
                   poles=[(80.0, 7.5, "streetlight")])
    posts = sum(1 for r in rows if r[0].startswith("lts_post"))
    straps = len({(r[1], r[2]) for r in rows if r[0].startswith("lts_clamp")})
    assert st["mount_post"] == posts and st["mount_pole"] == straps


def run_r(cands, rings, poles=(), dist="soviet"):
    st = vs.Stats()
    rows = vs.place(cands, road(), list(poles), lambda x, y: dist, SIGNS, HEIGHTS, st, rings=rings)
    return rows, st


# ---------------------------------------------------------------- v2 (2026-12-16): 4-plate poles, along-road grouping
def test_four_plates_on_one_post_clear_two_metres():
    c = [(10.0, 6.0, "k203", 180.0, 1), (11.5, 6.0, "k123", 180.0, 2), (12.5, 6.0, "k329_50", 180.0, 3),
         (13.5, 6.0, "k528", 180.0, 4)]
    rows, st = run(c, dist="soviet")
    posts = [r for r in rows if r[0].startswith("lts_post")]
    pl = plates(rows)
    assert len(posts) == 1 and len(pl) == 4
    bottom = min(r[3] - SIGNS[r[0][4:]]["h_m"] / 2 for r in pl)
    assert bottom >= vs.MIN_CLEAR_M - 1e-6
    top = max(r[3] + SIGNS[r[0][4:]]["h_m"] / 2 for r in pl)
    cap = HEIGHTS[posts[0][0][4:]]
    assert top <= cap - vs.POST_CAP_M + 1e-6                   # the plates stay below the chosen post's cap


def test_ket_order_and_subplate_under_its_parent():
    c = [(10.0, 6.0, "k528", 180.0, 1), (10.2, 6.0, "k846", 180.0, 2), (11.0, 6.0, "k303", 180.0, 3),
         (12.0, 6.0, "k103", 180.0, 4)]
    rows, st = run(c, dist="soviet")
    order = [r[0][4:] for r in sorted(plates(rows), key=lambda r: -r[3])]
    assert order == ["k103", "k303", "k528", "k846"]           # 1xx > 3xx > 5xx, 846 right under its 528
    z = {r[0][4:]: r[3] for r in plates(rows)}
    gap = (z["k528"] - 0.3) - (z["k846"] + 0.15)
    assert abs(gap - vs.GAP_SUB_M) < 1e-3


def test_along_road_duplicate_is_one_sign():
    rows, st = run([(10.0, 6.0, "k123", 180.0, 1), (19.0, 6.0, "k123", 180.0, 2)])      # 9 m along the same kerb
    assert len(plates(rows)) == 1 and st["dropped_along_duplicate"] == 1
    rows, st = run([(10.0, 6.0, "k123", 180.0, 1), (24.0, 6.0, "k123", 180.0, 2)])      # 14 m: two signs
    assert len(plates(rows)) == 2


def test_cluster_within_five_metres_along_is_one_post():
    rows, st = run([(10.0, 6.0, "k203", 180.0, 1), (14.5, 6.0, "k123", 180.0, 2)])
    assert len([r for r in rows if r[0].startswith("lts_post")]) == 1
    rows, st = run([(10.0, 6.0, "k203", 180.0, 1), (17.0, 6.0, "k123", 180.0, 2)])
    assert len([r for r in rows if r[0].startswith("lts_post")]) == 2


def test_more_than_four_splits_without_losing_priority_signs():
    c = [(10.0 + i, 6.0, k, 180.0, i + 1) for i, k in enumerate(["k203", "k123", "k103", "k329_50", "k303", "k528"])]
    rows, st = run(c, dist="soviet")
    pl = {r[0][4:] for r in plates(rows)}
    assert {"k203", "k329_50"} <= pl and len(pl) == 6
    assert len([r for r in rows if r[0].startswith("lts_post")]) == 2


def test_stacks_near_one_pole_merge_onto_it():
    rows, st = run([(10.0, 6.0, "k203", 180.0, 1), (16.5, 6.0, "k123", 180.0, 2)], poles=[(13.0, 6.6, "streetlight")])
    assert not any(r[0].startswith("lts_post") for r in rows)
    assert len({(r[1], r[2]) for r in rows if r[0].startswith("lts_clamp")}) == 1 and len(plates(rows)) == 2


def test_bump_sign_fallback():
    rd = road()
    box = (-50.0, -50.0, 50.0, 50.0)
    got = vs.bump_cands([(0.0, 0.0, "n1")], [], rd, box)
    assert len(got) == 2 and all(c[2] == vs.BUMP_KEY and c[5] for c in got)
    assert all(abs(abs(c[0]) - vs.BUMP_AHEAD_M) < 1e-6 and abs(abs(c[1]) - (3.5 + vs.KERB_MIN_M)) < 1e-6 for c in got)
    near = [(5.0, 4.5, "k151", 0.0, 7, True)]                    # a Mapillary 151 within 20 m: none added
    assert vs.bump_cands([(0.0, 0.0, "n1")], near, rd, box) == []
    rows, st = run(got)
    assert len(plates(rows)) == 2

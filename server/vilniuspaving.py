"""What the sidewalks of the Vilnius Old Town are paved with (2026-12-22, Rapolas: closer to the street photos, with the
game's own textures).

Seen from above in the straightened panoramas of 2026-12-22 (Mapillary contributors, CC BY-SA 4.0; Pilies, Didzioji,
Rotuses a., Boksto, Sv. Jono): warm brown small clay pavers on Pilies, Boksto and northern Didzioji; big light grey slabs
round the Town Hall, southern Didzioji and Sv. Jono; the carriageways are granite setts of 10-12 cm. A street without a
photo within NEAR_M takes one of the two by its name. The materials (mod: eu_surfaces) are stock BeamNG textures.
"""
import math

CLAY, SLABS, SETTS = "old_clay", "old_slabs", "old_setts"
NEAR_M = 90.0
CLAY_SHARE = 0.6        # of the streets no photo shows
# lat, lon of a photo, c: clay pavers, s: slabs
SEEN = (
    (54.6785, 25.2868, 's'), (54.6786, 25.2869, 's'), (54.6787, 25.2869, 's'), (54.6788, 25.2870, 's'),
    (54.6789, 25.2871, 's'), (54.6790, 25.2871, 's'), (54.6790, 25.2872, 's'), (54.6791, 25.2873, 's'),
    (54.6792, 25.2873, 's'), (54.6792, 25.2874, 's'), (54.6793, 25.2875, 's'), (54.6794, 25.2876, 's'),
    (54.6795, 25.2877, 's'), (54.6796, 25.2878, 's'), (54.6797, 25.2879, 's'), (54.6797, 25.2880, 's'),
    (54.6797, 25.2881, 's'), (54.6798, 25.2881, 's'), (54.6799, 25.2882, 's'), (54.6800, 25.2883, 's'),
    (54.6801, 25.2884, 's'), (54.6802, 25.2884, 's'), (54.6803, 25.2884, 's'), (54.6804, 25.2885, 's'),
    (54.6805, 25.2885, 's'), (54.6806, 25.2886, 's'), (54.6807, 25.2887, 's'), (54.6808, 25.2887, 'c'),
    (54.6808, 25.2888, 'c'), (54.6809, 25.2888, 'c'), (54.6809, 25.2889, 'c'), (54.6810, 25.2889, 'c'),
    (54.6811, 25.2890, 'c'), (54.6811, 25.2897, 'c'), (54.6812, 25.2890, 'c'), (54.6812, 25.2891, 'c'),
    (54.6812, 25.2895, 'c'), (54.6813, 25.2891, 'c'), (54.6813, 25.2894, 'c'), (54.6813, 25.2895, 'c'),
    (54.6814, 25.2892, 'c'), (54.6814, 25.2893, 'c'), (54.6814, 25.2894, 'c'), (54.6815, 25.2892, 'c'),
    (54.6816, 25.2892, 'c'), (54.6817, 25.2892, 'c'), (54.6818, 25.2892, 'c'), (54.6819, 25.2892, 'c'),
    (54.6820, 25.2892, 'c'), (54.6821, 25.2892, 'c'), (54.6822, 25.2878, 's'), (54.6822, 25.2880, 's'),
    (54.6822, 25.2881, 's'), (54.6823, 25.2884, 's'), (54.6823, 25.2892, 'c'), (54.6824, 25.2886, 's'),
    (54.6824, 25.2887, 's'), (54.6824, 25.2888, 's'), (54.6824, 25.2892, 'c'), (54.6825, 25.2892, 'c'),
    (54.6826, 25.2892, 'c'), (54.6827, 25.2892, 'c'), (54.6828, 25.2892, 'c'), (54.6829, 25.2892, 'c'),
    (54.6830, 25.2892, 'c'), (54.6831, 25.2892, 'c'), (54.6831, 25.2893, 'c'), (54.6832, 25.2893, 'c'),
    (54.6833, 25.2893, 'c'), (54.6834, 25.2894, 'c'), (54.6835, 25.2894, 'c'), (54.6836, 25.2894, 'c'),
)


def walk(lat, lon, name=""):
    """CLAY or SLABS for the sidewalk of the street called name at a point of the Old Town."""
    kx, ky = 111320.0 * math.cos(math.radians(lat)), 110574.0
    d, k = min((math.hypot((lo - lon) * kx, (la - lat) * ky), k) for la, lo, k in SEEN)
    if d > NEAR_M:
        import furniture
        k = "c" if furniture._h01("old-town-walk", name or (round(lon, 3), round(lat, 3))) < CLAY_SHARE else "s"
    return CLAY if k == "c" else SLABS

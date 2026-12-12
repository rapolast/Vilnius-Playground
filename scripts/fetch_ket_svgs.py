#!/usr/bin/env python3
"""Download the Lithuanian road sign (KET) SVG drawings from Wikimedia Commons (Pass 3, Vilnius street signs).

Finds the files through the MediaWiki API (titles starting "Lithuania road sign " and "LT road sign ", plus a
title search as a fallback), reads each file's URL, SHA-1 and licence metadata, and downloads the SVGs from
upload.wikimedia.org. Writes into data\\lithuania\\city\\ket_svg\\:

  <code>__<file title>.svg   the drawings (resume: a file whose SHA-1 matches is never fetched again)
  licences.json              per file: title, sign code, url, page, sha1, licence, licence url, artist, credit

Every request carries a descriptive User-Agent and waits about 1 s after the last one (Wikimedia's API etiquette);
HTTP 429 / 5xx and maxlag answers back off and retry. Set BNE_WIKI_CONTACT (an e-mail or URL) to add a contact to
the User-Agent, as Wikimedia asks of heavy users; nothing personal is sent otherwise.

    venv\\Scripts\\python.exe BeamNG.Earth\\scripts\\fetch_ket_svgs.py
    ... --list            only list what would be downloaded
    ... --out-dir DIR  --delay 1.0  --prefix "Lithuania road sign "  --search "intitle:..."

Standard library only. The licence is read per file: many are public domain (official signs), some CC BY / BY-SA.
"""
import argparse
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import vilnius_paths as _vp
    CITY_DIR = os.path.join(_vp.DATA_LT, "city")
except Exception:
    CITY_DIR = os.path.join(HERE, "data", "lithuania", "city")

API = "https://commons.wikimedia.org/w/api.php"
PREFIXES = ("Lithuania road sign ", "LT road sign ", "Lithuania road sign-", "Lithuanian road sign ")
SEARCHES = ('intitle:"Lithuania road sign" filemime:image/svg+xml',
            'intitle:"LT road sign" filemime:image/svg+xml')
CODE_RE = re.compile(r"^(?:File:)?(?:Lithuania|Lithuanian|LT)[ _]road[ _]sign[ _-]+(.+?)\.svg$", re.I)


def _ua():
    c = os.environ.get("BNE_WIKI_CONTACT", "").strip()
    base = "BeamNG.Earth-Vilnius-sign-builder/1.0 (offline road-sign atlas build for a driving game mod"
    return base + ("; " + c if c else "") + ") python-urllib/" + "%d.%d" % sys.version_info[:2]


class Client:
    def __init__(self, delay):
        self.delay = delay
        self.last = 0.0
        self.ua = _ua()

    def get(self, url, params=None, tries=8):
        if params:
            url = url + "?" + urllib.parse.urlencode(params)
        wait = 5.0
        for attempt in range(tries):
            gap = self.delay - (time.time() - self.last)
            if gap > 0:
                time.sleep(gap)
            self.last = time.time()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": self.ua, "Accept-Encoding": "identity"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    ra = e.headers.get("Retry-After") if e.headers else None
                    try:
                        s = float(ra) if ra else wait
                    except ValueError:
                        s = wait
                    s = min(max(s, wait), 900)          # honour Retry-After in full: retrying early extends a block
                    print("  HTTP %d, waiting %.0f s" % (e.code, s), flush=True)
                    time.sleep(s)
                    wait = min(wait * 2, 120)
                    continue
                raise RuntimeError("HTTP %d for %s" % (e.code, url))
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                if attempt == tries - 1:
                    raise RuntimeError("network error for %s: %s" % (url, e))
                time.sleep(wait)
                wait = min(wait * 2, 120)
        raise RuntimeError("gave up: %s" % url)

    def api(self, **params):
        params.update(format="json", formatversion="2", maxlag="5")
        for _ in range(6):
            data = json.loads(self.get(API, params).decode("utf-8"))
            err = data.get("error")
            if err and err.get("code") == "maxlag":
                time.sleep(5)
                continue
            if err:
                raise RuntimeError("API error: %s" % err.get("info", err))
            return data
        raise RuntimeError("API kept answering maxlag")


def find_titles(cl, prefixes, searches):
    titles = set()
    for pre in prefixes:
        cont = {}
        while True:
            d = cl.api(action="query", list="allimages", aiprefix=pre, ailimit="500", **cont)
            for im in d.get("query", {}).get("allimages", []):
                titles.add("File:" + im["name"].replace("_", " "))
            if "continue" not in d:
                break
            cont = {k: v for k, v in d["continue"].items()}
        print("  prefix %r: %d titles so far" % (pre, len(titles)), flush=True)
    for q in searches:
        cont = {}
        while True:
            d = cl.api(action="query", list="search", srsearch=q, srnamespace="6", srlimit="500", **cont)
            for hit in d.get("query", {}).get("search", []):
                titles.add(hit["title"].replace("_", " "))
            if "continue" not in d:
                break
            cont = {k: v for k, v in d["continue"].items()}
        print("  search %r: %d titles so far" % (q, len(titles)), flush=True)
    return sorted(t for t in titles if CODE_RE.match(t))


def _plain(v):
    if not v:
        return ""
    return html.unescape(re.sub(r"<[^>]+>", "", str(v))).strip()


def file_info(cl, titles):
    out = {}
    for k in range(0, len(titles), 50):
        batch = titles[k:k + 50]
        d = cl.api(action="query", prop="imageinfo", titles="|".join(batch),
                   iiprop="url|sha1|size|mime|extmetadata",
                   iiextmetadatafilter="LicenseShortName|LicenseUrl|Artist|Credit|AttributionRequired|UsageTerms")
        for p in d.get("query", {}).get("pages", []):
            ii = (p.get("imageinfo") or [None])[0]
            if not ii or ii.get("mime") != "image/svg+xml":
                continue
            em = ii.get("extmetadata", {})
            m = CODE_RE.match(p["title"])
            out[p["title"]] = dict(
                title=p["title"], code=m.group(1).strip() if m else "", url=ii["url"],
                page=ii.get("descriptionurl", ""), sha1=ii.get("sha1", ""), bytes=ii.get("size", 0),
                licence=_plain(em.get("LicenseShortName", {}).get("value")),
                licence_url=_plain(em.get("LicenseUrl", {}).get("value")),
                artist=_plain(em.get("Artist", {}).get("value")),
                credit=_plain(em.get("Credit", {}).get("value")),
                attribution_required=_plain(em.get("AttributionRequired", {}).get("value")),
            )
        print("  metadata: %d/%d" % (min(k + 50, len(titles)), len(titles)), flush=True)
    return out


def safe_name(info):
    code = re.sub(r"[^0-9A-Za-z.\-]+", "_", info["code"]).strip("_") or "x"
    base = re.sub(r"[^0-9A-Za-z.\-]+", "_", re.sub(r"(?i)\.svg$", "", info["title"][5:])).strip("_")
    return "%s__%s" % (code, base)


def sha1_of(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def write_licences(out, info):
    lic = {}
    for rec in info.values():
        lic[rec["licence"] or "unknown"] = lic.get(rec["licence"] or "unknown", 0) + 1
    with open(os.path.join(out, "licences.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(source="Wikimedia Commons", fetched=time.strftime("%Y-%m-%d"), licence_counts=lic,
                       files=[info[t] for t in sorted(info)]), fh, indent=1, ensure_ascii=False)
    return lic


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=os.path.join(CITY_DIR, "ket_svg"))
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests (default 1)")
    ap.add_argument("--prefix", action="append", help="title prefix (repeatable; replaces the defaults)")
    ap.add_argument("--search", action="append", help="search query (repeatable; replaces the defaults)")
    ap.add_argument("--file-delay", type=float, default=3.0, help="seconds between SVG downloads (default 3)")
    ap.add_argument("--list", action="store_true", help="list only, download nothing")
    a = ap.parse_args(argv)

    out = os.path.abspath(a.out_dir)
    os.makedirs(out, exist_ok=True)
    cl = Client(a.delay)
    if not os.environ.get("BNE_WIKI_CONTACT", "").strip():
        print("[ket svgs] note: BNE_WIKI_CONTACT is not set. Wikimedia throttles clients whose User-Agent has no "
              "contact (e-mail or URL) much harder; set it if downloads keep hitting HTTP 429.", flush=True)
    t0 = time.time()
    try:
        print("[ket svgs] looking up files on Wikimedia Commons", flush=True)
        titles = find_titles(cl, tuple(a.prefix or PREFIXES), tuple(a.search or SEARCHES))
        print("[ket svgs] %d sign drawings found" % len(titles), flush=True)
        if not titles:
            print("[ket svgs] ERROR: no files matched; Commons naming may have changed (try --prefix)",
                  file=sys.stderr)
            return 1
        info = file_info(cl, titles)
        for rec in info.values():
            rec["file"] = safe_name(rec) + ".svg"
        write_licences(out, info)                         # the list first, so a stalled download still leaves it
        if a.list:
            for t in sorted(info):
                print("  %-10s %-14s %s" % (info[t]["code"], info[t]["licence"], t))
            return 0
        got = kept = 0
        for n, t in enumerate(sorted(info), 1):
            rec = info[t]
            path = os.path.join(out, rec["file"])
            old = path[:-4] + ".svg.svg"                  # name used by the first version of this script
            if not os.path.exists(path) and os.path.exists(old):
                os.replace(old, path)
            if os.path.exists(path) and rec["sha1"] and sha1_of(path) == rec["sha1"]:
                kept += 1
                continue
            cl.delay = a.file_delay
            data = cl.get(rec["url"])
            if rec["sha1"] and hashlib.sha1(data).hexdigest() != rec["sha1"]:
                print("  WARNING: SHA-1 mismatch for %s (kept anyway)" % t)
            with open(path + ".part", "wb") as fh:
                fh.write(data)
            os.replace(path + ".part", path)
            got += 1
            if n % 25 == 0:
                print("  svg: %d/%d" % (n, len(info)), flush=True)
    except RuntimeError as e:
        print("[ket svgs] ERROR: %s (run again: finished files are kept)" % e, file=sys.stderr)
        return 1

    lic = write_licences(out, info)
    print("[ket svgs] %d downloaded, %d already up to date; licences: %s" %
          (got, kept, ", ".join("%s %d" % kv for kv in sorted(lic.items()))))
    print("[ket svgs] done in %.0f s -> %s" % (time.time() - t0, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

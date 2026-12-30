"""Model calls at fixed survey cutoffs in two historical transfers. No reference rasters."""
from graphic import *

CODES = [1, 3, 2]  # Direct only, both, Paired only
COLORS = ["#FFB047", "#ACBCC2", "#46E4CD"]
LABELS = ["Direct only", "Both", "Paired only"]
BG = "#15262E"


def render_points(p, matrix, x, y, size):
    """One marker per grid location, with shared calls placed first."""
    u = size / matrix.shape[0]
    p.rect(x, y, size, size, BG)
    for k in [1, 0, 2]:
        rows, cols = np.where(matrix == CODES[k])
        for r, c in zip(rows, cols):
            xp, yp = x + (c+.5)*u, y + (r+.5)*u
            p.mark(xp, yp, u * [.48, .39, .40][k], COLORS[k], ["s", "o", "d"][k])
    p.rect(x, y, size, size, None, RULE, .5)


def compare():
    records = read(L / "local_calls.json")
    scores = np.load(L / "historical.npz", allow_pickle=False)
    note = ("Model predictions from the authors' common-carrier runs on CRACK500 "
            "(Zhang et al., 2016 and Yang et al., 2020) and CrackTree260 (Zou et al., 2019). "
            "Only model calls, their classification and aggregate counts are shown.")
    p = Plate(3, 520, "Which crack detections and false alarms change?", photo=note)
    totals = {}
    for row, (case, title) in enumerate([
        ("01", "CrackTree260   →   CRACK500    /    Image 800"),
        ("40", "S2DS   →   CrackTree260    /    Image 21")]):
        data = records[case]
        active = []
        for arm in ["direct", "union"]:
            z = scores[case+"_"+arm]
            cut = scores[case+"_"+arm+"_cut"][0]
            assert not (z == cut).any()
            active.append(z > cut)
            assert sum(data["frame_tp_fp"][arm]) == (z > cut).sum()
        calls = active[0].astype("u1") + 2*active[1].astype("u1")
        c, r, width, height = data["xywh"]
        assert width == height == 64
        loc = calls[r:r+height, c:c+width]
        ids = data["local_hit_ids"]
        assert len(ids) == len(set(ids)) and loc.ravel()[ids].all()
        true = np.zeros_like(loc, dtype=bool)
        true.ravel()[ids] = True
        hits, alarms = loc * true, loc * ~true
        assert np.array_equal(hits + alarms, loc)
        assert ((hits == 1) | (hits == 2)).sum() == data["changed_hits"]
        v = 10 + row * 251
        p.text(3, v, title, 12.45, INK, True)
        p.right(501, v, f'{data["n_crack"]:,} crack pixels', 11.05, MID)
        p.line(3, v+10, 501, v+10, RULE, .65)
        counts = []
        for k, caption in enumerate(["All detections", "Crack hits in box", "False alarms in box"]):
            x = 3 + k * 171
            p.panel(v+24, "abcdef"[3*row+k], caption, x, 156, 11.85)
            y = v+36
            if k == 0:
                p.gridmap(gridcolor(calls > 0, "#F7FDFA", BG), x, y, 156, edge=RULE)
                scale = 156 / 256
                p.high(x+c*scale, y+r*scale, width*scale, height*scale)
                p.center(x+78, v+206, f'{data["n_local"]:,} crack pixels in box', 11.2, INK)
                p.center(x+78, v+222, f'{data["changed_hits"]} changes on cracks', 10.75, MID)
            else:
                matrix = hits if k == 1 else alarms
                render_points(p, matrix, x, y, 156)
                a, b, d = [int((matrix == code).sum()) for code in CODES]
                p.center(x+78, v+206, f"Direct  {a+b}    →    Paired  {d+b}", 11.25, INK, True)
                for j, n in enumerate([a, b, d]):
                    u = x + 16 + 52*j
                    p.mark(u, v+222, 3.6, COLORS[j], ["s", "o", "d"][j], [GOLDD, MID, TEAL][j], .42)
                    p.text(u+8, v+222, str(n), 11.2, MID)
                counts.append([a, b, d])
        assert counts == [[[14, 13, 4], [11, 66, 9]], [[7, 34, 14], [12, 81, 22]]][row]
        totals[case] = dict(columns=LABELS, hits=counts[0], alarms=counts[1],
                            reference_count=data["n_local"], window=data["xywh"])
    p.line(3, 493, 501, 493, RULE, .59)
    for j in range(3):
        x = [57, 220, 359][j]
        p.mark(x, 507, 4.1, COLORS[j], ["s", "o", "d"][j], [GOLDD, MID, TEAL][j], .42)
        p.text(x+11, 507, LABELS[j], 11.8, INK)
    p.finish()
    (A / "history.json").write_text(json.dumps(totals, indent=1), encoding="utf8")


if __name__ == "__main__":
    compare()

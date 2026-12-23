import cv2, numpy as np, itertools

def detect(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    raw = cv2.createLineSegmentDetector().detect(smooth)[0]
    if raw is None:
        return (None, [])
    seg = []
    for a in raw[:, 0]:
        p, q = (a[:2].astype(float), a[2:].astype(float))
        length = np.linalg.norm(q - p)
        if 70 < length < 270:
            d = (q - p) / length
            if d[0] < 0:
                d = -d
            seg.append((p, q, d, length))
    gradient = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    edge = cv2.Canny(smooth, 30, 80)
    distance = cv2.distanceTransform(255 - edge, cv2.DIST_L2, 3)
    out = []
    for a, b in itertools.combinations(seg, 2):
        p, q, d, la = a
        u, v, e, lb = b
        if abs(np.dot(d, e)) < 0.995:
            continue
        n = np.array([-d[1], d[0]])
        offset = abs(np.dot((u + v - p - q) / 2, n))
        s0 = max(min(p @ d, q @ d), min(u @ d, v @ d))
        s1 = min(max(p @ d, q @ d), max(u @ d, v @ d))
        length = s1 - s0
        long, short = (max(offset, length), min(offset, length))
        if not (100 < long < 250 and 65 < short < 180 and (1.05 < long / short < 2.0)):
            continue
        c1 = (p + q) @ n / 2
        c2 = (u + v) @ n / 2
        corners = np.array([d * s0 + n * c1, d * s1 + n * c1, d * s1 + n * c2, d * s0 + n * c2])
        center = corners.mean(axis=0)
        x, y = map(int, center)
        if not (15 < x < 625 and 15 < y < 465):
            continue
        patch = hsv[y - 10:y + 10, x - 10:x + 10]
        h, s, val = np.median(patch.reshape(-1, 3), axis=0)
        if not (3 < h < 42 and 22 < s < 190 and (val > 70)):
            continue
        per = np.concatenate([corners[i][None, :] * (1 - np.linspace(0, 1, 30)[:, None]) + corners[(i + 1) % 4][None, :] * np.linspace(0, 1, 30)[:, None] for i in range(4)])
        ix = np.clip(per[:, 0].astype(int), 0, 639)
        iy = np.clip(per[:, 1].astype(int), 0, 479)
        support = np.mean(distance[iy, ix] < 3.5)
        if support < 0.6:
            continue
        interior = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(interior, corners.astype(int), 255)
        interior = cv2.erode(interior, np.ones((11, 11), np.uint8))
        pixels = gradient[interior > 0]
        ratio = float(np.mean(gradient[iy, ix]) / (5 + np.mean(pixels))) if len(pixels) else 0
        if ratio < 2.5:
            continue
        score = float(support - 0.12 * abs(np.log(long / 170)) - 0.1 * abs(np.log(short / 115)))
        out.append(dict(score=score, center_pixel=center.tolist(), corners=corners.tolist(), support=float(support), edge_interior_ratio=ratio))
    return (max(out, key=lambda x: x['score']) if out else None, out)

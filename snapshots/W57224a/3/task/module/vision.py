import cv2, numpy as np
F = 640 * 15.0 / 20.955
BASE_R = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
BASE_T = np.array([0.5, -0.43, 0.75])

def base(world):
    return BASE_R.T @ (np.asarray(world) - BASE_T)

def world(p):
    return BASE_R @ np.asarray(p) + BASE_T

def _orange_blob(image, previous=None, radius=None):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([4, 190, 90]), np.array([28, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if not 90 < area < 9500:
            continue
        (u, v), rp = cv2.minEnclosingCircle(c)
        fill = area / (np.pi * rp * rp)
        if not (5 < rp < 60 and fill > 0.65 and (20 < u < 620) and (15 < v < 465)):
            continue
        r = rp * 1.05 / (F + rp) if radius is None else radius
        depth = 1.05 - r if radius is None else r * F / rp
        W = np.array([(u - 320) * depth / F, -(v - 240) * depth / F, 1.8 - depth])
        C = base(W)
        if not 0.72 < W[2] < 1.5:
            continue
        distance = 0.0 if previous is None else np.linalg.norm(C - previous)
        score = fill - 0.5 * distance
        out.append((score, C, float(r), [u, v, rp], float(fill)))
    if not out:
        return None
    _, C, r, pix, fill = max(out, key=lambda z: z[0])
    return dict(center=C, radius=r, pixel=pix, fill=fill, uncertainty=0.012 if radius is None else 0.025)

def box(image, ball=None):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    masks = [cv2.Canny(gray, 60, 130), cv2.inRange(hsv, np.array([0, 0, 105]), np.array([42, 150, 255]))]
    out = []
    for kind, mask in enumerate(masks):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if not 5500 < area < 48000:
                continue
            rect = cv2.minAreaRect(c)
            (u, v), (w, h), angle = rect
            long, short = (max(w, h), min(w, h))
            fill = area / max(1, w * h)
            if not (135 < long < 245 and 85 < short < 180 and (1.1 < long / short < 1.95) and (fill > 0.66)):
                continue
            xm, ym = (int(u), int(v))
            patch = hsv[max(0, ym - 20):min(480, ym + 20), max(0, xm - 25):min(640, xm + 25)]
            if patch.size < 60:
                continue
            hue, sat, value = np.median(patch.reshape(-1, 3), axis=0)
            if not (hue < 43 and sat > 22 and (value > 90)):
                continue
            size_error = abs(np.log(long / 196.0)) + abs(np.log(short / 136.0))
            depth = 0.9
            C = base([(u - 320) * depth / F, -(v - 240) * depth / F, 0.9])
            near = 0.0 if ball is None else np.linalg.norm(C[:2] - ball[:2])
            score = fill - 0.4 * size_error - 0.15 * near
            out.append((score, C, cv2.boxPoints(rect).tolist(), area, fill, kind))
    if not out:
        return None
    score, C, corners, area, fill, kind = max(out, key=lambda x: x[0])
    if score < 0.35:
        return None
    return dict(center=C, corners=corners, area=area, uncertainty=0.04, fill=fill, source='partial_oriented_box_appearance_prior')

def orange_edges(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (5, 5), 1)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude = np.hypot(gx, gy)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 16, param1=90, param2=18, minRadius=8, maxRadius=100)
    if circles is None:
        return []
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    cx = np.cos(angles)
    cy = np.sin(angles)
    out = []
    for u, v, r in circles[0]:
        inside = np.hypot(xx - u, yy - v) < 0.6 * r
        h, s, value = np.median(hsv[inside], axis=0)
        if not 4 < h < 28 or s < 170 or value < 80:
            continue
        radial = []
        strength = []
        for scale in (0.92, 1.0, 1.08):
            x = np.clip(np.rint(u + r * scale * cx).astype(int), 0, image.shape[1] - 1)
            y = np.clip(np.rint(v + r * scale * cy).astype(int), 0, image.shape[0] - 1)
            dot = abs(gx[y, x] * cx + gy[y, x] * cy)
            radial.append((dot > 25) & (dot > 0.8 * magnitude[y, x]))
            strength.append(magnitude[y, x])
        coverage = float(np.mean(np.any(radial, axis=0)))
        contrast = float(np.median(np.max(strength, axis=0)) / (5 + np.mean(magnitude[inside])))
        if coverage >= 0.85 and contrast >= 1.7:
            out.append(([float(u), float(v), float(r)], coverage))
    return out

def circle_candidates(image, K=None, dist=None, edges=False):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    out = []
    for saturation in (170, 205):
        mask = cv2.inRange(hsv, np.array([4, saturation, 80]), np.array([28, 255, 255]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if not 45 < area < 110000:
                continue
            (u, v), r = cv2.minEnclosingCircle(c)
            fill = area / (np.pi * r * r)
            if not 3 < r < 180 or fill < 0.65:
                continue
            if any((np.linalg.norm(np.array([u, v]) - np.array(x[0][:2])) < 4 for x in out)):
                continue
            if K is None:
                ray = np.array([(u - 320) / F, -(v - 240) / F, -1.0])
                ray /= np.linalg.norm(ray)
                alpha = np.arctan(r / F)
            else:
                pix = np.array([[u, v], [u - r, v], [u + r, v], [u, v - r], [u, v + r]], float)
                rays = cv2.fisheye.undistortPoints(pix.reshape(1, -1, 2), K, dist).reshape(-1, 2)
                rays = np.c_[rays, np.ones(5)]
                rays /= np.linalg.norm(rays, axis=1)[:, None]
                ray = rays[0]
                alpha = np.median(np.arccos(np.clip(rays[1:] @ ray, -1, 1)))
            out.append(([u, v, r], ray, float(alpha), float(fill)))
    if edges and K is not None and (not out):
        for (u, v, r), fill in orange_edges(image):
            pix = np.array([[u, v], [u - r, v], [u + r, v], [u, v - r], [u, v + r]], float)
            rays = cv2.fisheye.undistortPoints(pix.reshape(1, -1, 2), K, dist).reshape(-1, 2)
            rays = np.c_[rays, np.ones(5)]
            rays /= np.linalg.norm(rays, axis=1)[:, None]
            alpha = np.median(np.arccos(np.clip(rays[1:] @ rays[0], -1, 1)))
            out.append(([u, v, r], rays[0], float(alpha), fill))
    return sorted(out, key=lambda x: -x[3])[:10]

def multiview(obs, q, robot, calibration, previous):
    views = []
    for side, link in [('right', 'wrist_3_link'), ('left', 'L_arm_wrist_3_link')]:
        cal = calibration[side]
        T = robot.pose(q, link) @ np.array(cal['mount'])
        vv = []
        for pix, ray, alpha, fill in circle_candidates(obs.rgb['cam_wrist_' + side], np.array(cal['K']), np.array(cal['dist'])):
            vv.append((T[:3, 3], T[:3, :3] @ ray, alpha, fill, pix, 'wrist_' + side))
        views.append(vv)
    top = []
    for pix, ray, alpha, fill in circle_candidates(obs.rgb['cam_overhead']):
        top.append((base([0, 0, 1.8]), BASE_R.T @ ray, alpha, fill, pix, 'overhead'))
    views.append(top)
    out = []
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            for o1, d1, a1, f1, p1, c1 in views[i]:
                for o2, d2, a2, f2, p2, c2 in views[j]:
                    if np.linalg.norm(np.cross(d1, d2)) < 0.15:
                        continue
                    z = np.linalg.lstsq(np.c_[d1, -d2], o2 - o1, rcond=None)[0]
                    if min(z) < 0.05 or max(z) > 2.0:
                        continue
                    x1 = o1 + z[0] * d1
                    x2 = o2 + z[1] * d2
                    gap = np.linalg.norm(x1 - x2)
                    C = (x1 + x2) / 2
                    if gap > 0.035 or not -0.08 < C[2] < 0.8:
                        continue
                    radii = np.array([z[0] * np.sin(a1), z[1] * np.sin(a2)])
                    rad = np.mean(radii)
                    spread = abs(radii[0] - radii[1])
                    move = 0.0 if previous is None else np.linalg.norm(C - previous)
                    if not 0.025 < rad < 0.075 or spread > 0.025 or move > 0.2:
                        continue
                    score = gap + spread + 0.15 * move - 0.005 * (f1 + f2) + (0.005 if j == 2 else 0.0)
                    out.append((score, C, float(rad), float(gap), c1, c2, p1, p2))
    if not out:
        return None
    _, C, rad, gap, c1, c2, p1, p2 = min(out, key=lambda x: x[0])
    return dict(center=C, radius=rad, pixel=p1, uncertainty=0.015 + gap / 2, fill=1.0 - gap, source='triangulated_' + c1 + '_' + c2, ray_gap=gap)

def orange(image, previous=None, radius=None):
    found = _orange_blob(image, previous, radius)
    if found is not None:
        return found
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    detector = cv2.MSER_create(2, 90, 5000)
    detector.setMaxVariation(0.5)
    regions, _ = detector.detectRegions(gray)
    out = []
    for points in regions:
        hull = cv2.convexHull(points)
        if len(hull) < 5:
            continue
        area = cv2.contourArea(hull)
        (u, v), (a, b), angle = cv2.fitEllipse(hull)
        if not 90 < area < 5000 or min(a, b) < 24 or max(a, b) / min(a, b) > 1.3:
            continue
        fill = float(area / (np.pi * a * b / 4))
        if fill < 0.8:
            continue
        yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
        inner = (xx - u) ** 2 + (yy - v) ** 2 < (0.3 * min(a, b)) ** 2
        hue, saturation, value = np.median(hsv[inner], axis=0)
        if not 4 < hue < 28 or saturation < 170 or value < 80:
            continue
        rp = float(min(a, b) / 2)
        r = rp * 1.05 / (F + rp) if radius is None else radius
        depth = 1.05 - r if radius is None else r * F / rp
        C = base([(u - 320) * depth / F, -(v - 240) * depth / F, 1.8 - depth])
        move = 0.0 if previous is None else float(np.linalg.norm(C - previous))
        if not -0.08 < C[2] < 0.8 or move > 0.3:
            continue
        out.append((fill - 2 * move, C, r, [float(u), float(v), rp]))
    if not out:
        return None
    _, C, r, pix = max(out, key=lambda x: x[0])
    return dict(center=C, radius=r, pixel=pix, fill=1.0, uncertainty=0.05, source='orange_closed_gray_region')

def wrist_ball(image, T, K, dist, radius, previous, support_z=None):
    out = []
    proposals = circle_candidates(image, K, dist)
    edge_only = not proposals
    if edge_only and previous is not None:
        proposals = circle_candidates(image, K, dist, edges=True)
    for pix, ray, alpha, fill in proposals:
        if not 0.02 < alpha < 1.1:
            continue
        direction = T[:3, :3] @ ray
        C = T[:3, 3] + direction * radius / np.sin(alpha)
        if support_z is not None:
            if direction[2] >= -0.1:
                continue
            distance = (support_z + radius - T[2, 3]) / direction[2]
            if distance <= 0 or abs(distance * np.sin(alpha) - radius) > 0.2 * radius:
                continue
            C = T[:3, 3] + direction * distance
        if not -0.08 < C[2] < 0.7:
            continue
        delta = 0.0 if previous is None else np.linalg.norm(C - previous)
        if delta > 0.2:
            continue
        out.append((fill - 2 * delta, C, pix, fill))
    if not out:
        return None
    _, C, pix, fill = max(out, key=lambda x: x[0])
    source = ('supported_current_edge_bearing' if edge_only else 'supported_current_color_bearing') if support_z is not None else 'current_edge_silhouette' if edge_only else 'multi_threshold_wrist_silhouette'
    return dict(center=C, radius=radius, pixel=pix, uncertainty=0.025, fill=fill, source=source)

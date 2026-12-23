import numpy as np
BOUNDS = np.array([[0.08, -0.65], [1.03, 1.65]])
ROBOT_SUPPORT_BOUNDS = np.array([[-0.17, -0.4], [0.13, 1.4]])

def clip_polygon(poly, axis, bound, lower):
    if not len(poly):
        return poly
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        inside_a = a[axis] >= bound if lower else a[axis] <= bound
        inside_b = b[axis] >= bound if lower else b[axis] <= bound
        if inside_a:
            out.append(a)
        if inside_a != inside_b:
            u = (bound - a[axis]) / (b[axis] - a[axis])
            out.append(a + u * (b - a))
    return np.array(out).reshape(-1, 3)

def support_gap(vertices, faces, height, bounds=None):
    if bounds is None:
        return min(support_gap(vertices, faces, height, BOUNDS), support_gap(vertices, faces, 0.0, ROBOT_SUPPORT_BOUNDS))
    vertices = np.asarray(vertices, float)
    triangles = vertices[np.asarray(faces, int)]
    low = triangles[:, :, :2].min(1)
    high = triangles[:, :, :2].max(1)
    selected = np.flatnonzero(np.all(high >= bounds[0], axis=1) & np.all(low <= bounds[1], axis=1))
    minimum = float('inf')
    for i in selected:
        tri = triangles[i]
        if tri[:, 2].min() >= minimum:
            continue
        polygon = tri
        for axis in (0, 1):
            polygon = clip_polygon(polygon, axis, bounds[0, axis], True)
            polygon = clip_polygon(polygon, axis, bounds[1, axis], False)
        if len(polygon):
            minimum = min(minimum, float(polygon[:, 2].min()))
    return minimum - float(height)

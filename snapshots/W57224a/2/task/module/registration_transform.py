import numpy as np

def effective_translation(registration, camera_origin):
    rotation = np.asarray(registration['rotation'], float)
    origin = np.asarray(camera_origin, float)
    return np.asarray(registration['translation_m'], float) + origin - rotation @ origin

def transform(points, registration, camera_origin):
    return np.asarray(points) @ np.asarray(registration['rotation']).T + effective_translation(registration, camera_origin)

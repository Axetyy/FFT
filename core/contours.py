import cv2
import numpy as np

def load_image(path:str):
    """
    Loads an image with opencv from a path
    Args:
        path (str): path to the image
    Returns:
        np.ndarray: image as a numpy array
    """
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Not a readable image")
    if img.dtype == np.uint16:
        img = (img // 257).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        a = img[..., 3:4] / 255.0
        img = (img[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

def demo_image():
    img = np.full((600, 600), 255, np.uint8)
    cv2.circle(img, (300, 300), 220, 0, 4)
    for x in (220, 380):
        cv2.circle(img, (x, 230), 35, 0, -1)
    cv2.ellipse(img, (300, 350), (120, 80), 0, 10, 170, 0, 6)
    return img

def trace_edges(edges):
    """Turn 1-px edge pixels into polylines, each pixel visited once."""
    left = set(zip(*(a.tolist() for a in np.nonzero(edges)[::-1])))
    steps = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]

    def walk(p):
        path = []
        while True:
            for dx, dy in steps:
                q = (p[0] + dx, p[1] + dy)
                if q in left:
                    left.remove(q)
                    path.append(q)
                    p = q
                    break
            else:
                return path

    lines = []
    while left:
        start = left.pop()
        a, b = walk(start), walk(start)
        lines.append(np.array(a[::-1] + [start] + b, float))
    return lines


def canny_lines(img,detail=0.5,min_len=25,size=600):
    s = size / max(img.shape)
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    img = cv2.bilateralFilter(img, 9, 60, 9)
    high = 250 - 200 * detail
    edges = cv2.Canny(img, high * 0.4, high, L2gradient=True)
    return [l for l in trace_edges(edges) if len(l) >= min_len]

def join_lines(lines, n):
    """
    Chain lines (nearest end first)
    Args:
        lines (list): list of lines to join
        n (int): number of points to return
    Returns:
        tuple: (complex points, pen mask)
    """

    if not lines:
        raise ValueError("No lines found: raise detail or lower min length")
    
    starts = np.array([l[0] for l in lines])
    ends = np.array([l[-1] for l in lines])
    used = np.zeros(len(lines), bool)
    k = max(range(len(lines)), key=lambda i: len(lines[i]))
    used[k] = True
    ordered = [lines[k]]
    for _ in range(len(lines) - 1):
        tip = ordered[-1][-1]
        ds = ((starts - tip) ** 2).sum(1)
        de = ((ends - tip) ** 2).sum(1)
        d = np.where(used, np.inf, np.minimum(ds, de))
        k = int(np.argmin(d))
        used[k] = True
        ordered.append(lines[k] if ds[k] <= de[k] else lines[k][::-1])

    p = np.vstack(ordered + [ordered[0][:1]])
    down = np.ones(len(p) - 1, bool)
    down[np.cumsum([len(l) for l in ordered]) - 1] = False
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.linspace(0, s[-1], n, endpoint=False)
    z = np.interp(u, s, p[:, 0]) + 1j * np.interp(u, s, p[:, 1])
    
    return z, down[np.searchsorted(s, u, side="right") - 1]
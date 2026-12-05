"""Find early, crossing and late views on the camera tracks of one matched bottle."""

from dataclasses import dataclass

import cv2
from PIL import Image

if __package__:
    from ..pipeline_config import VIDEO_CAMERAS
else:
    from pipeline_config import VIDEO_CAMERAS


class TrackingCapture:
    """Decode short forward gaps without repeatedly seeking back to a video keyframe."""

    def __init__(self, capture):
        self.capture = capture
        self.next_frame = None

    def get(self, prop):
        return self.capture.get(prop)

    def set(self, prop, frame):
        if prop != cv2.CAP_PROP_POS_FRAMES:
            raise ValueError("TrackingCapture supports seeking by frame only")
        if self.next_frame is not None and 0 <= frame - self.next_frame <= 24:
            while self.next_frame < frame:
                if not self.capture.grab():
                    self.next_frame = None
                    break
                self.next_frame += 1
            if self.next_frame == frame:
                return True
        ok = self.capture.set(prop, frame)
        self.next_frame = frame if ok else None
        return ok

    def read(self):
        ok, image = self.capture.read()
        if ok and self.next_frame is not None:
            self.next_frame += 1
        else:
            self.next_frame = None
        return ok, image


@dataclass
class PassageFrames:
    """Synchronized camera tracks and the half-open clip bounds for a single passage."""

    captures: list
    groups: list
    crossings: list
    offsets: list
    start: int
    end: int
    fps: float

    def at(self, position, *, examined=None):
        return position_crops(position, self.captures, self.groups, self.crossings, self.offsets,
                              self.start, self.end, candidate_frames=examined)


def _side_candidates(group, position, crossing, width, start, end):
    if width <= 0 or group.empty:
        return []
    group = group.sort_values("frame")
    progress = (group.x1 + group.x2) / (2 * width)
    # A matched track always starts upstream of the middle line.
    if progress.iloc[0] > .5:
        progress = 1 - progress
    target = .30 if position == "early" else .70
    on_side = group.frame < crossing if position == "early" else group.frame > crossing
    eligible = progress[on_side & (group.frame >= start) & (group.frame < end)
                        & ((progress - target).abs() <= .05 + 1e-10)
                        & ~group.frame.duplicated(keep=False)
                        & (group.x2 > group.x1) & (group.y2 > group.y1)]
    if eligible.empty:
        return []
    # Try the center and both sides of the band. Ties use the earliest frame.
    indices = dict.fromkeys((eligible - goal).abs().idxmin() for goal in (target, target-.04, target+.04))
    return group.loc[list(indices)].itertuples(index=False)


def _read_box(capture, row):
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(row.frame)):
        return None
    readable, frame = capture.read()
    if not readable:
        return None
    height, width = frame.shape[:2]
    x1, y1 = max(0, int(row.x1)), max(0, int(row.y1))
    x2, y2 = min(width, int(row.x2)), min(height, int(row.y2))
    if x2 <= x1 or y2 <= y1:
        return None
    rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    return rgb, {"frame": int(row.frame), "track_id": int(row.track_id), "box": [x1, y1, x2, y2]}


def _sharpness(candidate):
    rgb, _ = candidate
    h, w = rgb.shape[:2]
    # Normalize the upper bottle area where the stamp and lettering are located.
    upper = rgb[int(.08*h):int(.67*h), int(.15*w):int(.85*w)]
    if not upper.size:
        return 0.0
    scaled = cv2.resize(upper, (224, 160), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(scaled, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def position_crops(position, captures, groups, observations, offsets, start, end, *, candidate_frames=None):
    """Return one usable crop per camera, preserving the crossing for the middle view."""
    if position not in ("early", "middle", "late"):
        raise ValueError(f"Unknown track position: {position}")
    crops, boxes = {}, {}
    for (index, _, crossing), group in zip(observations, groups, strict=True):
        capture = captures[index]
        camera = VIDEO_CAMERAS[index]
        if position == "middle":
            matched = group[group.frame == crossing]
            rows = matched.itertuples(index=False) if len(matched) == 1 else ()
        else:
            width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            rows = _side_candidates(group, position, crossing, width, start + offsets[index], end + offsets[index])
        candidates = []
        for row in rows:
            if candidate_frames is not None:
                candidate_frames.setdefault(camera, []).append(int(row.frame))
            sample = _read_box(capture, row)
            if sample is not None:
                candidates.append(sample)
        if candidates:
            rgb, boxes[camera] = candidates[0] if len(candidates) == 1 else max(candidates, key=_sharpness)
            crops[camera] = Image.fromarray(rgb)
    return crops, boxes

"""
Track System for GP Car Racing

Tracks are defined as centerlines (list of points) with a width.
The system automatically generates:
- Inner and outer boundaries
- Checkpoints for progress tracking
- Visual rendering data

Based on Ebner & Tiede's paper: cars should be trained on multiple
tracks to prevent overfitting.
"""

import math
import numpy as np
from typing import List, Tuple, Optional

# Type aliases
Point = Tuple[float, float]


def normalize(v: Tuple[float, float]) -> Tuple[float, float]:
    """Normalize a 2D vector."""
    length = math.sqrt(v[0]**2 + v[1]**2)
    if length < 1e-10:
        return (0.0, 0.0)
    return (v[0] / length, v[1] / length)


def perpendicular(v: Tuple[float, float]) -> Tuple[float, float]:
    """Get perpendicular vector (rotate 90 degrees)."""
    return (-v[1], v[0])


def lerp_points(p1: Point, p2: Point, t: float) -> Point:
    """Linear interpolation between two points."""
    return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))


def generate_smooth_centerline(control_points: List[Point],
                                points_per_segment: int = 8) -> List[Point]:
    """
    Generate a smooth centerline using Catmull-Rom spline interpolation.
    This creates a smooth curve passing through all control points.
    """
    if len(control_points) < 2:
        return control_points

    # For closed tracks, wrap around
    extended = [control_points[-1]] + control_points + [control_points[0], control_points[1]]

    result = []
    for i in range(1, len(extended) - 2):
        p0, p1, p2, p3 = extended[i-1], extended[i], extended[i+1], extended[i+2]

        for t_idx in range(points_per_segment):
            t = t_idx / points_per_segment

            # Catmull-Rom spline formula
            t2 = t * t
            t3 = t2 * t

            x = 0.5 * ((2 * p1[0]) +
                       (-p0[0] + p2[0]) * t +
                       (2*p0[0] - 5*p1[0] + 4*p2[0] - p3[0]) * t2 +
                       (-p0[0] + 3*p1[0] - 3*p2[0] + p3[0]) * t3)

            y = 0.5 * ((2 * p1[1]) +
                       (-p0[1] + p2[1]) * t +
                       (2*p0[1] - 5*p1[1] + 4*p2[1] - p3[1]) * t2 +
                       (-p0[1] + 3*p1[1] - 3*p2[1] + p3[1]) * t3)

            result.append((x, y))

    return result


class Track:
    """
    A race track defined by a centerline with automatic boundary generation.

    Attributes:
        name: Track identifier
        centerline: List of (x, y) points defining track center
        width: Track width in pixels
        inner_boundary: Points defining inner edge
        outer_boundary: Points defining outer edge
        checkpoints: List of checkpoint gates for progress tracking
        start_pos: Starting position (x, y)
        start_angle: Starting angle in degrees (0 = right, 90 = down)
        total_length: Total track length in pixels
    """

    def __init__(self,
                 name: str,
                 control_points: List[Point],
                 width: float = 80,
                 start_pos: Optional[Point] = None,
                 start_angle: float = 0,
                 smooth: bool = True):
        """
        Initialize a track.

        Args:
            name: Track name
            control_points: Key points defining track shape
            width: Track width in pixels
            start_pos: Starting position (defaults to first centerline point)
            start_angle: Starting angle in degrees
            smooth: If True, smooth the centerline using splines
        """
        self.name = name
        self.width = width
        self.half_width = width / 2

        # Generate smooth centerline from control points
        if smooth and len(control_points) > 3:
            self.centerline = generate_smooth_centerline(control_points)
        else:
            self.centerline = list(control_points)

        # Generate boundaries
        self.inner_boundary, self.outer_boundary = self._generate_boundaries()

        # Generate checkpoints (every N centerline points)
        self.checkpoints = self._generate_checkpoints(checkpoint_interval=10)

        # Starting position and angle
        self.start_pos = start_pos if start_pos else self.centerline[0]
        self.start_angle = start_angle

        # Calculate total track length
        self.total_length = self._calculate_length()

        # Precompute cumulative distances for progress calculation
        self._cumulative_distances = self._compute_cumulative_distances()

        # Pre-compute numpy array of centerline for fast is_on_track checks
        self._centerline_np = np.array(self.centerline)
        self._half_width_sq = self.half_width ** 2

    def _generate_boundaries(self) -> Tuple[List[Point], List[Point]]:
        """Generate inner and outer track boundaries from centerline."""
        inner = []
        outer = []
        n = len(self.centerline)

        for i in range(n):
            # Get current point and neighbors for direction calculation
            curr = self.centerline[i]
            prev = self.centerline[(i - 1) % n]
            next_pt = self.centerline[(i + 1) % n]

            # Calculate tangent direction (average of incoming and outgoing)
            dir_in = normalize((curr[0] - prev[0], curr[1] - prev[1]))
            dir_out = normalize((next_pt[0] - curr[0], next_pt[1] - curr[1]))

            # Average direction
            avg_dir = normalize((dir_in[0] + dir_out[0], dir_in[1] + dir_out[1]))

            # Handle zero direction (shouldn't happen with valid tracks)
            if avg_dir == (0.0, 0.0):
                avg_dir = dir_out if dir_out != (0.0, 0.0) else (1.0, 0.0)

            # Perpendicular direction
            perp = perpendicular(avg_dir)

            # Generate inner and outer points
            inner.append((curr[0] + perp[0] * self.half_width,
                         curr[1] + perp[1] * self.half_width))
            outer.append((curr[0] - perp[0] * self.half_width,
                         curr[1] - perp[1] * self.half_width))

        return inner, outer

    def _generate_checkpoints(self, checkpoint_interval: int = 10) -> List[Tuple[Point, Point]]:
        """
        Generate checkpoint gates perpendicular to the track.
        Each checkpoint is a line segment (inner_point, outer_point).
        """
        checkpoints = []
        n = len(self.centerline)

        for i in range(0, n, checkpoint_interval):
            # Get corresponding inner and outer boundary points
            inner_pt = self.inner_boundary[i]
            outer_pt = self.outer_boundary[i]
            checkpoints.append((inner_pt, outer_pt, i))  # Include index for ordering

        return checkpoints

    def _calculate_length(self) -> float:
        """Calculate total track length along centerline."""
        total = 0.0
        n = len(self.centerline)
        for i in range(n):
            p1 = self.centerline[i]
            p2 = self.centerline[(i + 1) % n]
            total += math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
        return total

    def _compute_cumulative_distances(self) -> List[float]:
        """Precompute cumulative distances along centerline for progress calculation."""
        distances = [0.0]
        for i in range(1, len(self.centerline)):
            p1 = self.centerline[i - 1]
            p2 = self.centerline[i]
            dist = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            distances.append(distances[-1] + dist)
        return distances

    def get_progress(self, position: Point) -> Tuple[float, int]:
        """
        Calculate progress along track (0.0 to 1.0) and nearest centerline index.

        Args:
            position: Car position (x, y)

        Returns:
            (progress_ratio, nearest_centerline_index)
        """
        # Find nearest centerline point
        min_dist = float('inf')
        nearest_idx = 0

        for i, cp in enumerate(self.centerline):
            dist = (position[0] - cp[0])**2 + (position[1] - cp[1])**2
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i

        # Calculate progress as ratio of total length
        progress = self._cumulative_distances[nearest_idx] / self.total_length

        return progress, nearest_idx

    def is_on_track(self, position: Point) -> bool:
        """
        Check if a position is on the track (between inner and outer boundaries).
        Uses distance to nearest centerline point.

        Optimized: Uses pre-computed numpy array for fast vectorized distance calculation.
        """
        # Vectorized distance calculation using pre-computed centerline array
        diff = self._centerline_np - position
        dist_sq = diff[:, 0]**2 + diff[:, 1]**2
        min_dist_sq = np.min(dist_sq)

        # Check if within track width (using pre-computed squared value)
        return min_dist_sq <= self._half_width_sq

    def distance_to_boundary(self, position: Point, angle: float) -> float:
        """
        Cast a ray from position at given angle, return distance to track boundary.
        Used for car sensors.

        Args:
            position: Starting point (x, y)
            angle: Ray angle in radians

        Returns:
            Distance to boundary (max 200 pixels)
        """
        max_distance = 200
        step = 3  # Ray marching step size

        # Ray direction
        dx = math.cos(angle)
        dy = math.sin(angle)

        # March along ray
        for dist in range(0, max_distance, step):
            test_x = position[0] + dx * dist
            test_y = position[1] + dy * dist

            if not self.is_on_track((test_x, test_y)):
                return dist

        return max_distance

    def get_direction_at(self, index: int) -> float:
        """Get track direction (angle in radians) at centerline index."""
        n = len(self.centerline)
        curr = self.centerline[index]
        next_pt = self.centerline[(index + 1) % n]

        return math.atan2(next_pt[1] - curr[1], next_pt[0] - curr[0])


# =============================================================================
# TRACK DEFINITIONS
# Following Ebner & Tiede: Use multiple tracks to prevent overfitting
# =============================================================================

def create_oval_track(center: Point = (450, 325),
                      rx: float = 350,
                      ry: float = 200,
                      num_points: int = 24) -> List[Point]:
    """Create an oval/elliptical track."""
    points = []
    for i in range(num_points):
        angle = 2 * math.pi * i / num_points
        x = center[0] + rx * math.cos(angle)
        y = center[1] + ry * math.sin(angle)
        points.append((x, y))
    return points


def create_track_with_chicane(width: int = 900, height: int = 650) -> List[Point]:
    """Create a track with S-curves (chicane)."""
    return [
        (150, 550),   # Start - bottom left
        (400, 550),   # Bottom straight
        (600, 500),   # Chicane entry
        (650, 400),   # Chicane middle
        (600, 300),   # Chicane exit
        (700, 200),   # Top right approach
        (750, 150),   # Top right corner
        (700, 100),   # Top edge
        (400, 100),   # Top straight
        (200, 150),   # Top left corner
        (100, 250),   # Left side upper
        (100, 450),   # Left side lower
    ]


def create_left_turn_track(width: int = 900, height: int = 650) -> List[Point]:
    """Track starting with a straight then LEFT turn - simple rounded rectangle."""
    return [
        # Start on right side, going up
        (750, 500),   # Start position (bottom right)
        (750, 350),   # Right side going up
        (700, 200),   # Top right corner entry
        (600, 130),   # Top right corner
        (450, 100),   # Top straight
        (250, 100),   # Continue top
        (150, 130),   # Top left corner
        (100, 200),   # Top left corner exit
        (100, 400),   # Left side going down
        (150, 520),   # Bottom left corner
        (250, 570),   # Bottom left corner exit
        (450, 580),   # Bottom straight
        (600, 570),   # Bottom right corner entry
        (700, 520),   # Bottom right corner
    ]


def create_right_turn_track(width: int = 900, height: int = 650) -> List[Point]:
    """Track starting with a straight then RIGHT turn - simple rounded rectangle."""
    return [
        # Start on right side, going down
        (750, 150),   # Start position (top right)
        (750, 300),   # Right side going down
        (700, 450),   # Bottom right corner entry
        (600, 520),   # Bottom right corner
        (450, 550),   # Bottom straight
        (250, 550),   # Continue bottom
        (150, 520),   # Bottom left corner
        (100, 450),   # Bottom left corner exit
        (100, 250),   # Left side going up
        (150, 130),   # Top left corner
        (250, 80),    # Top left corner exit
        (450, 70),    # Top straight
        (600, 80),    # Top right corner entry
        (700, 130),   # Top right corner
    ]


def create_complex_track(width: int = 900, height: int = 650) -> List[Point]:
    """Complex track with varying turn radii."""
    return [
        (100, 500),   # Start - bottom left
        (250, 550),   # Bottom
        (450, 550),   # Bottom straight
        (650, 500),   # Approach right turns
        (750, 400),   # Right side - wide turn
        (800, 300),   # Continue right
        (780, 200),   # Upper right
        (700, 120),   # Top right - tight turn
        (550, 100),   # Top straight
        (350, 100),   # Continue top
        (200, 120),   # Upper left
        (120, 200),   # Left - medium turn
        (80, 300),    # Down left
        (80, 400),    # Continue down
    ]


def create_figure_eight(center: Point = (450, 325),
                        size: float = 200) -> List[Point]:
    """Create a figure-8 track (crosses itself - advanced)."""
    points = []
    num_points = 32

    for i in range(num_points):
        t = 2 * math.pi * i / num_points
        # Lemniscate (figure-8) parametric equations
        scale = size / (1 + math.sin(t)**2)
        x = center[0] + scale * math.cos(t)
        y = center[1] + scale * math.sin(t) * math.cos(t)
        points.append((x, y))

    return points


# =============================================================================
# PRE-DEFINED TRACKS
# =============================================================================

TRACK_DEFINITIONS = {
    "oval": {
        "control_points": create_oval_track(),
        "width": 90,
        "start_angle": 90,  # Pointing down (track goes clockwise)
        "description": "Simple oval - baseline track"
    },
    "left_turn": {
        "control_points": create_left_turn_track(),
        "width": 80,
        "start_angle": -90,  # Pointing up (first turn will be LEFT)
        "description": "Straight start with left turn"
    },
    "right_turn": {
        "control_points": create_right_turn_track(),
        "width": 80,
        "start_angle": 90,  # Pointing down (first turn will be RIGHT)
        "description": "Straight start with right turn"
    },
    "chicane": {
        "control_points": create_track_with_chicane(),
        "width": 75,
        "start_angle": 0,  # Pointing right
        "description": "Track with S-curves (chicane)"
    },
    "complex": {
        "control_points": create_complex_track(),
        "width": 70,
        "start_angle": 45,  # Pointing diagonal
        "description": "Complex track with varying turn radii"
    }
}


def get_track(name: str) -> Track:
    """Get a track by name."""
    if name not in TRACK_DEFINITIONS:
        raise ValueError(f"Unknown track: {name}. Available: {list(TRACK_DEFINITIONS.keys())}")

    defn = TRACK_DEFINITIONS[name]
    control_points = defn["control_points"]

    # Start position is first control point
    start_pos = control_points[0]

    return Track(
        name=name,
        control_points=control_points,
        width=defn["width"],
        start_pos=start_pos,
        start_angle=defn["start_angle"]
    )


def get_all_tracks() -> List[Track]:
    """Get all defined tracks for training."""
    return [get_track(name) for name in TRACK_DEFINITIONS.keys()]


# For convenience
TRACKS = list(TRACK_DEFINITIONS.keys())


if __name__ == "__main__":
    # Test track creation
    print("Testing track system...")

    for name in TRACKS:
        track = get_track(name)
        print(f"\n{track.name}:")
        print(f"  Centerline points: {len(track.centerline)}")
        print(f"  Width: {track.width}")
        print(f"  Total length: {track.total_length:.1f} pixels")
        print(f"  Checkpoints: {len(track.checkpoints)}")
        print(f"  Start: {track.start_pos}, angle: {track.start_angle}°")

        # Test progress calculation
        progress, idx = track.get_progress(track.start_pos)
        print(f"  Progress at start: {progress:.2%}")

        # Test on-track detection
        on_track = track.is_on_track(track.start_pos)
        print(f"  Start position on track: {on_track}")

    print("\nAll tracks created successfully!")

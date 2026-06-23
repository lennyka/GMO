"""
Car Physics and Sensors for GP Car Racing.

This module implements:
- Car physics (position, velocity, acceleration, turning)
- Distance sensors (raycasting to detect track boundaries)
- Collision detection

The car is controlled by two outputs from the GP trees:
- Steering: [-1, 1] where -1 = full left, +1 = full right
- Throttle: [-1, 1] where -1 = full brake, +1 = full accelerate

Sensor layout (based on Ebner & Tiede paper):

           S4 (front)
          / | \
        S3  |  S5
       /    |    \
     S2     |     S6
     |      |      |
    S1      |      S7
     |      |      |
    S0    (car)    S8
  (left)         (right)
"""

import math
from typing import Dict, Tuple, List
from dataclasses import dataclass

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    CAR_MAX_SPEED, CAR_ACCELERATION, CAR_BRAKE_POWER, CAR_FRICTION,
    CAR_TURN_RATE, CAR_WIDTH, CAR_LENGTH,
    NUM_SENSORS, SENSOR_ANGLES, MAX_SENSOR_DISTANCE, SENSOR_STEP
)


@dataclass
class Car:
    """
    A car with physics and sensors.

    Attributes:
        x, y: Position in pixels
        angle: Heading in degrees (0 = right, 90 = down, etc.)
        velocity: Current speed (pixels per frame)
        alive: Whether the car is still active (not crashed)
    """
    # Position and orientation
    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0  # Degrees, 0 = pointing right

    # Physics state
    velocity: float = 0.0

    # Status
    alive: bool = True

    # Cached sensor readings (updated each frame)
    sensor_distances: List[float] = None

    def __post_init__(self):
        """Initialize sensor distances list."""
        if self.sensor_distances is None:
            self.sensor_distances = [MAX_SENSOR_DISTANCE] * NUM_SENSORS

    def reset(self, start_pos: Tuple[float, float], start_angle: float):
        """
        Reset car to starting position.

        Args:
            start_pos: (x, y) starting position
            start_angle: Starting angle in degrees
        """
        self.x, self.y = start_pos
        self.angle = start_angle
        self.velocity = 0.0
        self.alive = True
        self.sensor_distances = [MAX_SENSOR_DISTANCE] * NUM_SENSORS

    def update(self, steering: float, throttle: float, brake: float = 0.0):
        """
        Update car physics based on control inputs.

        Args:
            steering: Steering command [-1, 1] (left to right)
            throttle: Throttle command [0, 1] (gas pedal)
            brake: Brake command [0, 1] (brake pedal)
        """
        if not self.alive:
            return

        # =====================================================================
        # 1. APPLY THROTTLE AND BRAKE (separate controls)
        # =====================================================================
        # Apply throttle (acceleration)
        if throttle > 0:
            self.velocity += throttle * CAR_ACCELERATION

        # Apply brake (deceleration) - stronger effect than acceleration
        if brake > 0:
            self.velocity -= brake * CAR_BRAKE_POWER

        # Apply friction (drag)
        self.velocity *= CAR_FRICTION

        # Clamp velocity to valid range (no reverse)
        self.velocity = max(0.0, min(CAR_MAX_SPEED, self.velocity))

        # =====================================================================
        # 2. APPLY STEERING
        # Only turn if moving (can't turn while stationary)
        # Turn rate is proportional to speed for more realistic physics
        # =====================================================================
        if self.velocity > 0.1:
            # Scale turn rate by velocity (slower turning at low speeds)
            speed_factor = min(1.0, self.velocity / (CAR_MAX_SPEED * 0.5))
            turn_amount = steering * CAR_TURN_RATE * speed_factor
            self.angle += turn_amount

        # Keep angle in [0, 360) range
        self.angle = self.angle % 360

        # =====================================================================
        # 3. UPDATE POSITION
        # Move in the direction the car is facing
        # =====================================================================
        angle_rad = math.radians(self.angle)
        self.x += self.velocity * math.cos(angle_rad)
        self.y += self.velocity * math.sin(angle_rad)

    def update_sensors(self, track) -> List[float]:
        """
        Update all sensor readings using raycasting.

        Each sensor casts a ray from the car's position at a specific angle
        and measures the distance to the track boundary.

        Args:
            track: The Track object to sense

        Returns:
            List of sensor distances (normalized to [0, 1])
        """
        if not self.alive:
            return [0.0] * NUM_SENSORS

        for i, sensor_angle_offset in enumerate(SENSOR_ANGLES):
            # Calculate absolute angle for this sensor
            # The sensor angles are relative to the car's heading
            absolute_angle = self.angle + sensor_angle_offset
            angle_rad = math.radians(absolute_angle)

            # Cast ray and find distance to boundary
            distance = self._cast_ray(track, angle_rad)
            self.sensor_distances[i] = distance

        return self.sensor_distances

    def _cast_ray(self, track, angle_rad: float) -> float:
        """
        Cast a ray from car position and find distance to track boundary.

        Uses ray marching: step along the ray until we hit the boundary.

        Args:
            track: The Track object
            angle_rad: Ray direction in radians

        Returns:
            Distance to boundary in pixels (max MAX_SENSOR_DISTANCE)
        """
        # Ray direction
        dx = math.cos(angle_rad)
        dy = math.sin(angle_rad)

        # March along ray
        for distance in range(0, MAX_SENSOR_DISTANCE, SENSOR_STEP):
            test_x = self.x + dx * distance
            test_y = self.y + dy * distance

            # Check if this point is off the track
            if not track.is_on_track((test_x, test_y)):
                return float(distance)

        return float(MAX_SENSOR_DISTANCE)

    def get_sensor_data(self, track) -> Dict[str, float]:
        """
        Get all sensor data as a dictionary for GP tree evaluation.

        This is the interface between the car and the GP controller.
        All values are normalized to [0, 1] for easier tree evolution.

        Args:
            track: The Track object to sense

        Returns:
            Dictionary with sensor names and normalized values:
            - "S0" through "S8": Distance sensors (0 = very close, 1 = far)
            - "SPEED": Current speed (0 = stopped, 1 = max speed)
        """
        # Update sensor readings
        self.update_sensors(track)

        # Create dictionary with normalized values
        sensor_data = {}

        # Add distance sensors (normalized to [0, 1])
        for i, distance in enumerate(self.sensor_distances):
            normalized = distance / MAX_SENSOR_DISTANCE
            sensor_data[f"S{i}"] = normalized

        # Add speed sensor (normalized to [0, 1])
        sensor_data["SPEED"] = self.velocity / CAR_MAX_SPEED

        return sensor_data

    def check_collision(self, track) -> bool:
        """
        Check if the car has collided (gone off track).

        Args:
            track: The Track object

        Returns:
            True if car is off track (collision), False otherwise
        """
        if not track.is_on_track((self.x, self.y)):
            self.alive = False
            return True
        return False

    def get_position(self) -> Tuple[float, float]:
        """Get current position."""
        return (self.x, self.y)

    def get_corners(self) -> List[Tuple[float, float]]:
        """
        Get the four corners of the car for collision detection and drawing.

        Returns:
            List of (x, y) tuples for each corner
        """
        angle_rad = math.radians(self.angle)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        # Half dimensions
        hw = CAR_WIDTH / 2
        hl = CAR_LENGTH / 2

        # Calculate corners (front-left, front-right, back-right, back-left)
        corners = [
            (self.x + hl * cos_a - hw * sin_a, self.y + hl * sin_a + hw * cos_a),  # Front-left
            (self.x + hl * cos_a + hw * sin_a, self.y + hl * sin_a - hw * cos_a),  # Front-right
            (self.x - hl * cos_a + hw * sin_a, self.y - hl * sin_a - hw * cos_a),  # Back-right
            (self.x - hl * cos_a - hw * sin_a, self.y - hl * sin_a + hw * cos_a),  # Back-left
        ]

        return corners

    def get_sensor_endpoints(self) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """
        Get line segments for drawing sensors.

        Returns:
            List of ((start_x, start_y), (end_x, end_y)) tuples
        """
        endpoints = []
        for i, sensor_angle_offset in enumerate(SENSOR_ANGLES):
            absolute_angle = self.angle + sensor_angle_offset
            angle_rad = math.radians(absolute_angle)

            distance = self.sensor_distances[i]
            end_x = self.x + distance * math.cos(angle_rad)
            end_y = self.y + distance * math.sin(angle_rad)

            endpoints.append(((self.x, self.y), (end_x, end_y)))

        return endpoints


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TESTING CAR PHYSICS")
    print("=" * 60)

    # Create a car
    car = Car()
    car.reset((100, 100), 0)  # Start at (100, 100) facing right

    print(f"\n1. Initial state:")
    print(f"   Position: ({car.x}, {car.y})")
    print(f"   Angle: {car.angle}°")
    print(f"   Velocity: {car.velocity}")

    # Test acceleration
    print(f"\n2. After accelerating (throttle=1.0) for 10 frames:")
    for _ in range(10):
        car.update(steering=0, throttle=1.0)
    print(f"   Position: ({car.x:.1f}, {car.y:.1f})")
    print(f"   Velocity: {car.velocity:.2f}")

    # Test turning
    print(f"\n3. After turning right (steering=1.0) for 10 frames:")
    for _ in range(10):
        car.update(steering=1.0, throttle=0.5)
    print(f"   Position: ({car.x:.1f}, {car.y:.1f})")
    print(f"   Angle: {car.angle:.1f}°")

    # Test braking
    print(f"\n4. After braking (throttle=-1.0) for 10 frames:")
    for _ in range(10):
        car.update(steering=0, throttle=-1.0)
    print(f"   Velocity: {car.velocity:.2f}")

    # Test sensor data format
    print(f"\n5. Sensor data format (without track):")
    car.sensor_distances = [50, 75, 100, 150, 200, 150, 100, 75, 50]

    # Create mock sensor data
    sensor_data = {}
    for i, dist in enumerate(car.sensor_distances):
        sensor_data[f"S{i}"] = dist / MAX_SENSOR_DISTANCE
    sensor_data["SPEED"] = car.velocity / CAR_MAX_SPEED

    print(f"   Sensors: S0={sensor_data['S0']:.2f}, S4={sensor_data['S4']:.2f}, S8={sensor_data['S8']:.2f}")
    print(f"   Speed: {sensor_data['SPEED']:.2f}")

    print("\n" + "=" * 60)
    print("Car physics tests complete!")

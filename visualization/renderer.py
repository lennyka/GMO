"""
Pygame Visualization for GP Car Racing.

This module provides real-time visualization of:
- The track (boundaries, checkpoints)
- Cars (position, rotation, sensors)
- Evolution statistics (generation, fitness, laps)

Two main modes:
1. Training mode: Show multiple cars during evolution
2. Replay mode: Show single best car with detailed sensors

Controls:
- SPACE: Pause/Resume
- S: Toggle sensor visualization
- R: Restart current simulation
- 1-5: Switch track (in replay mode)
- +/-: Speed up/slow down
- ESC: Quit
"""

import pygame
import math
import sys
import os
from typing import List, Tuple, Optional, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    WINDOW_WIDTH, WINDOW_HEIGHT, FPS,
    CAR_WIDTH, CAR_LENGTH,
    COLOR_BACKGROUND, COLOR_TRACK, COLOR_TRACK_BORDER,
    COLOR_CAR_ALIVE, COLOR_CAR_BEST, COLOR_CAR_DEAD,
    COLOR_SENSOR, COLOR_CHECKPOINT, COLOR_TEXT
)
from simulation.track import Track
from simulation.car import Car


class Renderer:
    """
    Pygame-based renderer for car racing simulation.

    Handles all visualization including track, cars, sensors,
    and statistics display.
    """

    def __init__(self, width: int = WINDOW_WIDTH, height: int = WINDOW_HEIGHT):
        """
        Initialize the renderer.

        Args:
            width: Window width in pixels
            height: Window height in pixels
        """
        self.width = width
        self.height = height
        self.screen = None
        self.clock = None
        self.font = None
        self.font_small = None
        self.running = False
        self.paused = False
        self.show_sensors = True
        self.speed_multiplier = 1

        # Initialize pygame
        self._init_pygame()

    def _init_pygame(self):
        """Initialize pygame and create window."""
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("GP Car Racing - Evolution")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        self.font_small = pygame.font.Font(None, 24)
        self.running = True

    def handle_events(self) -> bool:
        """
        Handle pygame events.

        Returns:
            False if window should close, True otherwise
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                    return False
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_s:
                    self.show_sensors = not self.show_sensors
                elif event.key == pygame.K_PLUS or event.key == pygame.K_EQUALS:
                    self.speed_multiplier = min(10, self.speed_multiplier + 1)
                elif event.key == pygame.K_MINUS:
                    self.speed_multiplier = max(1, self.speed_multiplier - 1)

        return True

    def draw_track(self, track: Track):
        """
        Draw the track on screen.

        Args:
            track: The Track object to draw
        """
        # Fill background (grass)
        self.screen.fill(COLOR_BACKGROUND)

        # Draw track surface (filled polygon between boundaries)
        track_polygon = track.outer_boundary + track.inner_boundary[::-1]
        if len(track_polygon) > 2:
            pygame.draw.polygon(self.screen, COLOR_TRACK, track_polygon)

        # Draw track boundaries
        if len(track.outer_boundary) > 2:
            pygame.draw.lines(self.screen, COLOR_TRACK_BORDER, True, track.outer_boundary, 3)
        if len(track.inner_boundary) > 2:
            pygame.draw.lines(self.screen, COLOR_TRACK_BORDER, True, track.inner_boundary, 3)

        # Draw start position
        start_x, start_y = track.start_pos
        pygame.draw.circle(self.screen, (255, 0, 0), (int(start_x), int(start_y)), 8)

    def draw_car(self, car: Car, color: Tuple[int, int, int] = COLOR_CAR_ALIVE,
                 draw_sensors: bool = False):
        """
        Draw a car on screen.

        Args:
            car: The Car object to draw
            color: RGB color tuple for the car
            draw_sensors: Whether to draw sensor rays
        """
        if not car.alive:
            color = COLOR_CAR_DEAD

        # Get car corners for the rotated rectangle
        corners = car.get_corners()

        # Draw car body
        pygame.draw.polygon(self.screen, color, corners)
        pygame.draw.polygon(self.screen, (255, 255, 255), corners, 2)  # Border

        # Draw front indicator (small triangle at front)
        angle_rad = math.radians(car.angle)
        front_x = car.x + (CAR_LENGTH / 2 + 5) * math.cos(angle_rad)
        front_y = car.y + (CAR_LENGTH / 2 + 5) * math.sin(angle_rad)

        # Draw direction indicator
        pygame.draw.circle(self.screen, (255, 255, 255), (int(front_x), int(front_y)), 4)

        # Draw sensors if enabled
        if draw_sensors and self.show_sensors and car.alive:
            self.draw_sensors(car)

    def draw_sensors(self, car: Car):
        """
        Draw sensor rays for a car.

        Args:
            car: The Car object whose sensors to draw
        """
        endpoints = car.get_sensor_endpoints()

        for (start, end) in endpoints:
            # Draw sensor ray
            pygame.draw.line(self.screen, COLOR_SENSOR,
                           (int(start[0]), int(start[1])),
                           (int(end[0]), int(end[1])), 1)

            # Draw endpoint
            pygame.draw.circle(self.screen, COLOR_SENSOR,
                             (int(end[0]), int(end[1])), 3)

    def draw_multiple_cars(self, cars: List[Car], best_car: Car = None):
        """
        Draw multiple cars (for population visualization).

        Args:
            cars: List of Car objects
            best_car: The best car to highlight (optional)
        """
        for car in cars:
            if car is best_car:
                continue  # Draw best car last
            color = COLOR_CAR_ALIVE if car.alive else COLOR_CAR_DEAD
            self.draw_car(car, color, draw_sensors=False)

        # Draw best car on top with sensors
        if best_car:
            self.draw_car(best_car, COLOR_CAR_BEST, draw_sensors=True)

    def draw_stats(self, stats: Dict):
        """
        Draw statistics overlay.

        Args:
            stats: Dictionary with statistics to display
        """
        y = 10
        line_height = 25

        # Background for stats
        pygame.draw.rect(self.screen, (0, 0, 0, 128),
                        (5, 5, 250, len(stats) * line_height + 10))

        for key, value in stats.items():
            if isinstance(value, float):
                text = f"{key}: {value:.2f}"
            else:
                text = f"{key}: {value}"

            surface = self.font_small.render(text, True, COLOR_TEXT)
            self.screen.blit(surface, (10, y))
            y += line_height

    def draw_controls(self):
        """Draw control instructions at bottom of screen."""
        controls = "SPACE: Pause | S: Sensors | +/-: Speed | ESC: Quit"
        surface = self.font_small.render(controls, True, COLOR_TEXT)
        self.screen.blit(surface, (10, self.height - 25))

    def draw_generation_info(self, generation: int, best_fitness: float,
                             avg_fitness: float, alive_count: int, total_count: int):
        """
        Draw generation information during evolution.

        Args:
            generation: Current generation number
            best_fitness: Best fitness in population
            avg_fitness: Average fitness in population
            alive_count: Number of cars still alive
            total_count: Total number of cars
        """
        stats = {
            "Generation": generation,
            "Best Fitness": best_fitness,
            "Avg Fitness": avg_fitness,
            "Alive": f"{alive_count}/{total_count}",
            "Speed": f"{self.speed_multiplier}x",
            "Paused": "Yes" if self.paused else "No"
        }
        self.draw_stats(stats)

    def draw_replay_info(self, track_name: str, step: int, laps: int,
                         progress: float, fitness: float):
        """
        Draw information during replay of best individual.

        Args:
            track_name: Name of current track
            step: Current simulation step
            laps: Laps completed
            progress: Current progress percentage
            fitness: Individual's fitness
        """
        stats = {
            "Track": track_name,
            "Step": step,
            "Laps": laps,
            "Progress": f"{progress:.1%}",
            "Fitness": fitness
        }
        self.draw_stats(stats)

    def update(self):
        """Update the display."""
        pygame.display.flip()
        self.clock.tick(FPS * self.speed_multiplier)

    def close(self):
        """Close the renderer and pygame."""
        pygame.quit()

    def is_running(self) -> bool:
        """Check if renderer is still running."""
        return self.running

    def is_paused(self) -> bool:
        """Check if simulation is paused."""
        return self.paused


class EvolutionVisualizer:
    """
    Visualizer for the evolution process.

    Shows all cars in the population racing on the track.
    """

    def __init__(self, track: Track):
        """
        Initialize the visualizer.

        Args:
            track: The track to display
        """
        self.track = track
        self.renderer = Renderer()
        self.cars: List[Car] = []
        self.best_car_index = 0

    def setup_cars(self, num_cars: int):
        """
        Create cars for visualization.

        Args:
            num_cars: Number of cars to create
        """
        self.cars = []
        for _ in range(num_cars):
            car = Car()
            car.reset(self.track.start_pos, self.track.start_angle)
            self.cars.append(car)

    def update_car(self, index: int, steering: float, throttle: float):
        """
        Update a specific car.

        Args:
            index: Car index
            steering: Steering command
            throttle: Throttle command
        """
        if 0 <= index < len(self.cars):
            car = self.cars[index]
            if car.alive:
                car.update(steering, throttle)
                car.update_sensors(self.track)
                car.check_collision(self.track)

    def render(self, generation: int = 0, best_fitness: float = 0,
               avg_fitness: float = 0):
        """
        Render current state.

        Args:
            generation: Current generation
            best_fitness: Best fitness
            avg_fitness: Average fitness

        Returns:
            False if window closed, True otherwise
        """
        if not self.renderer.handle_events():
            return False

        # Draw track
        self.renderer.draw_track(self.track)

        # Draw all cars
        alive_count = sum(1 for car in self.cars if car.alive)
        best_car = self.cars[self.best_car_index] if self.cars else None
        self.renderer.draw_multiple_cars(self.cars, best_car)

        # Draw stats
        self.renderer.draw_generation_info(
            generation, best_fitness, avg_fitness,
            alive_count, len(self.cars)
        )

        # Draw controls
        self.renderer.draw_controls()

        # Update display
        self.renderer.update()

        return True

    def close(self):
        """Close the visualizer."""
        self.renderer.close()


class ReplayVisualizer:
    """
    Visualizer for replaying a single individual on a track.
    """

    def __init__(self):
        """Initialize the replay visualizer."""
        self.renderer = Renderer()

    def replay(self, individual, track: Track, max_steps: int = 1000) -> bool:
        """
        Replay an individual on a track with visualization.

        Args:
            individual: The GP individual to replay
            track: The track to run on
            max_steps: Maximum steps

        Returns:
            True if completed, False if window closed
        """
        from simulation.simulator import Simulator

        car = Car()
        car.reset(track.start_pos, track.start_angle)

        step = 0
        laps = 0
        max_progress = 0.0

        while step < max_steps and self.renderer.is_running():
            # Handle events
            if not self.renderer.handle_events():
                return False

            # Skip update if paused
            if self.renderer.is_paused():
                self.renderer.draw_track(track)
                self.renderer.draw_car(car, COLOR_CAR_BEST, draw_sensors=True)
                self.renderer.draw_replay_info(
                    track.name, step, laps, max_progress, individual.fitness
                )
                self.renderer.draw_controls()
                self.renderer.update()
                continue

            # Get sensor data and actions
            sensor_data = car.get_sensor_data(track)
            steering, throttle, brake = individual.get_actions(sensor_data)

            # Update car
            car.update(steering, throttle, brake)

            # Check collision
            if car.check_collision(track):
                break

            # Update progress
            progress, _ = track.get_progress(car.get_position())
            if progress > max_progress:
                max_progress = progress

            # Draw
            self.renderer.draw_track(track)
            self.renderer.draw_car(car, COLOR_CAR_BEST, draw_sensors=True)
            self.renderer.draw_replay_info(
                track.name, step, laps, max_progress, individual.fitness
            )
            self.renderer.draw_controls()
            self.renderer.update()

            step += 1

        return True

    def close(self):
        """Close the visualizer."""
        self.renderer.close()


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("Testing visualization...")

    from simulation.track import get_track

    # Test basic rendering
    track = get_track("oval")
    renderer = Renderer()

    # Create a test car
    car = Car()
    car.reset(track.start_pos, track.start_angle)

    print("Showing track and car. Close window to exit.")
    print("Controls: SPACE=pause, S=sensors, ESC=quit")

    step = 0
    while renderer.is_running():
        if not renderer.handle_events():
            break

        if not renderer.is_paused():
            # Simple test movement
            car.update(steering=0.1, throttle=0.8)
            car.update_sensors(track)

            if car.check_collision(track):
                car.reset(track.start_pos, track.start_angle)

            step += 1

        # Draw
        renderer.draw_track(track)
        renderer.draw_car(car, COLOR_CAR_BEST, draw_sensors=True)

        stats = {
            "Step": step,
            "Speed": f"{car.velocity:.1f}",
            "Angle": f"{car.angle:.1f}°",
            "Sensors": "On" if renderer.show_sensors else "Off"
        }
        renderer.draw_stats(stats)
        renderer.draw_controls()
        renderer.update()

    renderer.close()
    print("Visualization test complete!")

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
from typing import List, Tuple, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    WINDOW_WIDTH, WINDOW_HEIGHT, FPS,
    CAR_LENGTH, COLOR_BACKGROUND, COLOR_TRACK, COLOR_TRACK_BORDER,
    COLOR_CAR_ALIVE, COLOR_CAR_BEST, COLOR_CAR_DEAD,
    COLOR_SENSOR, COLOR_TEXT
)
from simulation.track import Track
from simulation.car import Car


class Renderer:
    """
    Pygame-based renderer for car racing simulation.

    Handles all visualization including track, cars, sensors,
    and statistics display.
    """

    # Initialize the renderer with default window size
    def __init__(self, width: int = WINDOW_WIDTH, height: int = WINDOW_HEIGHT):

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

    # Initialize pygame and create window
    def _init_pygame(self):
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("GP Car Racing - Evolution")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        self.font_small = pygame.font.Font(None, 24)
        self.running = True

    # Handle pygame events (keyboard, quit)
    def handle_events(self) -> bool:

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

    # Draw the track on the screen
    def draw_track(self, track: Track):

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

    # Draw a single car on the screen
    def draw_car(self, car: Car, color: Tuple[int, int, int] = COLOR_CAR_ALIVE,
                 draw_sensors: bool = False):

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

    # Draw sensor rays for a car
    def draw_sensors(self, car: Car):
      
        endpoints = car.get_sensor_endpoints()

        for (start, end) in endpoints:
            # Draw sensor ray
            pygame.draw.line(self.screen, COLOR_SENSOR,
                           (int(start[0]), int(start[1])),
                           (int(end[0]), int(end[1])), 1)

            # Draw endpoint
            pygame.draw.circle(self.screen, COLOR_SENSOR,
                             (int(end[0]), int(end[1])), 3)

    # Draw multiple cars (for population visualization)
    def draw_multiple_cars(self, cars: List[Car], best_car: Car = None):
        
        for car in cars:
            if car is best_car:
                continue  # Draw best car last
            color = COLOR_CAR_ALIVE if car.alive else COLOR_CAR_DEAD
            self.draw_car(car, color, draw_sensors=False)

        # Draw best car on top with sensors
        if best_car:
            self.draw_car(best_car, COLOR_CAR_BEST, draw_sensors=True)

    # Draw statistics overlay
    def draw_stats(self, stats: Dict):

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

    # Draw control instructions at bottom of screen
    def draw_controls(self):
        controls = "SPACE: Pause | S: Sensors | +/-: Speed | ESC: Quit"
        surface = self.font_small.render(controls, True, COLOR_TEXT)
        self.screen.blit(surface, (10, self.height - 25))

    # Draw generation information during evolution
    def draw_generation_info(self, generation: int, best_fitness: float,
                             avg_fitness: float, alive_count: int, total_count: int):
        
        stats = {
            "Generation": generation,                   # Current generation number
            "Best Fitness": best_fitness,               # Best fitness in the population
            "Avg Fitness": avg_fitness,                 # Average fitness in the population
            "Alive": f"{alive_count}/{total_count}",    # Number of cars still alive
            "Speed": f"{self.speed_multiplier}x",       # Current simulation speed multiplier
            "Paused": "Yes" if self.paused else "No"    # Whether the simulation is paused
        }
        self.draw_stats(stats)

    # Draw information during replay of best individual
    def draw_replay_info(self, track_name: str, step: int, laps: int,
                         progress: float, fitness: float):
        
        stats = {
            "Track": track_name,            # Name of the current track
            "Step": step,                   # Current simulation step
            "Laps": laps,                   # Number of laps completed
            "Progress": f"{progress:.1%}",  # Current progress as a percentage
            "Fitness": fitness              # Individual's fitness score
        }
        self.draw_stats(stats)

    # Update the display and control frame rate
    def update(self):
        pygame.display.flip()
        self.clock.tick(FPS * self.speed_multiplier)

    # Close the renderer and quit pygame
    def close(self):
        pygame.quit()

    # Check if renderer is still running
    def is_running(self) -> bool:
        return self.running

    # Check if simulation is paused
    def is_paused(self) -> bool:        
        return self.paused


class EvolutionVisualizer:
    """
    Visualizer for the evolution process.

    Shows all cars in the population racing on the track.
    """

    # Initialize the visualizer with a specific track
    def __init__(self, track: Track):
        self.track = track
        self.renderer = Renderer()
        self.cars: List[Car] = []
        self.best_car_index = 0

    # Setup cars for visualization
    def setup_cars(self, num_cars: int):

        self.cars = []
        for _ in range(num_cars):
            car = Car()
            car.reset(self.track.start_pos, self.track.start_angle)
            self.cars.append(car)

    # Update a specific car's state based on actions
    def update_car(self, index: int, steering: float, throttle: float):

        if 0 <= index < len(self.cars):
            car = self.cars[index]
            if car.alive:
                car.update(steering, throttle)
                car.update_sensors(self.track)
                car.check_collision(self.track)

    # Render the current state of the evolution visualization
    def render(self, generation: int = 0, best_fitness: float = 0,
               avg_fitness: float = 0):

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

    # Close the visualizer and renderer
    def close(self):
        self.renderer.close()


class ReplayVisualizer:
    """
    Visualizer for replaying a single individual on a track.
    """

    # Initialize the replay visualizer
    def __init__(self):
        self.renderer = Renderer()

    # Replay an individual on a specific track with visualization
    def replay(self, individual, track: Track, max_steps: int = 1000) -> bool:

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

    # Close the replay visualizer and renderer
    def close(self):
        self.renderer.close()
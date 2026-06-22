"""
Training Visualizer for GP Car Racing.

Shows all cars racing during evolution training.
This provides real-time feedback on how the population is performing.

Controls:
- SPACE: Pause/Resume
- S: Toggle sensor visualization (for best car)
- +/-: Speed up/slow down
- ESC: Close visualization (training continues without viz)
"""

import pygame
import math
from typing import List, Tuple, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    WINDOW_WIDTH, WINDOW_HEIGHT, FPS,
    CAR_LENGTH,
    COLOR_BACKGROUND, COLOR_TRACK, COLOR_TRACK_BORDER,
    COLOR_CAR_ALIVE, COLOR_CAR_BEST, COLOR_CAR_DEAD,
    COLOR_SENSOR, COLOR_TEXT
)
from simulation.track import Track
from simulation.car import Car


class TrainingVisualizer:
    """
    Visualizer for the training/evolution process.

    Shows all cars in the population racing simultaneously,
    highlighting the best performer.
    """

    def __init__(self, width: int = WINDOW_WIDTH, height: int = WINDOW_HEIGHT):
        """
        Initialize the training visualizer.

        Args:
            width: Window width in pixels
            height: Window height in pixels
        """
        self.width = width
        self.height = height
        self.running = True
        self.paused = False
        self.show_sensors = True
        self.speed_multiplier = 1

        # Initialize pygame
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("GP Car Racing - Training")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        self.font_small = pygame.font.Font(None, 24)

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

    def is_paused(self) -> bool:
        """Check if simulation is paused."""
        return self.paused

    def draw_track(self, track: Track):
        """
        Draw the track on screen.

        Args:
            track: The Track object to draw
        """
        # Fill background (grass)
        self.screen.fill(COLOR_BACKGROUND)

        # Draw track surface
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

    def draw_car(self, car: Car, color: Tuple[int, int, int], draw_sensors: bool = False):
        """
        Draw a car on screen.

        Args:
            car: The Car object to draw
            color: RGB color tuple
            draw_sensors: Whether to draw sensor rays
        """
        if not car.alive:
            color = COLOR_CAR_DEAD

        # Get car corners
        corners = car.get_corners()

        # Draw car body
        pygame.draw.polygon(self.screen, color, corners)
        pygame.draw.polygon(self.screen, (255, 255, 255), corners, 1)

        # Draw front indicator
        angle_rad = math.radians(car.angle)
        front_x = car.x + (CAR_LENGTH / 2 + 3) * math.cos(angle_rad)
        front_y = car.y + (CAR_LENGTH / 2 + 3) * math.sin(angle_rad)
        pygame.draw.circle(self.screen, (255, 255, 255), (int(front_x), int(front_y)), 3)

        # Draw sensors if enabled
        if draw_sensors and self.show_sensors and car.alive:
            self._draw_sensors(car)

    def _draw_sensors(self, car: Car):
        """Draw sensor rays for a car."""
        endpoints = car.get_sensor_endpoints()
        for (start, end) in endpoints:
            pygame.draw.line(self.screen, COLOR_SENSOR,
                           (int(start[0]), int(start[1])),
                           (int(end[0]), int(end[1])), 1)
            pygame.draw.circle(self.screen, COLOR_SENSOR,
                             (int(end[0]), int(end[1])), 2)

    def draw_cars(self, cars: List[Car], best_index: int = 0):
        """
        Draw all cars, highlighting the best one.

        Args:
            cars: List of Car objects
            best_index: Index of the best car (drawn on top with sensors)
        """
        # Find best alive car by velocity (higher speed = likely doing better)
        best_alive_idx = -1
        best_velocity = -1
        for i, car in enumerate(cars):
            if car.alive:
                if car.velocity > best_velocity:
                    best_velocity = car.velocity
                    best_alive_idx = i

        # Draw dead cars first (gray)
        for i, car in enumerate(cars):
            if not car.alive:
                self.draw_car(car, COLOR_CAR_DEAD, draw_sensors=False)

        # Draw alive cars (blue)
        for i, car in enumerate(cars):
            if car.alive and i != best_alive_idx:
                self.draw_car(car, COLOR_CAR_ALIVE, draw_sensors=False)

        # Draw best car last (gold, with sensors)
        if best_alive_idx >= 0:
            self.draw_car(cars[best_alive_idx], COLOR_CAR_BEST, draw_sensors=True)

    def draw_stats(self, generation: int, best_fitness: float, avg_fitness: float,
                   alive_count: int = 0, total_count: int = 0):
        """
        Draw statistics overlay.

        Args:
            generation: Current generation number
            best_fitness: Best fitness in population
            avg_fitness: Average fitness in population
            alive_count: Number of cars still alive
            total_count: Total number of cars
        """
        # Semi-transparent background
        stats_surface = pygame.Surface((260, 170))
        stats_surface.set_alpha(200)
        stats_surface.fill((30, 30, 30))
        self.screen.blit(stats_surface, (5, 5))

        # Draw text
        y = 10
        line_height = 25

        lines = [
            f"Generation: {generation}",
            f"Best Fitness: {best_fitness:.1f}",
            f"Avg Fitness: {avg_fitness:.1f}",
            f"Alive: {alive_count}/{total_count}",
            f"Speed: {self.speed_multiplier}x",
            f"Paused: {'Yes' if self.paused else 'No'}"
        ]

        for line in lines:
            surface = self.font_small.render(line, True, COLOR_TEXT)
            self.screen.blit(surface, (10, y))
            y += line_height

    def draw_controls(self):
        """Draw control instructions at bottom of screen."""
        controls = "SPACE: Pause | S: Sensors | +/-: Speed | ESC: Close viz"
        surface = self.font_small.render(controls, True, COLOR_TEXT)
        self.screen.blit(surface, (10, self.height - 25))

    def render(self, track: Track, cars: List[Car], generation: int,
               best_fitness: float, avg_fitness: float, alive_count: int = 0):
        """
        Render the current training state.

        Args:
            track: The track being used
            cars: List of all cars in population
            generation: Current generation number
            best_fitness: Best fitness achieved
            avg_fitness: Average population fitness
            alive_count: Number of alive cars
        """
        # Draw track
        self.draw_track(track)

        # Draw all cars
        self.draw_cars(cars)

        # Draw statistics
        self.draw_stats(generation, best_fitness, avg_fitness, alive_count, len(cars))

        # Draw controls
        self.draw_controls()

        # Update display
        pygame.display.flip()
        self.clock.tick(FPS * self.speed_multiplier)

    def close(self):
        """Close the visualizer."""
        pygame.quit()


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("Testing Training Visualizer...")

    from simulation.track import get_track
    from simulation.car import Car

    # Create visualizer and track
    viz = TrainingVisualizer()
    track = get_track("oval")

    # Create test cars
    num_cars = 20
    cars = []
    for i in range(num_cars):
        car = Car()
        car.reset(track.start_pos, track.start_angle)
        cars.append(car)

    print("Showing training visualization. Close window to exit.")
    print("Controls: SPACE=pause, S=sensors, +/-=speed, ESC=quit")

    generation = 1
    step = 0

    while viz.handle_events():
        if not viz.is_paused():
            # Update all cars with random controls (for testing)
            import random
            alive_count = 0
            for car in cars:
                if car.alive:
                    steering = random.uniform(-0.5, 0.5)
                    throttle = random.uniform(0.3, 1.0)
                    car.update(steering, throttle)
                    car.check_collision(track)
                    if car.alive:
                        alive_count += 1

            step += 1

            # Reset cars when all dead
            if alive_count == 0:
                for car in cars:
                    car.reset(track.start_pos, track.start_angle)
                generation += 1
                step = 0

        # Render
        alive = sum(1 for c in cars if c.alive)
        viz.render(track, cars, generation, step * 10, step * 5, alive)

    viz.close()
    print("Training visualizer test complete!")

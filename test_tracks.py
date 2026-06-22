"""
Test script to visualize all tracks.
Run this to see how the tracks look before training.

Usage:
    python test_tracks.py

Controls:
    1-5: Switch between tracks
    ESC: Quit
"""

import pygame
import sys
import math

# Add project root to path
sys.path.insert(0, '.')

from simulation.track import get_track, TRACKS, get_all_tracks

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (50, 50, 50)
TRACK_COLOR = (80, 80, 80)  # Dark gray track
TRACK_BORDER = (200, 200, 200)  # Light gray border
CENTERLINE_COLOR = (255, 255, 0)  # Yellow centerline
CHECKPOINT_COLOR = (0, 255, 0)  # Green checkpoints
START_COLOR = (255, 0, 0)  # Red start position
INNER_COLOR = (100, 100, 255)  # Blue inner boundary
OUTER_COLOR = (255, 100, 100)  # Red outer boundary

# Window settings
WIDTH, HEIGHT = 900, 700
FPS = 60


def draw_track(screen, track, show_debug=True):
    """Draw a track on the pygame screen."""
    screen.fill(GRAY)

    # Draw filled track area (polygon between inner and outer boundaries)
    # We need to create a polygon that goes around the track
    track_polygon = track.outer_boundary + track.inner_boundary[::-1]
    if len(track_polygon) > 2:
        pygame.draw.polygon(screen, TRACK_COLOR, track_polygon)

    # Draw boundaries
    if len(track.outer_boundary) > 2:
        pygame.draw.lines(screen, TRACK_BORDER, True, track.outer_boundary, 3)
    if len(track.inner_boundary) > 2:
        pygame.draw.lines(screen, TRACK_BORDER, True, track.inner_boundary, 3)

    # Debug visualization
    if show_debug:
        # Draw centerline
        if len(track.centerline) > 2:
            pygame.draw.lines(screen, CENTERLINE_COLOR, True, track.centerline, 1)

        # Draw checkpoints
        for checkpoint in track.checkpoints:
            inner_pt, outer_pt, idx = checkpoint
            pygame.draw.line(screen, CHECKPOINT_COLOR, inner_pt, outer_pt, 2)

    # Draw start position
    start_x, start_y = track.start_pos
    pygame.draw.circle(screen, START_COLOR, (int(start_x), int(start_y)), 10)

    # Draw start direction arrow
    angle_rad = math.radians(track.start_angle)
    arrow_length = 30
    end_x = start_x + arrow_length * math.cos(angle_rad)
    end_y = start_y + arrow_length * math.sin(angle_rad)
    pygame.draw.line(screen, START_COLOR, (start_x, start_y), (end_x, end_y), 3)

    # Draw track info
    font = pygame.font.Font(None, 36)
    info_text = f"Track: {track.name} | Length: {track.total_length:.0f}px | Width: {track.width}px"
    text_surface = font.render(info_text, True, WHITE)
    screen.blit(text_surface, (10, 10))

    # Draw controls
    font_small = pygame.font.Font(None, 24)
    controls = "Keys: 1-5 = Select Track | D = Toggle Debug | ESC = Quit"
    controls_surface = font_small.render(controls, True, WHITE)
    screen.blit(controls_surface, (10, HEIGHT - 30))


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("GP Car Racing - Track Viewer")
    clock = pygame.time.Clock()

    # Load all tracks
    tracks = get_all_tracks()
    current_track_idx = 0
    show_debug = True

    print(f"Loaded {len(tracks)} tracks:")
    for i, t in enumerate(tracks):
        print(f"  {i+1}. {t.name}")

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_d:
                    show_debug = not show_debug
                    print(f"Debug view: {'ON' if show_debug else 'OFF'}")
                elif event.key == pygame.K_1 and len(tracks) >= 1:
                    current_track_idx = 0
                elif event.key == pygame.K_2 and len(tracks) >= 2:
                    current_track_idx = 1
                elif event.key == pygame.K_3 and len(tracks) >= 3:
                    current_track_idx = 2
                elif event.key == pygame.K_4 and len(tracks) >= 4:
                    current_track_idx = 3
                elif event.key == pygame.K_5 and len(tracks) >= 5:
                    current_track_idx = 4
                elif event.key == pygame.K_LEFT:
                    current_track_idx = (current_track_idx - 1) % len(tracks)
                elif event.key == pygame.K_RIGHT:
                    current_track_idx = (current_track_idx + 1) % len(tracks)

        # Draw current track
        current_track = tracks[current_track_idx]
        draw_track(screen, current_track, show_debug)

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()

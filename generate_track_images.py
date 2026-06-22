"""
Generate and save images of all 5 tracks.

Usage:
    python generate_track_images.py

Output:
    tracks/track_1_oval.png
    tracks/track_2_left_turn.png
    tracks/track_3_right_turn.png
    tracks/track_4_chicane.png
    tracks/track_5_complex.png
    tracks/all_tracks.png (combined view)
"""

import os
import sys
import math

# Add project root to path
sys.path.insert(0, '.')

from simulation.track import get_track, TRACKS, get_all_tracks

# Try pygame first, fall back to PIL/matplotlib
try:
    import pygame
    USE_PYGAME = True
except ImportError:
    USE_PYGAME = False

try:
    from PIL import Image, ImageDraw
    import matplotlib.pyplot as plt
    USE_PIL = True
except ImportError:
    USE_PIL = False

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (40, 40, 40)
GRASS_GREEN = (34, 139, 34)
TRACK_COLOR = (80, 80, 80)
TRACK_BORDER = (255, 255, 255)
CENTERLINE_COLOR = (255, 255, 0)
CHECKPOINT_COLOR = (0, 255, 0)
START_COLOR = (255, 0, 0)

# Image settings
WIDTH, HEIGHT = 900, 700


def create_output_dir():
    """Create tracks directory if it doesn't exist."""
    os.makedirs("tracks", exist_ok=True)


def draw_track_pygame(track, filename, show_debug=True):
    """Draw track using pygame and save to file."""
    pygame.init()
    # Use a hidden display
    screen = pygame.Surface((WIDTH, HEIGHT))

    # Background - grass green
    screen.fill(GRASS_GREEN)

    # Draw filled track area
    track_polygon = track.outer_boundary + track.inner_boundary[::-1]
    if len(track_polygon) > 2:
        pygame.draw.polygon(screen, TRACK_COLOR, track_polygon)

    # Draw boundaries (white lines)
    if len(track.outer_boundary) > 2:
        pygame.draw.lines(screen, TRACK_BORDER, True, track.outer_boundary, 4)
    if len(track.inner_boundary) > 2:
        pygame.draw.lines(screen, TRACK_BORDER, True, track.inner_boundary, 4)

    if show_debug:
        # Draw centerline (dashed yellow) - draw as dots
        for i, pt in enumerate(track.centerline):
            if i % 5 == 0:  # Every 5th point
                pygame.draw.circle(screen, CENTERLINE_COLOR, (int(pt[0]), int(pt[1])), 2)

        # Draw checkpoints
        for checkpoint in track.checkpoints:
            inner_pt, outer_pt, idx = checkpoint
            pygame.draw.line(screen, CHECKPOINT_COLOR,
                           (int(inner_pt[0]), int(inner_pt[1])),
                           (int(outer_pt[0]), int(outer_pt[1])), 2)

    # Draw start position
    start_x, start_y = track.start_pos
    pygame.draw.circle(screen, START_COLOR, (int(start_x), int(start_y)), 12)
    pygame.draw.circle(screen, WHITE, (int(start_x), int(start_y)), 12, 2)

    # Draw start direction arrow
    angle_rad = math.radians(track.start_angle)
    arrow_length = 35
    end_x = start_x + arrow_length * math.cos(angle_rad)
    end_y = start_y + arrow_length * math.sin(angle_rad)
    pygame.draw.line(screen, START_COLOR, (start_x, start_y), (end_x, end_y), 4)

    # Draw arrowhead
    arrow_head_length = 10
    arrow_angle = math.pi / 6  # 30 degrees
    left_x = end_x - arrow_head_length * math.cos(angle_rad - arrow_angle)
    left_y = end_y - arrow_head_length * math.sin(angle_rad - arrow_angle)
    right_x = end_x - arrow_head_length * math.cos(angle_rad + arrow_angle)
    right_y = end_y - arrow_head_length * math.sin(angle_rad + arrow_angle)
    pygame.draw.polygon(screen, START_COLOR, [(end_x, end_y), (left_x, left_y), (right_x, right_y)])

    # Draw track info
    font = pygame.font.Font(None, 42)
    title = f"{track.name.upper()}"
    text_surface = font.render(title, True, WHITE)
    screen.blit(text_surface, (20, 20))

    font_small = pygame.font.Font(None, 28)
    info = f"Length: {track.total_length:.0f}px | Width: {track.width}px | Checkpoints: {len(track.checkpoints)}"
    info_surface = font_small.render(info, True, WHITE)
    screen.blit(info_surface, (20, 55))

    # Save to file
    pygame.image.save(screen, filename)
    print(f"Saved: {filename}")


def draw_track_pil(track, filename, show_debug=True):
    """Draw track using PIL and save to file."""
    # Create image
    img = Image.new('RGB', (WIDTH, HEIGHT), GRASS_GREEN)
    draw = ImageDraw.Draw(img)

    # Draw filled track area
    track_polygon = track.outer_boundary + track.inner_boundary[::-1]
    if len(track_polygon) > 2:
        draw.polygon(track_polygon, fill=TRACK_COLOR)

    # Draw boundaries
    if len(track.outer_boundary) > 2:
        draw.line(track.outer_boundary + [track.outer_boundary[0]], fill=TRACK_BORDER, width=4)
    if len(track.inner_boundary) > 2:
        draw.line(track.inner_boundary + [track.inner_boundary[0]], fill=TRACK_BORDER, width=4)

    if show_debug:
        # Draw centerline dots
        for i, pt in enumerate(track.centerline):
            if i % 5 == 0:
                x, y = int(pt[0]), int(pt[1])
                draw.ellipse([x-2, y-2, x+2, y+2], fill=CENTERLINE_COLOR)

        # Draw checkpoints
        for checkpoint in track.checkpoints:
            inner_pt, outer_pt, idx = checkpoint
            draw.line([inner_pt, outer_pt], fill=CHECKPOINT_COLOR, width=2)

    # Draw start position
    start_x, start_y = int(track.start_pos[0]), int(track.start_pos[1])
    draw.ellipse([start_x-12, start_y-12, start_x+12, start_y+12], fill=START_COLOR, outline=WHITE)

    # Draw start direction
    angle_rad = math.radians(track.start_angle)
    arrow_length = 35
    end_x = start_x + arrow_length * math.cos(angle_rad)
    end_y = start_y + arrow_length * math.sin(angle_rad)
    draw.line([(start_x, start_y), (end_x, end_y)], fill=START_COLOR, width=4)

    # Save
    img.save(filename)
    print(f"Saved: {filename}")


def create_combined_image_pygame(tracks, filename):
    """Create a combined image showing all tracks."""
    pygame.init()

    # Grid layout: 3 columns, 2 rows
    cols, rows = 3, 2
    thumb_w, thumb_h = 400, 300
    padding = 20

    total_w = cols * thumb_w + (cols + 1) * padding
    total_h = rows * thumb_h + (rows + 1) * padding + 50  # Extra for title

    screen = pygame.Surface((total_w, total_h))
    screen.fill((30, 30, 30))

    # Title
    font = pygame.font.Font(None, 48)
    title = font.render("GP CAR RACING - 5 TRAINING TRACKS", True, WHITE)
    screen.blit(title, (total_w // 2 - title.get_width() // 2, 15))

    for i, track in enumerate(tracks):
        row = i // cols
        col = i % cols

        x = padding + col * (thumb_w + padding)
        y = 60 + padding + row * (thumb_h + padding)

        # Create thumbnail
        thumb = pygame.Surface((thumb_w, thumb_h))
        thumb.fill(GRASS_GREEN)

        # Scale track to fit thumbnail
        scale_x = (thumb_w - 40) / WIDTH
        scale_y = (thumb_h - 60) / HEIGHT
        scale = min(scale_x, scale_y)
        offset_x = (thumb_w - WIDTH * scale) / 2
        offset_y = (thumb_h - HEIGHT * scale) / 2 + 20

        # Scale boundaries
        scaled_outer = [(p[0] * scale + offset_x, p[1] * scale + offset_y) for p in track.outer_boundary]
        scaled_inner = [(p[0] * scale + offset_x, p[1] * scale + offset_y) for p in track.inner_boundary]

        # Draw track
        track_polygon = scaled_outer + scaled_inner[::-1]
        if len(track_polygon) > 2:
            pygame.draw.polygon(thumb, TRACK_COLOR, track_polygon)

        if len(scaled_outer) > 2:
            pygame.draw.lines(thumb, TRACK_BORDER, True, scaled_outer, 2)
        if len(scaled_inner) > 2:
            pygame.draw.lines(thumb, TRACK_BORDER, True, scaled_inner, 2)

        # Draw start
        start_x = track.start_pos[0] * scale + offset_x
        start_y = track.start_pos[1] * scale + offset_y
        pygame.draw.circle(thumb, START_COLOR, (int(start_x), int(start_y)), 6)

        # Track name
        font_name = pygame.font.Font(None, 32)
        name_surface = font_name.render(f"{i+1}. {track.name.upper()}", True, WHITE)
        thumb.blit(name_surface, (10, 5))

        # Blit thumbnail to main surface
        screen.blit(thumb, (x, y))

        # Border
        pygame.draw.rect(screen, WHITE, (x, y, thumb_w, thumb_h), 2)

    pygame.image.save(screen, filename)
    print(f"Saved: {filename}")


def main():
    create_output_dir()

    tracks = get_all_tracks()

    print(f"\nGenerating images for {len(tracks)} tracks...\n")

    if USE_PYGAME:
        pygame.init()
        # Generate individual track images
        for i, track in enumerate(tracks):
            filename = f"tracks/track_{i+1}_{track.name}.png"
            draw_track_pygame(track, filename, show_debug=True)

        # Generate combined image
        create_combined_image_pygame(tracks, "tracks/all_tracks.png")

        pygame.quit()

    elif USE_PIL:
        for i, track in enumerate(tracks):
            filename = f"tracks/track_{i+1}_{track.name}.png"
            draw_track_pil(track, filename, show_debug=True)
        print("\nNote: Combined image requires pygame. Individual images saved.")

    else:
        print("ERROR: Neither pygame nor PIL is available.")
        print("Install with: pip install pygame")
        return

    print(f"\n{'='*50}")
    print("All track images generated successfully!")
    print(f"{'='*50}")
    print("\nFiles created:")
    for i, track in enumerate(tracks):
        print(f"  - tracks/track_{i+1}_{track.name}.png")
    print(f"  - tracks/all_tracks.png (combined view)")
    print(f"\nOpen the 'tracks' folder to view the images.")


if __name__ == "__main__":
    main()

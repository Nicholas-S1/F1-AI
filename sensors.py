
import math
import pygame

from track import point_in_mask

SENSOR_ANGLES = [-70, -35, 0, 35, 70]

# How far each sensor reaches (same order as SENSOR_ANGLES).
# LONG_RANGE is used by the straight-ahead sensor and the
# two next to it. Tested at 300: the extra "very far"
# distance band doubled the number of states and the cars
# learned ~4x slower (236 vs 906 laps in 2M steps), so it
# is back to 150, the same as the outer sensors.
SHORT_RANGE = 150
LONG_RANGE = 150
SENSOR_RANGES = [SHORT_RANGE, LONG_RANGE, LONG_RANGE, LONG_RANGE, SHORT_RANGE]

# Kept for older scripts: the longest any sensor reaches
MAX_DISTANCE = max(SENSOR_RANGES)

STEP_SIZE = 5


def get_sensor_readings(car):
    """Return five distances and their endpoints."""
    road_mask = car.track.road_mask
    readings = []

    for offset, max_distance in zip(SENSOR_ANGLES, SENSOR_RANGES):
        angle = car.angle + math.radians(offset)

        direction = pygame.Vector2(
            math.cos(angle),
            math.sin(angle)
        )

        distance = 0

        while distance < max_distance:
            point = car.position + direction * distance

            if not point_in_mask(road_mask, point):
                break

            distance += STEP_SIZE

        distance = min(distance, max_distance)
        endpoint = car.position + direction * distance

        readings.append((distance, endpoint))

    return readings


def draw_sensors(screen, car):
    readings = get_sensor_readings(car)

    for distance, endpoint in readings:
        start = (
            round(car.position.x),
            round(car.position.y)
        )

        end = (
            round(endpoint.x),
            round(endpoint.y)
        )

        pygame.draw.line(
            screen,
            (60, 255, 100),
            start,
            end,
            2
        )

        pygame.draw.circle(
            screen,
            (255, 70, 70),
            end,
            4
        )

    return readings

"""Detect dark, non-equilateral isosceles triangles using OpenCV contours."""

import cv2

from run import main
from find_triangle import identify_vertices


def find_triangles_opencv(image, epsilon_ratio=0.02, side_tolerance=0.05):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, foreground = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # CCOMP puts dark components at the top level, including a triangle
    # inside a bright phone screen surrounded by a dark bezel.
    contours, hierarchy = cv2.findContours(
        foreground, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return []

    triangles = []
    for contour, relation in zip(contours, hierarchy[0]):
        if relation[3] >= 0 or len(contour) < 3:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True)
        if len(polygon) == 3:
            vertices = identify_vertices(polygon, side_tolerance)
            if vertices is not None:
                triangles.append(vertices)
    return triangles


if __name__ == "__main__":
    main(find_triangles_opencv, __doc__)

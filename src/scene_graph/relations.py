from __future__ import annotations
import math

def is_left_of(A: dict, B: dict) -> bool:
    """
    Checks if object A is to the left of object B.
    Using the centers, A is to the left if A's x coordinate is less than B's x coordinate.
    """
    return A["position"][0] < B["position"][0]

def is_right_of(A: dict, B: dict) -> bool:
    """
    Checks if object A is to the right of object B.
    A is to the right if A's x coordinate is greater than B's x coordinate.
    """
    return A["position"][0] > B["position"][0]

def is_above(A: dict, B: dict) -> bool:
    """
    Checks if object A is above object B.
    A is above if A's z coordinate is greater than B's z coordinate.
    """
    return A["position"][2] > B["position"][2]

def is_below(A: dict, B: dict) -> bool:
    """
    Checks if object A is below object B.
    A is below if A's z coordinate is less than B's z coordinate.
    """
    return A["position"][2] < B["position"][2]

def is_near(A: dict, B: dict, threshold: float) -> bool:
    """
    Checks if object A is near object B.
    A is near B if the euclidean distance between their centers is < threshold.
    """
    ax, ay, az = A["position"]
    bx, by, bz = B["position"]
    dist = math.sqrt((ax - bx)**2 + (ay - by)**2 + (az - bz)**2)
    return dist < threshold

def is_overlapping(A: dict, B: dict, threshold: float) -> bool:
    """
    Checks if the axis-aligned bounding box intersection volume of A and B > threshold.
    """
    ax, ay, az = A["position"]
    adx, ady, adz = A["bbox"]
    
    bx, by, bz = B["position"]
    bdx, bdy, bdz = B["bbox"]
    
    minx_A, maxx_A = ax - adx / 2.0, ax + adx / 2.0
    miny_A, maxy_A = ay - ady / 2.0, ay + ady / 2.0
    minz_A, maxz_A = az - adz / 2.0, az + adz / 2.0
    
    minx_B, maxx_B = bx - bdx / 2.0, bx + bdx / 2.0
    miny_B, maxy_B = by - bdy / 2.0, by + bdy / 2.0
    minz_B, maxz_B = bz - bdz / 2.0, bz + bdz / 2.0
    
    overlap_x = max(0.0, min(maxx_A, maxx_B) - max(minx_A, minx_B))
    overlap_y = max(0.0, min(maxy_A, maxy_B) - max(miny_A, miny_B))
    overlap_z = max(0.0, min(maxz_A, maxz_B) - max(minz_A, minz_B))
    
    volume = overlap_x * overlap_y * overlap_z
    return volume > threshold

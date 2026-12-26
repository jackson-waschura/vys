"""What things are made of, and the one law for what happens when you work them.

`react` looks only at property vectors and a planet key, never at slot numbers. The planet key decides
which stuffs suit each other and what metal hides in which ore, so knowledge does not carry between planets.
"""
from .law import react, react_full, material_yield, classes, NAMED_DRIVES
from .rocks import init, step, roll_minerals, habits, LIVING, metal_route
from .slots import discover, preview, uses, distance, USES
from .words import describe_material, material_color, material_kind

__all__ = ["init", "step", "react", "react_full", "material_yield", "classes", "discover", "preview", "uses",
           "distance", "USES", "describe_material", "material_color", "material_kind", "roll_minerals", "habits",
           "LIVING", "metal_route", "NAMED_DRIVES"]

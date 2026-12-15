"""A few usable building forms; the model remains responsible for furnishings."""

from dataclasses import dataclass
from typing import Literal

from .compiler import PlannedBuilding


@dataclass(frozen=True)
class FixedLayout:
    layout_id: str
    building: PlannedBuilding
    floors: int


def select_fixed_layout(
    building: PlannedBuilding | dict,
    *,
    usage: Literal["residential", "lodging", "workshop", "open"] = "residential",
    floors: int = 1,
) -> FixedLayout:
    """Keep the existing envelope while shaping rooms and an outdoor setback."""
    original = PlannedBuilding.model_validate(building)
    if floors != 1:
        raise ValueError(
            "fixed layouts currently validate single floors only; keep the existing two-floor implementation until its staircase layout is validated"
        )
    if usage not in {"residential", "lodging", "workshop", "open"}:
        raise ValueError("usage must be residential, lodging, workshop, or open")
    width, depth = original.size
    front_width, inward_depth = (
        (depth, width) if original.door_side in {"east", "west"} else (width, depth)
    )
    w, d = front_width, inward_depth
    rooms = []
    links = []
    entrance = 0
    mirror_front = False

    def room(name, bounds, private=False):
        cap = {
            "bedroom": 2.8,
            "guest_room": 2.8,
            "office": 2.8,
            "entrance_hall": 2.6,
            "bathroom": 2.7,
            "wardrobe_storage": 2.7,
            "storage": 2.7,
        }.get(name, original.height)
        rooms.append(
            {
                "room_type": name,
                "bounds_xy": bounds,
                "private": private,
                "furnishings": [],
                "upper_furnishings": None,
                "ceiling_height": None
                if usage == "open"
                else min(original.height, cap),
            }
        )
        return len(rooms) - 1

    def join(first, second, kind="door"):
        links.append(
            {
                "first": first,
                "second": second,
                "kind": kind,
                "width": 1.0,
                "offset": 0.5,
            }
        )

    if usage == "open" or min(w, d) < 3.6:
        layout_id = "open_room"
        room(
            original.room_type if usage == "open" else "living_sleeping_kitchen",
            (0, 0, w, d),
        )
    elif (
        usage in {"residential", "lodging", "workshop"}
        and w * d >= 28
        and w >= 4.6
        and d >= 4.6
    ):
        layout_id = (
            "recessed_entry_house" if usage != "workshop" else "recessed_entry_workshop"
        )
        front = max(2.8, min(d * 0.5, d - 1.8))
        hall_width = min(2.0, max(1.6, w * 0.3))
        main = room(
            "workshop"
            if usage == "workshop"
            else "reception_dining"
            if usage == "lodging"
            else "living_dining_kitchen",
            (hall_width, 0, w, front),
        )
        setback_depth = min(1.8, front - 1.600001)
        entrance = room("entrance_hall", (0, setback_depth, hall_width, front))
        join(main, entrance)
        if usage == "workshop":
            storage = room("storage", (0, front, w / 2, d))
            office = room("office", (w / 2, front, w, d))
            join(entrance, storage)
            join(main, office)
        else:
            bath_width = min(2.2, max(1.8, w * 0.34))
            split = w - bath_width
            bed = room(
                "guest_room" if usage == "lodging" else "bedroom",
                (0, front, split, d),
                True,
            )
            if usage == "residential" and d - front >= 3.6:
                bath_end = front + max(1.8, (d - front) / 2)
                bath = room("bathroom", (split, front, w, bath_end), True)
                closet = room("wardrobe_storage", (split, bath_end, w, d), True)
                join(bed, closet)
            else:
                bath = room("bathroom", (split, front, w, d), True)
            join(main, bed)
            join(main, bath)
        mirror_front = w > d
    elif (
        usage in {"residential", "lodging"}
        and w * d >= 28
        and w >= 6.4
        and 3.6 <= d < 4.6
    ):
        layout_id = "rear_terrace_house"
        main_width = min(w - 2.8, max(3.6, w * 0.52))
        bed_depth = min(2.2, d - 1.6)
        bath_width = min(1.8, w - main_width - 1.0)
        main = room(
            "reception_dining" if usage == "lodging" else "living_dining_kitchen",
            (0, 0, main_width, d),
        )
        bed = room(
            "guest_room" if usage == "lodging" else "bedroom",
            (main_width, 0, w, bed_depth),
            True,
        )
        bath = room(
            "bathroom", (main_width, bed_depth, main_width + bath_width, d), True
        )
        join(main, bed)
        join(main, bath)
    elif usage == "workshop":
        if w * d < 28:
            layout_id = "open_room"
            room(original.room_type, (0, 0, w, d))
        else:
            layout_id = "workshop_rear_rooms"
            front = max(1.8, min(d * 0.55, d - 1.8))
            main = room("workshop", (0, 0, w, front))
            storage = room("storage", (0, front, w / 2, d))
            office = room("office", (w / 2, front, w, d))
            join(main, storage)
            join(main, office)
    elif w * d <= 24:
        layout_id = "residential_studio"
        rear = 1.8
        bath_width = 1.8
        main = room("living_sleeping_dining", (0, 0, w, d - rear))
        kitchen = room("kitchen", (0, d - rear, w - bath_width, d))
        bath = room("bathroom", (w - bath_width, d - rear, w, d), True)
        join(main, kitchen, "open")
        join(main, bath)
    else:
        layout_id = "residential_one_bed"
        front = max(1.8, min(d * 0.48, d - 1.8))
        bath_width = min(2.2, max(1.8, w * 0.34))
        split = w - bath_width
        main = room(
            "reception_dining" if usage == "lodging" else "living_dining_kitchen",
            (0, 0, w, front),
        )
        bed = room(
            "guest_room" if usage == "lodging" else "bedroom",
            (0, front, split, d),
            True,
        )
        if usage == "residential" and w * d >= 42 and d - front >= 3.6:
            layout_id = "residential_one_bed_closet"
            bath_end = front + max(1.8, (d - front) / 2)
            bath = room("bathroom", (split, front, w, bath_end), True)
            closet = room("wardrobe_storage", (split, bath_end, w, d), True)
            join(bed, closet)
        else:
            bath = room("bathroom", (split, front, w, d), True)
        join(main, bed)
        join(main, bath)

    def transform(x, y):
        if mirror_front:
            x = w - x
        return {
            "south": (x, y),
            "north": (width - x, depth - y),
            "east": (width - y, x),
            "west": (y, depth - x),
        }[original.door_side]

    for block in rooms:
        a, b, c, e = block["bounds_xy"]
        points = [transform(x, y) for x, y in ((a, b), (c, b), (c, e), (a, e))]
        a, b, c, e = (
            min(p[0] for p in points),
            min(p[1] for p in points),
            max(p[0] for p in points),
            max(p[1] for p in points),
        )
        block["bounds_xy"] = (a, b, c, e)
        exposed = []
        for side, touches, length in [
            ("west", abs(a) < 1e-6, e - b),
            ("north", abs(e - depth) < 1e-6, c - a),
            ("east", abs(c - width) < 1e-6, e - b),
            ("south", abs(b) < 1e-6, c - a),
        ]:
            if touches and (block is not rooms[entrance] or side != original.door_side):
                exposed.append((length, side))
        block["windows"] = []
        if exposed:
            length, side = max(exposed)
            block["windows"] = [
                {
                    "side": side,
                    "offset": 0.5,
                    "width": min(1.2, length - 0.3),
                    "sill_height": 1.5 if block["room_type"] == "bathroom" else 1.0,
                    "height": 0.6 if block["room_type"] == "bathroom" else 1.1,
                }
            ]
    data = original.model_dump(mode="json")
    data.update(
        blocks=rooms,
        furnishings=[],
        connections="doors",
        room_connections=links,
        entrance_block=entrance,
        entrance_offset=0.5,
        furnishing_coordinates="building",
    )
    return FixedLayout(layout_id, PlannedBuilding.model_validate(data), 1)

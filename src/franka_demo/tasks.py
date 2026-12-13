"""RGB subgoals and the number of decisions per image, in registration order."""

SCHEDULES = {
    "reach": (("reach", 4),),
    "grasp": (("grasp", 8),),
    "carry": (("carry", 10),),
    "pick-place": (("grasp", 4), ("carry", 10), ("place", 4)),
}

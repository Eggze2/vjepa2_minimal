import csv

import pytest

from franka_demo.evaluate import assess


def sample(time, **changes):
    return dict(dict(time_s=time, wall_s=time*3, tcp_x=.49, tcp_y=-.09, tcp_z=.16,
                     cube_x=.49, cube_y=-.09, cube_z=.02, cube_bottom_z_m=0, cube_top_z_m=.04,
                     target_x=.49, target_y=.09, cmd_closed=False,
                     left_contact=False, right_contact=False, table_contact=True,
                     speed_m_s=0, angular_speed_rad_s=0, gripper_width_m=.08,
                     action_index=0, phase="initial", target_closedness=0), **changes)


def lifted(time, **changes):
    attrs = dict(cube_z=.09, cube_bottom_z_m=.07, cube_top_z_m=.11, cmd_closed=True,
                 left_contact=True, right_contact=True, table_contact=False)
    return sample(time, **(attrs | changes))


def score(tmp_path, task, *rows, reach_goal=None):
    trace = tmp_path / "trace.csv"
    with trace.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return assess(trace, task, reach_goal)


@pytest.mark.parametrize("y", [-.09, .09])
def test_reach_uses_final_tcp_in_three_dimensions(tmp_path, y):
    goal = [.49, y, .16]
    start = sample(0, tcp_y=y+.08)
    on_goal = sample(.2, tcp_y=y)
    result = score(tmp_path, "reach", start, on_goal, sample(.4, tcp_y=y, tcp_z=.181), reach_goal=goal)
    assert not result["success"]
    assert (result["initial_error_mm"], result["min_error_mm"], result["final_error_mm"]) == pytest.approx((80, 0, 21))
    assert result["wall_duration_s"] == pytest.approx(1.2)
    assert score(tmp_path, "reach", start, sample(.4, tcp_y=y, tcp_x=.51), reach_goal=goal)["success"]


def test_carry_requires_initial_and_final_grasp_and_table_clearance(tmp_path):
    start, end = lifted(0), lifted(1, cube_y=.09, cube_bottom_z_m=.05, cube_z=.07, cube_top_z_m=.09)
    result = score(tmp_path, "carry", start, end)
    assert result["success"] and result["final_error_mm"] == 0
    assert result["initial_error_mm"] == pytest.approx(180)
    assert not score(tmp_path, "carry", sample(0), end)["success"]
    for change in (dict(left_contact=False), dict(cube_y=.12), dict(cube_bottom_z_m=.049)):
        assert not score(tmp_path, "carry", start, end | change)["success"]


def test_place_requires_lift_release_clearance_and_stable_table_contact(tmp_path):
    task = "pick-place"
    start, raised, released, final = sample(0), lifted(.4), sample(1, cube_y=.09), sample(1.5, cube_y=.09)
    result = score(tmp_path, task, start, raised, released, final)
    assert result["success"] and result["settled_window_s"] == pytest.approx(.5)
    assert result["final_error_mm"] == 0
    assert not score(tmp_path, task, start, raised | {"left_contact": False}, released, final)["success"]
    for changes, failed_check in (
        ({"left_contact": True}, "released_and_clear"), ({"tcp_z": .05}, "released_and_clear"),
        ({"speed_m_s": .011}, "settled_on_table"), ({"angular_speed_rad_s": .16}, "settled_on_table"),
        ({"table_contact": False}, "settled_on_table"), ({"cube_y": .12}, "within_target"),
    ):
        result = score(tmp_path, task, start, raised, released, final | changes)
        assert not result["success"] and not result["checks"][failed_check]
    assert not score(tmp_path, task, start, raised, released | {"speed_m_s": .02}, final)["success"]


def test_reach_uses_explicit_goal_for_nonstandard_layouts(tmp_path):
    with pytest.raises(ValueError, match="target TCP"):
        score(tmp_path, "reach", sample(0))
    goal = [.42, .05, .13]
    end = sample(1, tcp_x=.42, tcp_y=.05, tcp_z=.11)
    result = score(tmp_path, "reach", sample(0), end, reach_goal=goal)
    assert result["target_tcp_xyz_m"] == goal
    assert result["final_error_mm"] == pytest.approx(20)
    assert result["success"]


def grasping(time, **changes):
    attrs = dict(left_contact=True, right_contact=True, target_closedness=.35,
                 gripper_width_m=.06, tcp_z=.03, action_index=8, phase="goal_1")
    return sample(time, **(attrs | changes))


def test_grasp_reports_step_four_and_stable_final_contact_without_lifting(tmp_path):
    fourth = sample(2.6, action_index=4, phase="goal_1", tcp_x=.50)
    # A 60 mm object may already be firmly held below half of the stroke.
    result = score(tmp_path, "grasp", sample(0), fourth, grasping(4.5),
                   grasping(4.75, tcp_y=-.085), grasping(5, phase="settle"))
    assert result["success"]
    assert result["final_lift_from_start_mm"] == 0
    assert not result["step_4"]["success"]
    assert result["step_4"]["tcp_to_object_xy_mm"] == pytest.approx(10)
    assert result["step_4"]["tcp_z_mm"] == pytest.approx(160)
    final = result["final"]
    assert final["success"] and final["bilateral_contact"] and not final["cmd_closed"]
    assert final["window_s"] == pytest.approx(.5)
    assert final["relative_drift_mm"] == pytest.approx(5.)
    assert final["gripper_width_mm"] == pytest.approx(60)
    assert final["target_closedness"] == pytest.approx(.35)
    assert not result["transient_bilateral_contact"]


def test_grasp_tracks_position_relative_to_object_in_all_three_dimensions(tmp_path):
    start, end = sample(0), grasping(1.5, tcp_x=.51, cube_x=.51)
    good = score(tmp_path, "grasp", start, grasping(1), end)
    assert good["success"]
    assert good["final"]["tcp_to_object_xy_mm"] == pytest.approx(0)
    assert good["final"]["tcp_to_initial_object_xy_mm"] == pytest.approx(20)
    # Two opposite 3 mm slips return to the original pose, but span 6 mm.
    bad = score(tmp_path, "grasp", start, grasping(1), grasping(1.1, tcp_z=.033),
                grasping(1.25, tcp_z=.027), end)
    assert bad["checks"]["sustained_bilateral_contact"]
    assert not bad["checks"]["stable_relative_position"]
    assert not bad["success"]
    assert bad["final"]["relative_drift_mm"] == pytest.approx(6)


def test_grasp_rejects_transient_one_sided_and_short_contact(tmp_path):
    start = sample(0)
    broken = score(tmp_path, "grasp", start, grasping(.5), grasping(.75, right_contact=False), grasping(1))
    assert not broken["success"]
    assert broken["transient_bilateral_contact"]
    assert broken["final_bilateral_grip"]
    one = score(tmp_path, "grasp", start, grasping(.5, left_contact=False), grasping(1, left_contact=False))
    assert one["ever_finger_contact"] and not one["ever_bilateral_grip"]
    assert not one["success"]
    assert not score(tmp_path, "grasp", grasping(0), grasping(.49))["success"]
    floating = score(tmp_path, "grasp", lifted(0), grasping(1), grasping(1.5))
    assert not floating["success"] and not floating["final"]["success"]


def test_carry_and_place_use_real_contacts_for_wide_objects(tmp_path):
    start = lifted(0, cmd_closed=False)
    raised = lifted(.5, cmd_closed=False, cube_y=.09)
    assert score(tmp_path, "carry", start, raised)["success"]
    released, final = sample(1, cube_y=.09), sample(1.5, cube_y=.09)
    assert score(tmp_path, "pick-place", sample(0), raised, released, final)["success"]
    assert not score(tmp_path, "pick-place", sample(0), raised, released,
                     final | {"cmd_closed": True})["success"]


def test_pick_place_uses_measured_top_for_asymmetric_objects(tmp_path):
    trace = [sample(0), lifted(.4), sample(1, cube_y=.09), sample(1.5, cube_y=.09)]
    result = score(tmp_path, "pick-place", *(r | {"cube_top_z_m": .102} for r in trace))
    assert result["final_tcp_clearance_mm"] == pytest.approx(58)
    assert not result["checks"]["released_and_clear"]
    assert not result["success"]

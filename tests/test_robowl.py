import math
import numpy as np
import pytest
from robowl import hand
from robowl.commands import parse
from robowl.deliveries import REPERTOIRE
from robowl.model import BALL_M, BALL_R, Body, STUMPS_X
from robowl.mpc import MPC
from robowl.physics import Conditions, aero_acc, bounce, fly, side_coeff
from robowl.play import Robot
from robowl.sim import get_model


def seam(deg):
    a = math.radians(deg)
    return np.array([-math.sin(a), math.cos(a), 0])


# ---- ball physics against published measurements ----
@pytest.mark.parametrize("kmh,loss", [(60, 11.85), (150, 9.9)])
def test_speed_lost_over_a_pitch(kmh, loss):
    """2023 Flow study, seam at 30 degrees: 11.85 % lost at 60 km/h, 9.9 % at 150 km/h."""
    c, v, x = Conditions(roughness=0), np.array([kmh/3.6, 0, 0.]), 0.0
    while x < 20.12:
        v = v + aero_acc(v, np.zeros(3), seam(30), c, c.rho, c.nu)*[1, 0, 0]*1e-3
        x += v[0]*1e-3
    assert abs(100*(1 - v[0]*3.6/kmh) - loss) < 2


def test_swing_coefficient_in_measured_range():
    assert .25 < side_coeff(1.3e5, 20, 0) < .36                 # new ball, conventional
    assert -.13 < side_coeff(2.4e5, 20, 0) < -.04               # new ball, beyond the switch
    assert -.30 < side_coeff(1.8e5, 20, .95) < -.10             # worn ball, reverse


def test_lift_in_measured_range():
    """Sayers & Hill at 30 m/s: 0.30-0.45 N between 8.3 and 16.7 revolutions a second."""
    c = Conditions()
    for hz, lo, hi in ((8.3, .25, .40), (16.7, .35, .52)):
        a = aero_acc(np.array([30., 0, 0]), np.array([0, -2*math.pi*hz, 0]), seam(0), c, c.rho, c.nu)
        assert lo < a[2]*BALL_M < hi


def test_bounce_never_adds_energy():
    I = .4*BALL_M*BALL_R**2
    E = lambda v, w: .5*BALL_M*v@v + .5*I*w@w
    for p in ("green", "hard", "dust"):
        for w in ([0, 0, 0], [200, 0, 0], [0, -120, 0], [0, 300, 50]):
            v, w = np.array([25., .5, -6]), np.array(w, float)
            assert E(*bounce(v, w, p)) < E(v, w)


def test_conditions_do_what_they_should():
    x, v, w = [0, 0, 2.1], [21, 0, .6], [-190., 0, 0]
    turn = {p: fly(x, v, w, [1, 0, 0], Conditions(p)).turn for p in ("green", "hard", "dust")}
    assert turn["dust"] > turn["hard"] > turn["green"] > 0
    assert Conditions(altitude=1700).rho < Conditions().rho
    a = fly(x, v, [0, 0, 0], seam(0), Conditions(wind_y=6)).at_stumps[1]
    assert a > .05


# ---- the body ----
@pytest.mark.parametrize("side", ["right", "left"])
def test_body_is_human_sized(side):
    b = Body(side=side)
    assert abs(b.upper - .3255) < .001 and abs(b.fore - .2555) < .001 and abs(b.shoulder - 1.4315) < .001
    m = get_model(False, "hard", b)
    for f in hand.FINGERS:
        for j in hand.joints(side, f):
            assert m.joint(j) is not None                       # five fingers, three joints each
    assert len([1 for j in ("b_sh_yaw", "b_sh_roll", "b_sh_pitch", "b_elbow", "b_pron", "b_wr_dev", "b_wr_flex") if m.joint(j)]) == 7


def test_mpc_respects_motor_limits():
    c = MPC(2)
    M, lim = np.diag([1., .5]), np.array([10., 5.])
    refs = np.zeros((c.N, 2, 3)); refs[:, :, 0] = 1.0
    tau = c.solve(M, np.zeros(2), np.zeros(2), np.zeros(2), refs, lim)
    assert np.all(np.abs(tau) <= lim + 1e-9) and np.all(tau > .9*lim)


# ---- the whole robot ----
def test_eye_finds_the_stumps():
    rb = Robot(seed=1)
    for p in ("green", "hard", "dust"):
        s, true = rb.look(p)
        assert s.found and abs(s.bearing - true)*STUMPS_X < .03 and abs(s.distance - 18.8) < 1.5


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("name", list(REPERTOIRE))
def test_delivery(name, side):
    """Ten balls on an imperfect machine: right speed, right area, right movement, legal elbow."""
    d, c, _ = parse(name)
    rb = Robot(side, seed=7, see=False)
    rs = [b.result for b in (rb.bowl(d, c) for _ in range(10)) if b.result.ok]
    assert len(rs) >= 9
    med = lambda f: float(np.median([f(r) for r in rs]))
    assert abs(med(lambda r: r.speed) - d.speed) < 4
    assert abs(med(lambda r: r.length) - d.length) < 1.3
    assert abs(med(lambda r: r.at_stumps[1]) - d.line) < .22
    assert max(r.elbow_ext for r in rs) < 15
    want = {"outswinger": (1, 0), "inswinger": (-1, 0), "reverse swing": (-1, 0), "off-break": (0, -1),
            "leg-break": (0, 1), "off-cutter": (0, -1), "leg-cutter": (0, 1)}.get(name, (0, 0))
    if want[0]:
        assert med(lambda r: r.swing)*want[0] > .05
    if want[1]:
        assert med(lambda r: r.turn)*want[1] > 1


def test_parser():
    d, c, arm = parse("Bowl an outswinger at 110 on off stump, green pitch, release at 2.2 m, left arm")
    assert (d.name, d.speed, d.line, d.height, c.pitch, arm) == ("outswinger", 110, .095, 2.2, "green", "left")
    assert parse("yorker on leg stump")[2] is None
    with pytest.raises(ValueError):
        parse("make me a sandwich")

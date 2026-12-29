"""BlueSky's Modified Voltage Potential (MVP) conflict resolution, as a baseline.

The aircraft fly the zero action of an MDP (so with route_mode="visibility"
they follow the planned route at nominal speed, with route_mode="goal" the
direct line), and BlueSky's state-based conflict detection and MVP resolution
run underneath, every second. While MVP resolves a conflict it overrides the
heading and speed commands of the environment; once the pair is past its
closest point of approach, the aircraft returns to the zero action.

Only the controlled aircraft resolve. The scripted intruders of the
single-aircraft setting are passive: they keep flying their routes and never
enter resolution mode. (BlueSky's MVP would otherwise mark them active and
freeze them on their current track and speed for the duration of the
conflict, which changes the scenario.) In the multi-aircraft setting every
aircraft is controlled and runs MVP, with BlueSky's cooperative default.

Two resolution bases (mvp_base):
    current  BlueSky's MVP: the resolution is added to the current velocity
             and held until the pair is past its CPA. During that time the
             aircraft does not follow turns of its route.
    route    the resolution is added to the velocity commanded by the route
             (the zero action), so the aircraft keeps following its route
             and deviates from it only by the MVP correction.

Settings (validate.py overrides, all optional):
    mvp_dtlook   look-ahead time [s]                  (BlueSky default 300)
    mvp_rfach    resolution margin, factor on 5 NM   (BlueSky default 1.01)
    mvp_rmethh   BOTH (heading and speed), HDG or SPD  (default BOTH)
    mvp_base     current or route                      (default current)
"""

import numpy as np

import bluesky as bs
from bluesky.tools.aero import nm
from bluesky.traffic.asas import ConflictDetection, ConflictResolution
from bluesky.traffic.asas.mvp import MVP

MVP_KEYS = ("mvp_dtlook", "mvp_rfach", "mvp_rmethh", "mvp_base")
DEFAULTS = dict(mvp_dtlook=300.0, mvp_rfach=1.01, mvp_rmethh="BOTH", mvp_base="current")


class MVPPASSIVE(MVP):
    """BlueSky's MVP, except that aircraft switched off with RESOOFF never
    enter resolution mode (they keep following their own routes)."""

    def resumenav(self, conf, ownship, intruder):
        super().resumenav(conf, ownship, intruder)
        self.active[self.resooffac] = False


class MVPROUTE(MVPPASSIVE):
    """MVP correction added to the autopilot (route) velocity instead of the
    current velocity. Horizontal resolutions only."""

    def resolve(self, conf, ownship, intruder):
        dv = np.zeros((ownship.ntraf, 3))
        for (ac1, ac2), qdr, dist, tcpa, tlos in zip(conf.confpairs, conf.qdr, conf.dist,
                                                      conf.tcpa, conf.tLOS):
            idx1 = ownship.id.index(ac1)
            idx2 = intruder.id.index(ac2)
            if idx1 > -1 and idx2 > -1:
                dv_mvp, _ = self.MVP(ownship, intruder, conf, qdr, dist, tcpa, tlos, idx1, idx2)
                dv[idx1] -= dv_mvp
                if self.noresoac[idx2]:
                    dv[idx1] += dv_mvp
                if self.resooffac[idx1]:
                    dv[idx1] = 0.0
        trk = np.radians(ownship.ap.trk)
        ve = ownship.ap.tas * np.sin(trk) + dv[:, 0]
        vn = ownship.ap.tas * np.cos(trk) + dv[:, 1]
        if self.swresospd and not self.swresohdg:       # speed only
            newtrack = ownship.ap.trk
            newgs = np.hypot(ve, vn)
        elif self.swresohdg and not self.swresospd:     # heading only
            newtrack = np.degrees(np.arctan2(ve, vn)) % 360.0
            newgs = ownship.ap.tas
        else:
            newtrack = np.degrees(np.arctan2(ve, vn)) % 360.0
            newgs = np.hypot(ve, vn)
        newgs = np.maximum(ownship.perf.vmin, np.minimum(ownship.perf.vmax, newgs))
        return newtrack, newgs, ownship.vs, ownship.selalt


def split_mvp(overrides):
    """-> (MVP settings or None, the remaining env overrides)."""
    mvp = {k: overrides[k] for k in MVP_KEYS if k in overrides}
    rest = {k: v for k, v in overrides.items() if k not in MVP_KEYS}
    if not mvp:
        return None, rest
    return {**DEFAULTS, **mvp}, rest


def enable_mvp(resolving_ids, passive_ids=(), mvp_dtlook=300.0, mvp_rfach=1.01,
               mvp_rmethh="BOTH", mvp_base="current"):
    """Switch on CD + MVP for the current episode. Call after every env.reset():
    the reset clears the traffic and stacks RESO OFF, which this overrides."""
    rmethh = str(mvp_rmethh).upper()
    if rmethh not in ("BOTH", "HDG", "SPD"):
        raise ValueError(f"mvp_rmethh must be BOTH, HDG or SPD, got {mvp_rmethh!r}")
    method = {"current": "MVPPASSIVE", "route": "MVPROUTE"}.get(str(mvp_base))
    if method is None:
        raise ValueError(f"mvp_base must be current or route, got {mvp_base!r}")
    for cmd in ("CDMETHOD STATEBASED", f"RESO {method}", f"RMETHH {rmethh}", "RMETHV OFF",
                f"DTLOOK {float(mvp_dtlook)}", f"RFACH {float(mvp_rfach)}"):
        bs.stack.stack(cmd)
    bs.stack.process()       # apply now, after the reset's own RESO OFF

    cr, cd = bs.traf.cr, bs.traf.cd       # proxies to the selected implementations
    cd_name = ConflictDetection.selected().__name__
    cr_name = ConflictResolution.selected().__name__
    if cr_name != method or cd_name != "StateBased":
        raise RuntimeError(f"MVP not active: CD {cd_name}, CR {cr_name}")
    if abs(float(cd.dtlookahead_def) - float(mvp_dtlook)) > 1e-6 or \
            abs(float(cr.resofach) - float(mvp_rfach)) > 1e-6:
        raise RuntimeError("DTLOOK or RFACH not applied")
    if abs(cd.rpz_def - 5.0 * nm) > 1.0:
        raise RuntimeError(f"protected zone is {cd.rpz_def / nm:.2f} NM, expected 5")
    for ac in passive_ids:
        i = bs.traf.id2idx(ac)
        if i >= 0:
            cr.resooffac[i] = True
    for ac in resolving_ids:
        i = bs.traf.id2idx(ac)
        if i < 0 or cr.resooffac[i]:
            raise RuntimeError(f"{ac} would not resolve")

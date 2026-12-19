"""Every constant the scorer uses. Real where marked REAL, organiser-declared otherwise.
docs/SHIP_AND_COST_MODEL.md explains each one; this file is the executable copy."""

SHIP = dict(
    # Large Rhine vessel (Grossmotorgueterschiff, GMS 110 m), CEMT Va. reports/vessel_candidates.md
    cemt_class="Va",                 # REAL: AGN Table 1 "Large Rhine vessels"; RWS class M8 "Groot Rijnschip"
    length_m=110.0,                  # REAL: PLATINA3 D2.2 Table 2; RWS M8
    beam_m=11.45,                    # REAL: PLATINA3 D2.2 Table 2 (canal maximum 11.45 m)
    max_draught_cm=350.0,            # REAL: design draught 3.50 m (PLATINA3 Table 2; RWS M8 110 x 11.4 x 3.5)
    light_draught_cm=100.6,          # DERIVED: PLATINA3 Table 2, line through 400 t @ 1.35 m and 2,900 t @ 3.50 m
    tpc_t_per_cm=11.63,              # DERIVED: same line, (2900-400) t / 215 cm; checks: 2,086 t @ 2.80 m (GMS ~2,100 t)
    design_deadweight_t=2900.0,      # REAL: PLATINA3 Table 2 at 3.50 m
    mctc_tm_per_cm=98.1,             # physics: box-hull approx rho*B*L^2*0.85/1200
    n_bays=12, n_across=4, n_tiers=4,  # 48 stacks x 4 tiers = 192 TEU (declared; see vessel_candidates.md s.3 on canal bridges)
    bay_pitch_m=6.5,                 # 20 ft container 6.06 m + lashing gap
    stack_limit_t=90.0,              # declared
    trim_limit_cm=30.0,              # declared balance limit, applies on every leg
    safety_margin_cm=30.0,           # declared from sources: UKC >= 30 cm on rock (PLATINA3 D2.2), usual Rhine loading
                                     # margin; applied to the GUARANTEED depth, squat not modelled separately
    speed_note="sailing speeds are EURIS calspeed_up per waterway (REAL), independent of load",
)

COST = dict(
    c_t_eur_per_h=300.0,             # ship time: sailing, locks, queues, port dwell
    c_b_eur_per_h=80.0,              # booked quay slot: per hour |departure - T0|
    rehandle_eur_per_move=120.0,     # port-order rule: one extra move per blocking box
    lambda_eur=1_000_000.0,          # the problematic's LAMBDA; kept for the spec cost J (reported, not ranked)
    grounding_kappa=1.0,             # RANKED score: a failed voyage costs kappa x the scenario's best cargo value
                                     # (reports/challenge2_cost_sensitivity.md explains the choice)
    lock_cycle_h=1.0,                # spec: "every lock costs an hour"
    lock_queue_mean_h=0.5,           # declared; drawn once per scenario and lock, published
    lock_queue_max_h=3.0,
    port_dwell_h=6.0,                # intermediate port call (Duisburg), declared
)

SLOTS = dict(n=25, step_h=6, centre=12, lead_h=48)
# slot k departs at T0 + (k-12)*6 h. Your data stop at the issue time = 48 h before slot 0 = T0 - 120 h:
# the barge's cargo is committed 2 to 8 days before it can leave (reports/decision_value.md).
# Challenge 1 forecasts four quantiles of the minimum water depth on each leg. The lower tail is what a
# loading decision needs (reports/decision_value.md: the C2-optimal planning level is 0.05-0.25).
QUANTILES = (0.05, 0.10, 0.25, 0.50)
QCOLS = tuple(f"dmin_q{int(round(q * 100)):02d}_cm" for q in QUANTILES)   # dmin_q05_cm ... dmin_q50_cm

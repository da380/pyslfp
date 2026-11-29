#!/usr/bin/env python
"""
truncation_check.py
===================
How the data and the quantities of interest of the joint experiment depend
on the truncation degree, by forward modelling alone.

A model is drawn from the prior at the highest of --degrees, the reference.
Its fields are truncated to each lower degree, the forward problem is solved
there with that degree's own grids and masks, and the predicted data are set
against the reference's:

- the altimetry, at the reference's points, as the difference in mm and
  against the local error of a point (--alt-noise-std-mm);
- GRACE's coefficients, as the difference in the metric of their error
  covariance: the root mean square over the coefficients of the whitened
  difference, which is one for a draw of the noise itself;
- global mean sea level, its barystatic and steric parts and the parts of
  the regional mean of --region, in mm.

What a degree leaves out is of two kinds, and both are in these numbers: the
part of the fields above the degree, and the error of the calculation on a
coarser grid with coarser masks. The reference is itself truncated, so this
shows convergence up to its degree and no further.

The options are those of joint_inversion.py (run_all.sh gives the revised
configuration); --lmax is ignored in favour of --degrees.

    python truncation_check.py --degrees 63 127 255 511 --samples 3 <options>
"""

import argparse
import copy
import os
import time

import numpy as np
from scipy.linalg import cholesky, solve_triangular

import common
import joint_inversion

OUTPUT_DIR = "output_plots_truncation_check"
METRICS_FILE = os.path.join(OUTPUT_DIR, "truncation_metrics.txt")


def parse_arguments() -> argparse.Namespace:
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument(
        "--degrees",
        type=int,
        nargs="+",
        default=[63, 127, 255, 511],
        help="Truncation degrees; the highest is the reference.",
    )
    extra.add_argument(
        "--samples", type=int, default=3, help="Models drawn from the prior."
    )
    extra.add_argument(
        "--region",
        default=joint_inversion.OCEAN_REGION,
        help="Ocean region of the regional decomposition.",
    )
    extra.add_argument(
        "--end-to-end",
        type=int,
        default=0,
        metavar="N",
        help="Also the end-to-end case: N truths drawn at the highest degree, "
        "their data generated there with noise, and inverted at --invert-degree; "
        "the errors of the quantities of interest against their stated "
        "standard deviations.",
    )
    extra.add_argument("--invert-degree", type=int, default=255)
    extra.add_argument("--end-to-end-draws", type=int, default=20)
    own, rest = extra.parse_known_args()
    import sys

    sys.argv = [sys.argv[0]] + rest
    args = joint_inversion.parse_arguments()
    args.degrees, args.samples, args.region = (
        sorted(own.degrees),
        own.samples,
        own.region,
    )
    args.end_to_end, args.invert_degree = own.end_to_end, own.invert_degree
    args.end_to_end_draws = own.end_to_end_draws
    return args


def end_to_end(args, reference, reference_args, prior, physics_at, rng) -> str:
    """
    The end-to-end case. Truths are drawn from the prior at the reference's
    degree, and their data generated there, so that the data hold what the
    lower degree cannot represent; noise is added, and the joint inversion
    is made at --invert-degree, with that degree's grids, masks and prior.
    The error of each quantity of interest, the estimate at the lower degree
    less the truth's value at the reference's, is set against the standard
    deviation the inversion states. If the truncation is adequate the ratios
    are one, as for truths and data made at the degree of the inversion.
    """
    import pygeoinf as inf

    top, degree = args.degrees[-1], args.invert_degree
    physics, local, _ = physics_at(degree, reference.points)
    low_prior, calib = common.ocean_prior(physics, local, rng)
    alt_parts = {}
    alt_noise, alt_local = common.altimetry_noise(
        physics,
        args.prior_order,
        calib=calib,
        parts=alt_parts,
        **common.altimetry_noise_options(local, "alt_"),
    )
    grace_noise, grace_info = common.joint_grace_noise(
        physics, calib["derived_stds"]["ice_std"], args.prior_order, local
    )
    joint = physics.joint(local)
    noise = inf.GaussianMeasure.from_product(
        [alt_noise, grace_noise], domain=joint.codomain
    )
    gia = None
    if args.gia_years > 0.0:
        gia = common.ocean_gia_error(physics, local, grace=True)
        noise = noise + gia
    preconditioner = common.block_preconditioner(
        "joint",
        physics,
        local,
        low_prior,
        calib,
        alt_local=alt_local,
        alt_parts=alt_parts,
        grace_noise=grace_noise,
        grace_matrix=grace_info.get("covariance"),
        gia=gia,
        rng=rng,
    )
    inversion = inf.LinearGaussianInversion(
        inf.LinearForwardProblem(joint, error=noise), low_prior
    ).with_solver(inf.CGSolver(rtol=args.qoi_rtol, preconditioner=preconditioner))
    setup, mm = physics.setup, physics.scale_mm
    stacked = inf.ColumnLinearOperator(
        [
            setup.gmsl(physics.fingerprint) * mm,
            setup.gmsl_split * mm,
            physics.regional_decomposition(args.region),
        ]
    )
    target = stacked.codomain.coordinate_projection() @ stacked
    matrix = (target @ inversion.kalman_operator).matrix(form="components", by="rows")
    posterior = inf.GaussianMeasure(low_prior.domain, covariance=inversion.covariance)
    stds = common.standard_deviations(common.dense(posterior, target))

    names, true_values = quantities(reference, args.region)
    forward = reference.joint(reference_args)
    space = joint.codomain
    errors = []
    for _ in range(args.end_to_end):
        truth = prior.sample(rng=rng)
        clean = space.to_components(forward(truth))
        value = true_values(truth)
        for _ in range(args.end_to_end_draws):
            data = clean + space.to_components(noise.sample(rng=rng))
            errors.append(matrix @ data - value)
    errors = np.array(errors)
    lines = [
        "",
        f"End to end: {args.end_to_end} truths drawn at degree {top}, data generated "
        f"there, {args.end_to_end_draws} draws of the noise each, inverted at degree "
        f"{degree} (joint inversion). Values in mm.",
        f"{'':<12}{'stated std':>12}{'rms error':>12}{'ratio':>10}",
    ]
    for i, name in enumerate(names):
        rms = float(np.sqrt(np.mean(errors[:, i] ** 2)))
        lines.append(f"{name:<12}{stds[i]:>12.4f}{rms:>12.4f}{rms / stds[i]:>10.3f}")
    return "\n".join(lines)


def quantities(physics, region: str):
    """Global mean sea level, its barystatic and steric parts, and the parts
    of the regional mean, in mm: (names, operator from the model)."""
    setup, mm = physics.setup, physics.scale_mm
    parts = [
        setup.gmsl(physics.fingerprint) * mm,
        setup.gmsl_split * mm,
        physics.regional_decomposition(region),
    ]
    names = ["GMSL", "barystatic", "steric", "SSLC", "DMSLC", "BMSLC"]

    def values(model):
        return np.concatenate([np.atleast_1d(part(model)) for part in parts])

    return names, values


def truncations(reference, physics):
    """The map taking a model of the reference to that of `physics`: each
    field's coefficients up to the lower degree."""
    transfers = [
        reference.setup.component(name).space.degree_transfer_operator(
            physics.setup.component(name).space
        )
        for name in reference.setup.names
    ]
    return lambda model: tuple(t(field) for t, field in zip(transfers, model))


def main():
    args = parse_arguments()
    rng = common.configure(args)
    common.start_run(OUTPUT_DIR, args, metrics_file=METRICS_FILE)
    top = args.degrees[-1]

    def physics_at(degree, points=None):
        local = copy.copy(args)
        local.lmax = degree
        start = time.perf_counter()
        physics = common.ocean_physics(local, points=points)
        return physics, local, time.perf_counter() - start

    print(f"Building the reference (lmax={top})...")
    reference, reference_args, seconds = physics_at(top)
    print(f"  {len(reference.points)} altimetry points; built in {seconds:.0f} s")
    prior, calib = common.ocean_prior(reference, reference_args, rng)
    _, info = common.joint_grace_noise(
        reference, calib["derived_stds"]["ice_std"], args.prior_order, reference_args
    )
    if "covariance" not in info:
        raise SystemExit("truncation_check.py needs --grace-coefficient-errors.")
    lower = cholesky(info["covariance"], lower=True)
    alt_std = args.alt_noise_std_mm
    mm = reference.scale_mm

    print(f"Drawing {args.samples} model(s) from the prior...")
    models = [prior.sample(rng=rng) for _ in range(args.samples)]

    results = {}
    names = None
    for degree in reversed(args.degrees):
        if degree == top:
            physics, local, seconds = reference, reference_args, 0.0
            truncate = lambda model: model  # noqa: E731
        else:
            physics, local, seconds = physics_at(degree, reference.points)
            truncate = truncations(reference, physics)
        forward = physics.joint(local)
        names, values = quantities(physics, args.region)
        start = time.perf_counter()
        rows = []
        for model in models:
            part = truncate(model)
            altimetry, grace = forward(part)
            rows.append((np.asarray(altimetry) * mm, np.asarray(grace), values(part)))
        each = (time.perf_counter() - start) / len(models)
        results[degree] = rows
        print(f"  lmax={degree}: built in {seconds:.0f} s, {each:.1f} s a model")

    lines = []
    out = lines.append
    out(
        f"Truncation check: {args.samples} model(s) drawn from the prior at degree "
        f"{top}, truncated to each degree; differences from degree {top}."
    )
    out(
        f"{len(reference.points)} altimetry points (spacing {args.spacing} degrees), "
        f"GRACE to degree {args.obs_degree} ({len(lower)} coefficients)."
    )
    out(
        "Altimetry: root mean square and largest difference over the points, in mm, "
        f"and the first over the local error of a point ({alt_std} mm)."
    )
    out(
        "GRACE: root mean square over the coefficients of the difference whitened by "
        "the error covariance (one for a draw of the noise)."
    )
    out("")
    signal_alt = np.sqrt(np.mean([np.mean(r[0] ** 2) for r in results[top]]))
    signal_grace = np.sqrt(
        np.mean(
            [
                np.mean(solve_triangular(lower, r[1], lower=True) ** 2)
                for r in results[top]
            ]
        )
    )
    out(
        f"Size of the data at degree {top}: altimetry {signal_alt:.2f} mm rms; "
        f"GRACE {signal_grace:.2f} whitened rms."
    )
    out("")
    header = (
        f"{'degree':>6} | {'alt rms':>8} {'alt max':>8} {'rms/noise':>9} | "
        f"{'GRACE whitened':>14} | "
    ) + " ".join(f"{name:>10}" for name in names)
    out(header)
    out("-" * len(header))
    reference_rows = results[top]
    for degree in args.degrees:
        alt_sq, alt_max, grace_sq = [], [], []
        qoi = []
        for row, ref in zip(results[degree], reference_rows):
            difference = row[0] - ref[0]
            alt_sq.append(np.mean(difference**2))
            alt_max.append(np.max(np.abs(difference)))
            white = solve_triangular(lower, row[1] - ref[1], lower=True)
            grace_sq.append(np.mean(white**2))
            qoi.append(row[2] - ref[2])
        alt_rms = np.sqrt(np.mean(alt_sq))
        qoi_rms = np.sqrt(np.mean(np.array(qoi) ** 2, axis=0))
        out(
            f"{degree:>6} | {alt_rms:>8.3f} {np.max(alt_max):>8.3f} "
            f"{alt_rms / alt_std:>9.3f} | {np.sqrt(np.mean(grace_sq)):>14.4f} | "
            + " ".join(f"{value:>10.4f}" for value in qoi_rms)
        )
    out("")
    out(
        "The last six columns are root mean square differences over the models of the "
        f"quantities of interest, in mm ({args.region} for the last three)."
    )
    values = np.array([row[2] for row in reference_rows])
    out(
        f"Their sizes at degree {top} (rms over the models, mm): "
        + ", ".join(
            f"{name} {value:.3f}"
            for name, value in zip(names, np.sqrt(np.mean(values**2, axis=0)))
        )
    )
    if args.end_to_end > 0:
        print("\nThe end-to-end case...", flush=True)
        lines.append(end_to_end(args, reference, reference_args, prior, physics_at, rng))
    text = "\n".join(lines)
    print("\n" + text)
    with open(METRICS_FILE, "a") as handle:
        handle.write("\n" + text + "\n")
    print(f"\nsaved {METRICS_FILE}")


if __name__ == "__main__":
    main()

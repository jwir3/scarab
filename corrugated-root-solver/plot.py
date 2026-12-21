import numpy as np
import matplotlib.pyplot as plt
import os
import logging
import argparse
from corrugated_root_solver import Waveguide  # type: ignore
from pathlib import Path

# Retrieve the environment variable set by our .envrc file
log_level_str = os.environ.get("LOG_LEVEL", "info").upper()

# Map the string to the corresponding logging integer level
numeric_level = getattr(logging, log_level_str, logging.INFO)

# Configure the global Python logger
logging.basicConfig(
    level=numeric_level,
    format='[%(asctime)s] [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%dT%H:%M:%SZ'
)

Y_0 = 1.0
K = 1.0

# Flag that outputs debug information in the command line. This can be VERY verbose, so be careful.
DEBUG=False

# Debugging flag to toggle the display of the normal vectors at specific x-coordinates on the
# waveguide boundary. When set to True, the normal vectors will be plotted for visual inspection.
DEBUG_NORMALS = False

# The number of periods of guide.period() that will be graphically displayed in the
# output graph. This is important because it is used for the wrapping code.
GRAPHICAL_PERIODS = 2

# The number of segments within a range over theta and x
SEGMENTS=20

# The number of iterations that should be computed for each trajectory.
ITERATIONS=1000

X_MIN=0
X_MAX=6.0

THETA_MIN = 0.1
THETA_MAX = 179.9

## Some Utility Functions
def get_u_for_theta(theta):
    p = np.cos(theta)
    return np.sign(p) * (1.0 - abs(p))

def get_gamma_for_theta(theta, guide):
    # If the physical ray is traveling left (angle > 90 degrees / pi/2 radians)
    if theta > (np.pi / 2.0):
        # Translate back to the negative theoretical gamma
        gamma = (theta - np.pi) / guide.get_wavenumber()
    else:
        # Positive theoretical gamma
        gamma = theta / guide.get_wavenumber()

    return gamma

def get_Xn_for_x(x, guide):
    Xn = (x * guide.get_wavenumber()) % (2 * np.pi)
    return Xn

def plot_normal_at_x(guide, x_normal=0.0):
    y_normal = guide.boundary(x_normal)
    n = np.asarray(guide.inward_normal(True, x_normal), dtype=float)
    normal_half_length = 0.5

    plt.plot(
        [x_normal, x_normal + normal_half_length * n[0]],
        [y_normal, y_normal + normal_half_length * n[1]],
        "y--",
        label="Normal",
    )
    plt.plot(x_normal, y_normal, "yo")

def plot_waveguide_boundary(guide):
    # Set up the figure with a custom width and height
    # Option A: fill a tall window by relaxing equal aspect
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.set_aspect('auto')  # or e.g. ax.set_aspect(3.0) for a fixed vertical stretch

    # Option B (alternative): keep 1:1 angles and size the window to the data
    # fig_height = max(2.2, 12.0 * (height / width) + 1.0)
    # fig, ax = plt.subplots(figsize=(12, fig_height))
    # ax.set_aspect('equal')

    # fig, ax = plt.subplots(figsize=(12, 4.5))
    fig.canvas.manager.set_window_title("Trajectory Diagram") # type: ignore

    x_coords = np.linspace(0, GRAPHICAL_PERIODS * guide.period(), 500)
    y_coords = [guide.boundary(x) for x in x_coords]

    ax.plot(x_coords, y_coords, label="Corrugated Ceiling", color='black')
    ax.axhline(0, color='black', linewidth=2, label="Flat Floor")
    ax.set_xlim(0, GRAPHICAL_PERIODS * guide.period())
    ax.set_xlabel("Horizontal Position (x)")
    ax.set_ylabel("Height (y)")
    ax.set_title("Dynamical Waveguide Geometry")
    ax.grid(True)

def plot_wrapped_ray(guide, x_start, y_start, x_end, theta, y_end):
    width = GRAPHICAL_PERIODS * guide.period()
    label = "Wrapped Ray"

    start_tile = int(np.floor(x_start / width))
    end_tile = int(np.floor(x_end / width))

    logging.debug(f"({x_start}, {y_start}) -> ({x_end}, {y_end})")

    # 0. Base Case: Ray stays inside one tile (also handles vertical rays safely)
    if start_tile == end_tile or abs(np.cos(theta)) < 1e-12:
        plt.plot([x_start % width, x_end % width], [y_start, y_end], 'b-', label=label)
        return

    slope = np.sin(theta) / np.cos(theta)
    step_dir = 1 if x_end > x_start else -1

    current_x_global = x_start
    current_y = y_start

    # 1. First Segment: Start point to the first boundary exit
    first_boundary_global = (start_tile + 1) * width if step_dir == 1 else start_tile * width
    y_cross = y_start + slope * (first_boundary_global - x_start)

    exit_x_plot = width if step_dir == 1 else 0.0
    plt.plot([x_start % width, exit_x_plot], [current_y, y_cross], 'b-', label=label)

    current_x_global = first_boundary_global
    current_y = y_cross

    # 2. Intermediate Segments: Ray fully crosses the unit cell from one side to the other
    for _ in range(abs(end_tile - start_tile) - 1):
        next_boundary_global = current_x_global + step_dir * width
        y_cross = y_start + slope * (next_boundary_global - x_start)

        enter_x_plot = 0.0 if step_dir == 1 else width
        exit_x_plot = width if step_dir == 1 else 0.0

        plt.plot([enter_x_plot, exit_x_plot], [current_y, y_cross], 'b-')

        current_x_global = next_boundary_global
        current_y = y_cross

    # 3. Final Segment: Re-entry to the wrapped landing point
    enter_x_plot = 0.0 if step_dir == 1 else width
    plt.plot([enter_x_plot, x_end % width], [current_y, y_end], 'b-')


def compute_trajectory(guide, x_start, theta_n_deg=45.0, iters=1, should_plot=True, phase_space=None):
    theta_start = theta_n_deg * (np.pi / 180.0)

    logging.debug(f"Iterations under consideration: {iters}");

    if phase_space != None:
        phase_space.append((False, x_start, theta_start))

    width = GRAPHICAL_PERIODS * guide.period()
    start_wrapped = x_start % width
    if should_plot:
        plt.plot(start_wrapped, 0, 'ro')

    results = guide.compute_trajectory(x_start, theta_n_deg, iters)

    iter_count = 0
    for i in results:
        logging.debug(f"Iteration count: {iter_count}")

        (s_n, x_n, theta_n, s_np1, x_np1_raw, theta_np1) = i

        if phase_space != None:
            phase_space.append((s_np1, x_np1_raw % width, theta_np1))

        if should_plot:
            if s_n:
                y_n = guide.boundary(x_n)
            else:
                y_n = 0.0

            if s_np1:
                y_np1 = guide.boundary(x_np1_raw)
            else:
                y_np1 = 0.0

            plot_wrapped_ray(guide, x_n, y_n, x_np1_raw, theta_n, y_np1)

            plt.plot(x_np1_raw % width, y_np1, 'go')

            if DEBUG_NORMALS and y_np1 > 0:
                n = x_np1_raw % width
                plot_normal_at_x(guide, x_normal=n)
        iter_count = iter_count + 1

def plot_trajectory_space(guide, x_s=1.3, theta_s=45.0, iters=20, should_plot=True):
    plot_waveguide_boundary(guide)
    compute_trajectory(guide, x_start=x_s, theta_n_deg=theta_s, iters=iters, should_plot=should_plot)

def plot_phase_space(guide, delta, output_path=None):
    width = GRAPHICAL_PERIODS * guide.period()
    phase_space = []

    gamma_threshold = np.arctan(delta * guide.get_wavenumber()) / guide.get_wavenumber()
    gamma_bound = max(0.09, 1.5 * gamma_threshold)

    x_graph_min = X_MIN
    x_graph_max = X_MAX

    theta_max_degs = gamma_bound * guide.get_wavenumber() * (180.0 / np.pi)

    theta_starts_right = np.linspace(0.1, theta_max_degs, SEGMENTS)
    theta_starts_left = np.linspace(180.0 - theta_max_degs, 179.9, SEGMENTS)
    x_starts = np.linspace(X_MIN, X_MAX, SEGMENTS)

    initial_conditions = [
        (x_start, theta_start)
        for x_start in x_starts
        for theta_start in np.concatenate([theta_starts_right, theta_starts_left])
    ]

    results = guide.compute_multiple_trajectories(initial_conditions, ITERATIONS)
    for result in results:
        for trajectory in result:
            (s_n, x_n, theta_n, s_np1, x_np1_raw, theta_np1) = trajectory
            phase_space.append((s_np1, x_np1_raw % width, theta_np1))

    # Filter for floor intersections only
    x_coords = [item[1] for item in phase_space if not item[0]]
    theta_coords = [item[2] for item in phase_space if not item[0]]

    us = [get_u_for_theta(theta) for theta in theta_coords]
    Xs = [get_Xn_for_x(x, guide) for x in x_coords]

    # Map gamma_bound into the corresponding canonical u viewport
    u_bound = 1.0 - np.cos(gamma_bound * guide.get_wavenumber())

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_title(f"Canonical Phase Space for $\\delta = {delta:.6f}$")
    ax.set_xlabel("$X_{n}$")
    ax.set_ylabel("$u_n = \\mathrm{sgn}(\\cos\\theta_n)(1 - |\\cos\\theta_n|)$")
    ax.set_xlim(x_graph_min, x_graph_max)
    ax.set_ylim(-u_bound, u_bound)
    ax.plot(Xs, us, "b.", markersize=0.1)

    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        fig.canvas.manager.set_window_title("Canonical Phase Space Diagram")  # type: ignore
        plt.show()

def generate_phase_space_frames(start_delta, end_delta, num_frames, output_dir, log_scale=False):
    if num_frames < 1:
        raise ValueError("num_frames must be at least 1.")

    plt.switch_backend("Agg")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if log_scale:
        if start_delta <= 0 or end_delta <= 0:
            raise ValueError("start_delta and end_delta must be > 0 for --log scaling.")
        deltas = np.geomspace(start_delta, end_delta, num_frames)
    else:
        deltas = np.linspace(start_delta, end_delta, num_frames)

    pad_width = max(3, len(str(num_frames)))

    for idx, delta in enumerate(deltas, start=1):
        d_val = float(delta) * Y_0
        guide = Waveguide(Y_0, d_val, K, GRAPHICAL_PERIODS)
        filename = out_path / f"frame_{idx:0{pad_width}d}.png"

        logging.info(f"Rendering frame {idx}/{num_frames} (delta={delta:.6f}) -> {filename}")
        plot_phase_space(guide, delta=float(delta), output_path=filename)

def parse_args():
    parser = argparse.ArgumentParser(description="Corrugated waveguide visualization tools.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ps_parser = subparsers.add_parser(
        "phaseSpace",
        help="Generate a sequence of canonical phase space PNG frames across a range of delta values.",
    )
    ps_parser.add_argument("--start-delta", type=float, help="Starting delta value (d / y_0).")
    ps_parser.add_argument("--end-delta", type=float, help="Ending delta value (d / y_0).")
    ps_parser.add_argument("--num-frames", type=int, help="Number of frames to generate.")
    ps_parser.add_argument("--output-dir", type=str, help="Directory to write PNG frames into.")
    ps_parser.add_argument(
        "--log",
        action="store_true",

        help="Use logarithmic spacing (np.geomspace) for delta instead of linear spacing.",
    )

    pss_parser = subparsers.add_parser(
        "phaseSpaceSingle",
        help="Plot the waveguide phase space, but only a single frame.",
    )
    pss_parser.add_argument("--delta", type=float, help="Delta value (d / y_0).")

    traj_parser = subparsers.add_parser(
        "trajectory",
        help="Plot the waveguide trajectory space.",
    )
    traj_parser.add_argument("--delta", type=float, help="Delta value (d / y_0).")
    traj_parser.add_argument("--x-start", type=float, default=1.3, help="Starting x-coordinate for the trajectory.")
    traj_parser.add_argument("--theta-start", type=float, default=45.0, help="Starting angle (in degrees) for the trajectory.")
    traj_parser.add_argument("--iters", type=int, default=20, help="Number of iterations for the trajectory. Defaults to 20.")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.command == "phaseSpace":
        generate_phase_space_frames(
            start_delta=args.start_delta,
            end_delta=args.end_delta,
            num_frames=args.num_frames,
            output_dir=args.output_dir,
            log_scale=args.log
        )
    elif args.command == "phaseSpaceSingle":
        guide = Waveguide(Y_0, args.delta, K, GRAPHICAL_PERIODS)
        plot_phase_space(guide, delta=args.delta)
        plt.show()
    elif args.command == "trajectory":
        guide = Waveguide(Y_0, args.delta, K, GRAPHICAL_PERIODS)
        plot_trajectory_space(guide, x_s=args.x_start, theta_s=args.theta_start, iters=args.iters, should_plot=True)
        plt.show()
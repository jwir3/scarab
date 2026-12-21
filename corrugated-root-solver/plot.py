import numpy as np
import matplotlib.pyplot as plt
import os
import logging
from corrugated_root_solver import Waveguide  # type: ignore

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

# Chat GPT Recommendation:
# Use one rule to determine the next collision. In the current draft, \(S_{n+1}\) is selected using the existence of a ceiling intersection, while \(x_{n+1}\) is selected using the local slope indicator \(I(\psi_n,\theta_n)\). These rules can disagree. For example, take \(y(x)=2+\cos x\) and a ray leaving the ceiling at \((0,3)\) with slope \(-0.1\) toward the right. The indicator returns \(0\), but the ray hits the ceiling again before reaching the floor. Ask him to use this as a test case and reformulate the map in terms of travel time along the ray. The smallest positive time to a valid boundary intersection should determine both the next wall and the collision point. This also gives him a way to handle vertical rays and upward rays leaving the ceiling, for which the current floor-based search interval breaks down.

Y_0 = 1.0
# D = 0.6
D = 0.001
# K = np.pi / 2.0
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

# Leonel 2007 uses a "shortcut" where negative gamma indicates an upward pointing ray. However, we
# can't directly put negative theta into our simulation because we're not using this shortcut.
# Instead, we break it into two sections:
# 171.9 deg - 179.9 deg
# 0.1 deg - 8.1 deg
LEONEL_THETA_MIN_1=0.1
LEONEL_THETA_MAX_1=8.1
LEONEL_THETA_MIN_2=171.9
LEONEL_THETA_MAX_2=179.9

LEONEL_REPRODUCTION=(D/Y_0) <= 0.001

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

def plot_trajectory_space(guide):
    plot_waveguide_boundary(guide)
    # compute_trajectory(guide, x_start=1.3, theta_n_deg=45, iters=20, should_plot=True)
    # compute_trajectory(guide, x_start=6.33571276243665, theta_n_deg=-4.088981432330988 * 180/np.pi, iters=3)
    # compute_trajectory(guide, x_start=1.0, theta_n_deg=30, iters=2)
    # compute_trajectory(guide, x_start=3.0, theta_n_deg=25, iters=2)

def plot_phase_space(guide):
    width = GRAPHICAL_PERIODS * guide.period()

    phase_space = []
    # When we are reproducing Leonel's results, we need to do two separate things: First, we need to
    # encode the inputs as gamma and Xn. Because Leonel uses a "shortcut" where left-pointing rays
    # have a negative gamma, we also want to split this into two separate segments that are
    # evaluated, since our implementation doesn't allow for negative theta values (it considers them
    # to be going into the flat surface).
    #
    # Second, we need to only visualize the small space where the mixing occurs. As such, we
    # hard-code the dimensions of the graph to match Leonel's original specification.
    delta = D / Y_0

    # Calculate the strict physical shadowing threshold
    gamma_threshold = np.arctan(delta * guide.get_wavenumber()) / guide.get_wavenumber()

    # Unify the viewport: Ensure the window is never smaller than Leonel's 0.09,
    # but scales up (e.g., by 1.5x) when the shadowing threshold exceeds it.
    gamma_bound = max(0.09, 1.5 * gamma_threshold)

    gamma_graph_min = -gamma_bound
    gamma_graph_max = gamma_bound
    x_graph_min = X_MIN
    x_graph_max = X_MAX

    # Convert the unified gamma limits into physical degrees
    theta_max_degs = gamma_bound * guide.get_wavenumber() * (180.0 / np.pi)

    # Create concentrated seeds for the right and left halves of the visible phase space
    theta_starts_right = np.linspace(0.1, theta_max_degs, SEGMENTS)
    theta_starts_left = np.linspace(180.0 - theta_max_degs, 179.9, SEGMENTS)

    # Concentrated seeds to map the regular invariant curves near gamma = 0
    theta_starts_whispering_right = np.linspace(0.01, 0.09, 10)
    theta_starts_whispering_left = np.linspace(179.90, 179.99, 10)

    x_starts = np.linspace(X_MIN, X_MAX, SEGMENTS)

    initial_conditions = []
    for x_start in x_starts:
        for theta_start in theta_starts_right:
            # compute_trajectory(guide, x_start=x_start, theta_n_deg=theta_start, iters=ITERATIONS, should_plot=False, phase_space=phase_space)
            initial_conditions.append((x_start, theta_start))
        for theta_start in theta_starts_left:
            # compute_trajectory(guide, x_start=x_start, theta_n_deg=theta_start, iters=ITERATIONS, should_plot=False, phase_space=phase_space)
            initial_conditions.append((x_start, theta_start))

        for theta_start in theta_starts_whispering_left:
            # compute_trajectory(guide, x_start=x_start, theta_n_deg=theta_start, iters=ITERATIONS, should_plot=False, phase_space=phase_space)
            initial_conditions.append((x_start, theta_start))

        for theta_start in theta_starts_whispering_right:
            # compute_trajectory(guide, x_start=x_start, theta_n_deg=theta_start, iters=ITERATIONS, should_plot=False, phase_space=phase_space)
            initial_conditions.append((x_start, theta_start))

    results = guide.compute_multiple_trajectories(initial_conditions, ITERATIONS)
    for result in results:
        for trajectory in result:
            (s_n, x_n, theta_n, s_np1, x_np1_raw, theta_np1) = trajectory
            phase_space.append((s_np1, x_np1_raw % width, theta_np1))

    # phase_space = guide.get_phase_space()

    # We only want the x and theta coordinates for when we're intersecting the floor
    x_coords = [item[1] for item in phase_space if not item[0]]
    theta_coords = [item[2] for item in phase_space if not item[0]]

    # x_coords = phase_space.get_x_coordinates_for_slice(False)
    # theta_coords = phase_space.get_theta_coordinates_for_slice(False)

    us = [get_u_for_theta(theta) for theta in theta_coords]
    Xs = [get_Xn_for_x(x, guide) for x in x_coords]

    # Map gamma_bound into the corresponding canonical u viewport
    u_bound = 1.0 - np.cos(gamma_bound * guide.get_wavenumber())

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.canvas.manager.set_window_title("Canonical Phase Space Diagram")  # type: ignore
    ax.set_title(f"Canonical Phase Space for $\\delta$={D/Y_0}")
    ax.set_xlabel("$X_{n}$")
    ax.set_ylabel("$u_n = \\mathrm{sgn}(\\cos\\theta_n)(1 - |\\cos\\theta_n|)$")

    ax.set_xlim(x_graph_min, x_graph_max)
    ax.set_ylim(-u_bound, u_bound)
    ax.plot(Xs, us, "b.", markersize=0.1)
    plt.show()


if __name__ == "__main__":
    #### START MAIN CODE ###
    guide = Waveguide(Y_0, D, K, GRAPHICAL_PERIODS)

    # plot_trajectory_space(guide)
    plot_phase_space(guide)

    ### END MAIN CODE ###

    plt.show()
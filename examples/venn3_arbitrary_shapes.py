"""Search for area-proportional Venn-3 diagrams with arbitrary shapes."""

import matplotlib.pyplot as plt

from evoeulerap import (
    diagram,
    metrics,
    obj_values,
    optimize,
    pcp,
    shape_params,
    zone_info,
)

if __name__ == "__main__":
    area_spec = {
        "A": 0.205,
        "B": 0.116,
        "C": 0.292,
        "A B": 0.066,
        "A C": 0.104,
        "B C": 0.146,
        "A B C": 0.071,
    }

    # Start an optimization.
    result = optimize(
        area_spec=area_spec,
        shape="arbitrary_shape",
        algorithm="NSGA-II",
        n_gen=100,
        n_process=1,
    )

    # Print the number of non-dominated solutions.
    print(f"Number of non-dominated solutions: {len(result)}")

    # Show the parallel coordinates plot that visualizes the set of
    # non-dominated solutions.
    fig = pcp(result)
    fig.show()

    solution_idx = 0  # Solution index

    # Show the diagram of a non-dominated solution.
    diagram(
        result[solution_idx], show_target_areas=True, shade_unwanted_zones=True
    )
    plt.show()

    # Print the objective values of a non-dominated solution.
    print("Objective values:")
    print(obj_values(result[solution_idx]))

    # Print the metrics of a non-dominated solution.
    print("Metrics:")
    print(metrics(result[solution_idx]))

    # Print the zone information of a non-dominated solution.
    print("Zone info:")
    print(zone_info(result[solution_idx]))

    # Print the shape parameters of a non-dominated solution.
    print("Shape params:")
    print(shape_params(result[solution_idx]))

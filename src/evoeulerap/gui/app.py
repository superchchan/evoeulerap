"""EvoEulerAP Streamlit application."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import streamlit as st

from evoeulerap.api import diagram, metrics, optimize, pcp, zone_info
from evoeulerap.config import (
    ALGORITHM_CHOICES,
    AP_ZONE_INPUT_EXAMPLE,
    DEFAULT_N_GEN,
    DEFAULT_N_PROCESS,
    DIAGRAM_HEIGHT,
    METRIC_TABLE_HEIGHT,
    PNG_DIAGRAM_NAME,
    SHAPE_CHOICES,
    SVG_DIAGRAM_NAME,
    TEXT_AREA_HEIGHT,
    ZONE_TABLE_HEIGHT,
)
from evoeulerap.utils import figure_to_png, figure_to_svg, png_to_html_img
from evoeulerap.zone import all_zone_labels


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(page_title="EvoEulerAP", layout="wide")
    st.title(
        "EvoEulerAP: Evolving Area-Proportional Euler and Venn Diagrams with Specific Properties"
    )
    settings_col, results_col = st.columns([0.5, 2.0], gap="small")
    with settings_col:
        st.markdown("Settings")
        area_spec_text = st.text_area(
            "Area Specification:",
            height=TEXT_AREA_HEIGHT,
            value=AP_ZONE_INPUT_EXAMPLE,
        )
        area_spec_lines = area_spec_text.strip().splitlines()
        area_spec: dict[str, float] = {}
        all_sets: set[str] = set()
        is_valid_area_spec = True
        for raw_line in area_spec_lines:
            line = raw_line.strip()
            if not line:
                continue
            tokens = line.split()
            if len(tokens) < 2:
                st.error(
                    f"Need one or more set labels to form a zone label "
                    f"and an area in line: {raw_line}"
                )
                is_valid_area_spec = False
                continue
            *set_label_tokens, area_token = tokens
            if not set_label_tokens:
                st.error(
                    f"Need one or more set labels to form a zone label "
                    f"in line: {raw_line}"
                )
                is_valid_area_spec = False
                continue
            try:
                area = float(area_token)
            except ValueError:
                st.error(f"invalid area in line: {raw_line}")
                is_valid_area_spec = False
                continue
            if area < 0.0:
                st.error(f"area must be non-negative in line: {raw_line}")
                is_valid_area_spec = False
                continue
            zone_label = " ".join(sorted(set_label_tokens))
            if zone_label in area_spec:
                st.error(f"isomorphic zone label in line: {raw_line}")
                is_valid_area_spec = False
                continue
            area_spec[zone_label] = area
            all_sets.update(set_label_tokens)
        for zone_label in all_zone_labels(all_sets):
            area_spec.setdefault(zone_label, 0.0)
        if not area_spec:
            st.error("area_spec cannot be empty.")
            is_valid_area_spec = False
        elif all(area == 0.0 for area in area_spec.values()):
            st.error(
                "At least one area in area specification must be positive."
            )
            is_valid_area_spec = False
        shape = st.radio("Shape for All Sets:", SHAPE_CHOICES, horizontal=True)
        algorithm = st.radio("Algorithm:", ALGORITHM_CHOICES, horizontal=True)
        n_gen = st.number_input(
            "Number of Generations:",
            min_value=1,
            value=DEFAULT_N_GEN,
            step=1,
        )
        n_process = st.number_input(
            "Number of Processes:",
            min_value=1,
            max_value=DEFAULT_N_PROCESS,
            value=DEFAULT_N_PROCESS,
            step=1,
        )
        if st.button("Start New Optimization", use_container_width=True):
            if not is_valid_area_spec:
                st.error(
                    "Please provide a valid area specification before starting "
                    "a new optimization."
                )
            else:
                result = optimize(
                    area_spec=area_spec,
                    shape=shape,
                    algorithm=algorithm,
                    n_gen=n_gen,
                    n_process=n_process,
                )
                st.session_state["result"] = result
                st.session_state["selected_idx_sb"] = 0
                st.session_state["selected_idx"] = 0
    non_dominated_sols_col, diagram_col = results_col.columns(
        [6, 4], gap="small"
    )
    with non_dominated_sols_col:
        st.markdown("Visualization of Non-Dominated Solutions")
        if "result" in st.session_state:
            ids = list(range(len(st.session_state["result"].res.X)))
            selected_idx = st.selectbox(
                "Solution Index:",
                ids,
                index=st.session_state.get("selected_idx_sb", 0),
                key="selected_idx_sb",
            )
            st.session_state["selected_idx"] = selected_idx
            st.session_state["pcp"] = pcp(st.session_state["result"])
            st.plotly_chart(st.session_state["pcp"], use_container_width=True)
        else:
            st.info(
                "Visualization of Non-Dominated Solutions will appear after optimization."
            )
    with diagram_col:
        st.markdown("Diagram")
        if "result" in st.session_state:
            (
                show_target_areas_col,
                shade_unwanted_zones_col,
                export_png_col,
                export_svg_col,
            ) = st.columns([5, 5, 4, 4], gap="small")
            with show_target_areas_col:
                show_target_areas = st.checkbox(
                    "Show target areas", key="show_target_areas_cb", value=True
                )
            with shade_unwanted_zones_col:
                shade_unwanted_zones = st.checkbox(
                    "Shade unwanted zones",
                    key="shade_unwanted_zones_cb",
                    value=True,
                )
            solution = st.session_state["result"][
                st.session_state["selected_idx"]
            ]
            st.session_state["zone_info"] = zone_info(solution).rename(
                columns={
                    "Area Difference": "Area Diff",
                    "% Area Difference": "% Area Diff",
                }
            )
            st.session_state["metrics"] = metrics(solution).replace(
                {
                    "Total Area Difference": "Total Area Diff",
                    "Total % Area Difference": "Total % Area Diff",
                }
            )
            fig = diagram(
                solution,
                show_target_areas=show_target_areas,
                shade_unwanted_zones=shade_unwanted_zones,
            )
            st.session_state["png"] = figure_to_png(fig)
            st.session_state["svg"] = figure_to_svg(fig)
            png = st.session_state["png"]
            st.markdown(
                png_to_html_img(png, DIAGRAM_HEIGHT),
                unsafe_allow_html=True,
            )
            with export_png_col:
                st.download_button(
                    "Export PNG",
                    data=st.session_state["png"],
                    file_name=PNG_DIAGRAM_NAME,
                )
            with export_svg_col:
                st.download_button(
                    "Export SVG",
                    data=st.session_state["svg"],
                    file_name=SVG_DIAGRAM_NAME,
                )
        else:
            st.info("Diagram will appear after optimization.")
    zone_info_col, metrics_col = results_col.columns([6, 4], gap="small")
    with zone_info_col:
        st.markdown("Zone Information")
        if "result" in st.session_state:
            st.dataframe(
                st.session_state["zone_info"],
                hide_index=True,
                use_container_width=True,
                height=ZONE_TABLE_HEIGHT,
            )
        else:
            st.info("Zone Information will appear after optimization.")
    with metrics_col:
        st.markdown("Metrics")
        if "result" in st.session_state:
            st.dataframe(
                st.session_state["metrics"],
                hide_index=True,
                use_container_width=True,
                height=METRIC_TABLE_HEIGHT,
            )
        else:
            st.info("Metrics will appear after optimization.")


if __name__ == "__main__":
    main()

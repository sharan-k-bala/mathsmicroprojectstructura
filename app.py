import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.linalg import eig

st.set_page_config(
    page_title="STRUCTURA | Building Dynamic Analysis",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1450px;}
[data-testid="stMetric"] {
    background: rgba(128,128,128,0.09);
    border: 1px solid rgba(128,128,128,0.20);
    padding: 14px 16px;
    border-radius: 12px;
}
div[data-testid="stVerticalBlock"] div[data-testid="stAlert"] {border-radius: 12px;}
.section-label {
    color: #8b98a8; font-size: 0.78rem; font-weight: 700;
    letter-spacing: .09em; text-transform: uppercase; margin-bottom: .25rem;
}
.small-note {color: #9aa4b2; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)

REQUIRED = ["floor", "mass_tonnes", "stiffness_kn_m", "damping_kns_m"]

def sample_data():
    return pd.DataFrame({
        "floor": [1, 2, 3, 4, 5],
        "mass_tonnes": [120, 118, 115, 112, 108],
        "stiffness_kn_m": [180000, 165000, 150000, 135000, 120000],
        "damping_kns_m": [1800, 1700, 1600, 1500, 1400],
    })

def parse_upload(file):
    from io import StringIO
    raw = file.getvalue().decode("utf-8-sig")
    if file.name.lower().endswith(".csv"):
        return pd.read_csv(StringIO(raw))
    try:
        return pd.read_csv(StringIO(raw), sep=None, engine="python", comment="#")
    except Exception:
        return pd.read_csv(StringIO(raw), delim_whitespace=True, comment="#")

def validate_data(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))
    df = df[REQUIRED].apply(pd.to_numeric, errors="coerce")
    if df.isna().any().any():
        raise ValueError("All required cells must contain numeric values.")
    if not 1 <= len(df) <= 30:
        raise ValueError("Provide between 1 and 30 floor rows.")
    if (df["mass_tonnes"] <= 0).any():
        raise ValueError("Mass values must be greater than zero.")
    if (df["damping_kns_m"] < 0).any():
        raise ValueError("Damping values cannot be negative.")
    if (df["stiffness_kn_m"] == 0).any():
        raise ValueError("Stiffness values cannot be zero.")
    df = df.sort_values("floor").reset_index(drop=True)
    if df["floor"].duplicated().any():
        raise ValueError("Floor numbers must be unique.")
    return df

MATERIAL_PRESETS = {
    "Reinforced concrete": {"density": 2500.0, "youngs_gpa": 30.0, "damping_ratio": 0.05},
    "Structural steel": {"density": 7850.0, "youngs_gpa": 200.0, "damping_ratio": 0.02},
    "Composite": {"density": 3000.0, "youngs_gpa": 45.0, "damping_ratio": 0.03},
    "Other": {"density": 2700.0, "youngs_gpa": 70.0, "damping_ratio": 0.04},
}

def estimate_structural_data(n_floors, floor_area, storey_height, n_columns,
                             column_width, column_depth, slab_thickness,
                             frame_density, youngs_gpa, damping_ratio):
    """Illustrative equivalent shear-building estimate; not a design calculation."""
    E = youngs_gpa * 1e9  # Pa = N/m^2
    I = column_depth * column_width**3 / 12.0  # m^4, rectangular column bending about one axis
    column_k_n_m = 12.0 * E * I / (storey_height ** 3)  # fixed-fixed idealisation
    total_k_kn_m = n_columns * column_k_n_m / 1000.0

    # Approximate floor mass: concrete floor plate + a 35% allowance for finishes,
    # partitions and occupancy, plus the share of the vertical frame members.
    slab_density = 2400.0  # kg/m^3, assumed concrete floor plate
    slab_and_allowance_kg = floor_area * slab_thickness * slab_density * 1.35
    column_mass_kg = n_columns * column_width * column_depth * storey_height * frame_density
    floor_mass_tonnes = (slab_and_allowance_kg + column_mass_kg) / 1000.0

    rows = []
    for floor in range(1, n_floors + 1):
        # A small illustrative reduction in effective lateral stiffness at upper levels.
        level_factor = 1.0 - 0.015 * (floor - 1)
        k_kn_m = total_k_kn_m * level_factor
        mass_tonnes = floor_mass_tonnes
        c_kns_m = 2.0 * damping_ratio * np.sqrt((k_kn_m * 1000.0) * (mass_tonnes * 1000.0)) / 1000.0
        rows.append({
            "floor": floor,
            "mass_tonnes": round(mass_tonnes, 3),
            "stiffness_kn_m": round(k_kn_m, 3),
            "damping_kns_m": round(c_kns_m, 3),
        })
    return pd.DataFrame(rows)

def build_matrices(df):
    n = len(df)
    masses = df.mass_tonnes.to_numpy() * 1000.0
    stiffness = df.stiffness_kn_m.to_numpy() * 1000.0
    damping = df.damping_kns_m.to_numpy() * 1000.0
    M = np.diag(masses)
    K = np.zeros((n, n))
    C = np.zeros((n, n))
    for i in range(n):
        K[i, i] += stiffness[i]
        C[i, i] += damping[i]
        if i > 0:
            K[i-1, i-1] += stiffness[i]
            K[i, i-1] -= stiffness[i]
            K[i-1, i] -= stiffness[i]
            C[i-1, i-1] += damping[i]
            C[i, i-1] -= damping[i]
            C[i-1, i] -= damping[i]
    Z, I = np.zeros((n, n)), np.eye(n)
    A = np.block([[Z, I], [-np.linalg.solve(M, K), -np.linalg.solve(M, C)]])
    return M, C, K, A

def analyze(df):
    M, C, K, A = build_matrices(df)
    vals, vecs = eig(A)
    real = vals.real
    tol = 1e-7
    if np.all(real < -tol):
        status = "ASYMPTOTICALLY STABLE"
        explanation = "All eigenvalues have negative real parts. Free vibrations decay over time in this linear model."
        category = "Stable"
    elif np.any(real > tol):
        status = "UNSTABLE"
        explanation = "At least one eigenvalue has a positive real part, indicating a growing response in this linear model."
        category = "Unstable"
    else:
        status = "BOUNDARY / MARGINAL"
        explanation = "At least one eigenvalue is close to the imaginary axis. The model is not asymptotically stable."
        category = "Boundary"
    return M, C, K, A, vals, vecs, status, explanation, category

# ---------- Sidebar: building profile and data ----------
with st.sidebar:
    st.markdown("## 🏢 STRUCTURA")
    st.caption("Building Dynamic Analysis")
    st.divider()
    st.markdown('<div class="section-label">Building profile</div>', unsafe_allow_html=True)
    building_name = st.text_input("Building name", "Green Valley Apartments")
    location = st.text_input("Project location", "Coimbatore, India")
    building_type = st.selectbox("Building type", ["Residential apartment", "Commercial building", "Institutional building", "Other"])
    material = st.selectbox("Primary structural material", ["Reinforced concrete", "Structural steel", "Composite", "Other"])
    project_ref = st.text_input("Project reference", "STR-001")
    st.divider()
    st.markdown('<div class="section-label">Structural data source</div>', unsafe_allow_html=True)
    source = st.radio(
        "Choose input method",
        ["Estimate from material & dimensions", "Use example data", "Upload CSV or TXT"],
        label_visibility="collapsed"
    )
    uploaded = None
    if source == "Estimate from material & dimensions":
        preset = MATERIAL_PRESETS[material]
        st.caption("Enter simplified building details. STRUCTURA will estimate equivalent floor-wise properties.")
        n_est_floors = st.number_input("Number of floors", min_value=1, max_value=30, value=5, step=1)
        floor_area = st.number_input("Typical floor area (m²)", min_value=20.0, max_value=10000.0, value=600.0, step=20.0)
        storey_height = st.number_input("Storey height (m)", min_value=2.0, max_value=6.0, value=3.0, step=0.1)
        n_columns = st.number_input("Number of equivalent columns", min_value=4, max_value=100, value=16, step=1)
        col_width = st.number_input("Column width (m)", min_value=0.2, max_value=2.0, value=0.45, step=0.05)
        col_depth = st.number_input("Column depth (m)", min_value=0.2, max_value=2.0, value=0.45, step=0.05)
        slab_thickness = st.number_input("Floor slab thickness (m)", min_value=0.08, max_value=0.5, value=0.15, step=0.01)
        with st.expander("Material reference properties"):
            density = st.number_input("Material density (kg/m³)", min_value=500.0, max_value=25000.0, value=float(preset["density"]), step=100.0)
            youngs_gpa = st.number_input("Young's modulus (GPa)", min_value=1.0, max_value=500.0, value=float(preset["youngs_gpa"]), step=1.0)
            damping_ratio = st.number_input("Assumed damping ratio", min_value=0.005, max_value=0.15, value=float(preset["damping_ratio"]), step=0.005, format="%.3f")
        st.caption("Material presets are typical reference assumptions. Geometry and structural configuration control actual stiffness.")
    elif source == "Upload CSV or TXT":
        uploaded = st.file_uploader("Upload floor-wise properties", type=["csv", "txt"])
        st.caption("Required: floor, mass_tonnes, stiffness_kn_m, damping_kns_m")
    else:
        st.caption("A five-floor illustrative sample model will be loaded.")
    st.divider()
    st.caption("STRUCTURA • Educational engineering analysis")

# ---------- Load and validate ----------
try:
    if source == "Upload CSV or TXT":
        if uploaded is None:
            st.title("Building Dynamic Analysis")
            st.info("Complete the building profile in the sidebar, then upload a CSV or TXT file containing the floor-wise structural properties.")
            st.markdown("**Required columns**")
            st.code("floor,mass_tonnes,stiffness_kn_m,damping_kns_m", language="text")
            st.stop()
        input_df = parse_upload(uploaded)
    elif source == "Estimate from material & dimensions":
        input_df = estimate_structural_data(
            int(n_est_floors), floor_area, storey_height, int(n_columns),
            col_width, col_depth, slab_thickness, density, youngs_gpa, damping_ratio
        )
    else:
        input_df = sample_data()
    clean_df = validate_data(input_df)
except Exception as e:
    st.title("Building Dynamic Analysis")
    st.error(f"Unable to load the structural data: {e}")
    st.stop()

# ---------- Header ----------
st.markdown('<div class="section-label">STRUCTURAL ENGINEERING • DYNAMIC SYSTEMS</div>', unsafe_allow_html=True)
st.title("Building Dynamic Analysis")
st.markdown(
    f"### {building_name or 'Untitled building'}"
    f"<span style='color:#8994a3;font-size:0.92rem;font-weight:400;'> &nbsp;|&nbsp; {location or 'Location not specified'}</span>",
    unsafe_allow_html=True
)
st.caption(f"{building_type}  ·  {material}  ·  Project reference: {project_ref}")
st.info(
    "This workspace evaluates the mathematical dynamic stability and vibration modes of a simplified "
    "multi-storey building model. It is an educational decision-support tool, not a structural safety certificate."
)

st.markdown("#### Review structural inputs")
if source == "Estimate from material & dimensions":
    st.success("Estimated structural properties generated from the selected material and simplified building dimensions. Review or edit the values below before analysis.")
    st.warning("These are educational estimates based on idealised column behaviour and assumed floor loading. They are not standard certified stiffness values or a substitute for a structural model.")
elif source == "Upload CSV or TXT":
    st.caption("Uploaded floor-wise structural properties. You can review or edit them before analysis.")
else:
    st.caption("Example floor-wise properties. You can edit the values before running the analysis.")
edited = st.data_editor(clean_df, use_container_width=True, num_rows="fixed", key="building_data_editor")
try:
    analysis_df = validate_data(edited)
except Exception as e:
    st.error(f"Please correct the structural data: {e}")
    st.stop()

# ---------- Analysis ----------
try:
    M, C, K, A, values, vectors, status, explanation, category = analyze(analysis_df)
except Exception as e:
    st.error(f"Analysis could not be completed: {e}")
    st.stop()

edited = clean_df.copy()

# Dashboard summary
st.markdown("#### Assessment overview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Floors modelled", len(analysis_df))
m2.metric("System dimension", f"{A.shape[0]} × {A.shape[1]}")
m3.metric("Eigenvalues calculated", len(values))
m4.metric("Assessment status", category)

if status == "ASYMPTOTICALLY STABLE":
    st.success(f"**{status}** — {explanation}")
elif status == "UNSTABLE":
    st.error(f"**{status}** — {explanation}")
else:
    st.warning(f"**{status}** — {explanation}")

tab_overview, tab_modes, tab_data, tab_matrices = st.tabs([
    "Analysis overview", "Vibration modes", "Structural data", "System matrices"
])

with tab_overview:
    st.markdown("#### Eigenvalue distribution")
    ev_df = pd.DataFrame({
        "Eigenvalue": [f"{z.real:.5g} {'+' if z.imag >= 0 else '-'} {abs(z.imag):.5g}i" for z in values],
        "Real part": values.real,
        "Imaginary part": values.imag,
        "Magnitude": np.abs(values)
    }).sort_values("Real part", ascending=False).reset_index(drop=True)
    plot_df = pd.DataFrame({"Real part": values.real, "Imaginary part": values.imag})
    fig = px.scatter(plot_df, x="Real part", y="Imaginary part",
                     title="System eigenvalues on the complex plane",
                     labels={"Real part": "Real part of eigenvalue", "Imaginary part": "Imaginary part of eigenvalue"})
    fig.add_vline(x=0, line_dash="dash", line_color="#e3a33b", annotation_text="Stability boundary")
    fig.update_traces(marker=dict(size=8))
    fig.update_layout(height=430, margin=dict(l=20, r=20, t=60, b=20))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("For this continuous-time model, eigenvalues to the left of the imaginary axis have negative real parts.")
    with st.expander("View calculated eigenvalue table"):
        st.dataframe(ev_df, use_container_width=True, hide_index=True)
        st.download_button("Download eigenvalue results (CSV)", ev_df.to_csv(index=False),
                           "eigenvalue_results.csv", "text/csv")

with tab_modes:
    st.markdown("#### Vibration mode analysis")
    st.write("Select a mode to examine its relative floor movement pattern.")
    candidates = [i for i, z in enumerate(values) if z.imag > 1e-8]
    if not candidates:
        candidates = list(range(len(values)))
    mode_idx = st.selectbox(
        "Select vibration mode",
        candidates,
        format_func=lambda i: f"Mode {i+1}: {values[i].real:.4g} {'+' if values[i].imag >= 0 else '-'} {abs(values[i].imag):.4g}i"
    )
    mode_vector = vectors[:len(analysis_df), mode_idx]
    mode_magnitude = np.abs(mode_vector)
    if mode_magnitude.max() > 0:
        mode_magnitude = mode_magnitude / mode_magnitude.max()
    mode_table = pd.DataFrame({
        "Floor": analysis_df.floor.astype(int),
        "Relative mode-shape magnitude": mode_magnitude
    })
    mode_fig = px.bar(mode_table, x="Floor", y="Relative mode-shape magnitude",
                      title="Relative floor movement in selected mode")
    mode_fig.update_layout(height=400, yaxis_range=[0, 1.05], margin=dict(l=20, r=20, t=60, b=20))
    st.plotly_chart(mode_fig, use_container_width=True)
    st.caption("Eigenvectors describe relative movement patterns. Values are normalized and do not represent actual floor displacement.")

    # Animated schematic: visually exaggerates the selected mode shape.
    st.markdown("#### Building vibration visualisation")
    st.caption(
        "Animated schematic of the selected eigenvector mode. The sideways movement is "
        "exaggerated for visibility and is not a prediction of actual building displacement."
    )

    # Use the real component as a signed mode shape; fall back to the imaginary
    # component if the real component is numerically negligible.
    signed_shape = np.real(mode_vector).astype(float)
    if np.max(np.abs(signed_shape)) < 1e-10:
        signed_shape = np.imag(mode_vector).astype(float)
    if np.max(np.abs(signed_shape)) < 1e-10:
        signed_shape = mode_magnitude.astype(float)
    signed_shape = signed_shape / max(np.max(np.abs(signed_shape)), 1e-12)

    n_floors = len(analysis_df)

    # The animation is a schematic, not a displacement prediction. To make the
    # selected material comparison visible, scale the display amplitude using
    # the relative flexibility implied by Young's modulus. The reference is RC.
    # This factor affects ONLY the visual exaggeration, never the eigensolution.
    # Use the actual Young's modulus entered in the estimator (not just the
    # preset), so custom "Other" values and material changes affect the display.
    if source == "Estimate from material & dimensions":
        material_E = float(youngs_gpa)
    else:
        material_E = float(MATERIAL_PRESETS[material]["youngs_gpa"])

    reference_E = float(MATERIAL_PRESETS["Reinforced concrete"]["youngs_gpa"])

    # Deliberately clearer visual separation for demonstration. This is only
    # a schematic display scale; the eigenvector shape remains the source of
    # the floor-by-floor movement pattern and no physical displacement is implied.
    # Each building-type + material combination has its own illustrative
    # animation factor. These are presentation presets, NOT engineering
    # coefficients or predictions of real building displacement.
    BUILDING_MATERIAL_SWAY_FACTORS = {
        "Residential apartment": {
            "Reinforced concrete": 1.00,
            "Structural steel": 0.78,
            "Composite": 0.90,
            "Other": 0.86,
        },
        "Commercial building": {
            "Reinforced concrete": 1.14,
            "Structural steel": 0.88,
            "Composite": 1.02,
            "Other": 0.97,
        },
        "Institutional building": {
            "Reinforced concrete": 0.93,
            "Structural steel": 0.73,
            "Composite": 0.84,
            "Other": 0.81,
        },
        "Other": {
            "Reinforced concrete": 1.08,
            "Structural steel": 0.84,
            "Composite": 0.96,
            "Other": 0.92,
        },
    }

    combination_visual_factor = BUILDING_MATERIAL_SWAY_FACTORS.get(
        building_type, BUILDING_MATERIAL_SWAY_FACTORS["Other"]
    ).get(material, 1.00)

    # Preserve the effect of a user-entered Young's modulus for the
    # "Other" material option, relative to its preset reference value.
    preset_E = float(MATERIAL_PRESETS[material]["youngs_gpa"])
    custom_material_factor = (preset_E / max(material_E, 1e-9)) ** 0.35
    combined_visual_factor = combination_visual_factor * custom_material_factor
    visual_sway = float(np.clip(0.30 * combined_visual_factor, 0.075, 0.42))

    # Use the selected mode's oscillation frequency to set the animation pace.
    # Eigenvalue imaginary part is in rad/s; map it to a comfortable display speed.
    modal_angular_frequency = abs(float(values[mode_idx].imag))
    frame_duration_ms = int(np.clip(900 / max(modal_angular_frequency, 0.5), 35, 180))

    building_width = 1.0
    floor_height = 1.0
    n_frames = 32
    phases = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)

    def building_trace(phase):
        offsets = visual_sway * signed_shape * np.sin(phase)
        traces = []
        # Floor plates and two side edges form a simple elevation drawing.
        for floor_idx in range(n_floors):
            y = floor_idx * floor_height
            x_shift = offsets[floor_idx]
            traces.append({
                "type": "scatter",
                "x": [x_shift - building_width/2, x_shift + building_width/2,
                      x_shift + building_width/2, x_shift - building_width/2,
                      x_shift - building_width/2],
                "y": [y, y, y + floor_height, y + floor_height, y],
                "mode": "lines",
                "fill": "toself",
                "fillcolor": "rgba(92, 169, 230, 0.16)",
                "line": {"color": "#65b7f3", "width": 1.5},
                "hoverinfo": "skip",
                "showlegend": False,
            })
            traces.append({
                "type": "scatter",
                "x": [x_shift - building_width/2, x_shift + building_width/2],
                "y": [y + floor_height, y + floor_height],
                "mode": "lines",
                "line": {"color": "#9bd4ff", "width": 3},
                "hoverinfo": "skip",
                "showlegend": False,
            })
        return traces

    initial_traces = building_trace(0)
    frames = []
    for frame_no, phase in enumerate(phases):
        frames.append({
            "name": str(frame_no),
            "data": building_trace(phase),
            "traces": list(range(len(initial_traces))),
        })

    animated_fig = {
        "data": initial_traces,
        "layout": {
            "title": "Selected mode shape — exaggerated lateral sway",
            "height": max(420, min(760, 180 + n_floors * 18)),
            "xaxis": {
                "title": "Illustrative lateral movement",
                "range": [-0.85, 0.85],
                "zeroline": True,
                "showticklabels": False,
                "showgrid": True,
            },
            "yaxis": {
                "title": "Floor",
                "range": [-0.2, n_floors + 0.35],
                "tickmode": "array",
                "tickvals": list(range(n_floors + 1)),
                "ticktext": ["Ground"] + [f"Floor {i}" for i in range(1, n_floors + 1)],
                "showgrid": False,
            },
            "margin": {"l": 65, "r": 25, "t": 55, "b": 45},
            "plot_bgcolor": "rgba(0,0,0,0)",
            "paper_bgcolor": "rgba(0,0,0,0)",
            "updatemenus": [{
                "type": "buttons",
                "showactive": False,
                "x": 0.02,
                "y": 1.12,
                "buttons": [
                    {
                        "label": "▶ Play",
                        "method": "animate",
                        "args": [None, {
                            "frame": {"duration": frame_duration_ms, "redraw": True},
                            "transition": {"duration": 0},
                            "fromcurrent": True,
                            "mode": "immediate",
                        }],
                    },
                    {
                        "label": "❚❚ Pause",
                        "method": "animate",
                        "args": [[None], {
                            "frame": {"duration": 0, "redraw": False},
                            "mode": "immediate",
                            "transition": {"duration": 0},
                        }],
                    },
                ],
            }],
            "sliders": [{
                "active": 0,
                "y": -0.08,
                "x": 0.12,
                "len": 0.82,
                "steps": [
                    {
                        "label": "",
                        "method": "animate",
                        "args": [[str(i)], {
                            "frame": {"duration": 0, "redraw": True},
                            "mode": "immediate",
                            "transition": {"duration": 0},
                        }],
                    } for i in range(n_frames)
                ],
            }],
        },
        "frames": frames,
    }
    st.plotly_chart(animated_fig, use_container_width=True)
    st.caption(
        f"Selected combination: {building_type} + {material} · "
        f"combination sway preset: {combination_visual_factor:.2f}× · "
        f"custom material adjustment: {custom_material_factor:.2f}×. "
        "Each building-type/material pair has a distinct illustrative animation setting. "
        "These settings are for visual comparison only—not measured or predicted displacement. "
        "Real lateral response depends on the building geometry, structural system, mass, stiffness, "
        "damping, connections, foundation and loading. Eigenvalue/eigenvector calculations remain "
        "based on the entered mass, stiffness and damping data."
    )
with tab_data:
    st.markdown("#### Building structural properties")
    if source == "Estimate from material & dimensions":
        st.markdown("**Estimation assumptions**")
        st.write(
            f"Material: {material} · Density: {density:,.0f} kg/m³ · Young's modulus: {youngs_gpa:g} GPa · "
            f"Assumed damping ratio: {damping_ratio:.1%}."
        )
        st.caption(
            "Equivalent storey stiffness is estimated using k = N × 12EI/h³ for N idealised fixed-fixed "
            "rectangular columns acting in parallel. Floor mass uses an assumed concrete slab plus a 35% "
            "allowance and the estimated column mass. The model simplifies real frames, beams, walls, connections and load paths."
        )
    st.dataframe(analysis_df, use_container_width=True, hide_index=True)
    st.download_button("Download structural data (CSV)", analysis_df.to_csv(index=False),
                       "building_structural_data.csv", "text/csv")
    st.caption("Mass is entered in tonnes, lateral storey stiffness in kN/m, and damping in kN·s/m.")

with tab_matrices:
    st.markdown("#### Mathematical system representation")
    st.caption("Matrices are constructed from the floor-wise mass, stiffness and damping inputs.")
    for label, matrix in [("Mass matrix (M)", M), ("Damping matrix (C)", C), ("Stiffness matrix (K)", K)]:
        with st.expander(label):
            st.dataframe(pd.DataFrame(matrix), use_container_width=True)

# ---------- Footer ----------
st.divider()
st.markdown("**Assessment scope and limitations**")
st.caption(
    "This application analyses mathematical dynamic stability of a simplified linear shear-building model. "
    "It does not predict collapse, certify earthquake resistance, or replace structural design software or a licensed "
    "structural engineer. Real-world assessment also requires validated structural models, ground-motion records, "
    "nonlinear response analysis, material and connection behaviour, soil–structure interaction, code checks and professional review."
)

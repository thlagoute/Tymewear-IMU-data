import streamlit as st
import json
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import butter, filtfilt, find_peaks

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Tymewear Data Viewer",
    layout="wide"
)

st.title("Tymewear IMU & Chest Data")

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar.expander("Signal Processing", expanded=False):

    filter_order = st.slider(
        "Butterworth Order",
        min_value=1,
        max_value=8,
        value=2
    )

    cutoff_freq = st.slider(
        "Low-Pass Cutoff (Hz)",
        min_value=1,
        max_value=40,
        value=15
    )

    peak_axis = st.selectbox(
        "Peak Detection Axis",
        ["-X (Running)", "X", "Y", "-Z (Skierg)", "Z"],
        index=0
    )

    peak_distance = st.slider(
        "Minimum Peak Distance (samples)",
        min_value=5,
        max_value=200,
        value=25
    )

    peak_prominence = st.slider(
        "Peak Prominence",
        min_value=1,
        max_value=5000,
        value=200
    )

# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload your Tymewear JSON file",
    type=["json"]
)

# --------------------------------------------------
# MAIN
# --------------------------------------------------

if uploaded_file is not None:

    try:

        data = json.load(uploaded_file)

        ax = []
        ay = []
        az = []
        cr = []
        c = []

        for sample in data["samples"]:

            ax.extend(sample["ax"])
            ay.extend(sample["ay"])
            az.extend(sample["az"])

            cr.append(sample["cr"])
            c.append(sample["c"])

        ax = np.asarray(ax)
        ay = np.asarray(ay)
        az = np.asarray(az)

        cr = np.asarray(cr)
        c = np.asarray(c)
        # Common acceleration scale
        acc_min = min(np.min(ax), np.min(ay), np.min(az))
        acc_max = max(np.max(ax), np.max(ay), np.max(az))

        margin = 0.10 * (acc_max - acc_min)

        ymin = acc_min - margin
        ymax = acc_max + margin

        # --------------------------------------------------
        # SAMPLING FREQUENCIES
        # --------------------------------------------------

        imu_fs = 125.0
        chest_fs = 25.0

        # --------------------------------------------------
        # FILTERING
        # --------------------------------------------------

        nyquist = imu_fs / 2

        b, a = butter(
            filter_order,
            cutoff_freq / nyquist,
            btype="low"
        )

        ax_f = filtfilt(b, a, ax)
        ay_f = filtfilt(b, a, ay)
        az_f = filtfilt(b, a, az)

        # --------------------------------------------------
        # TIME VECTORS
        # --------------------------------------------------

        time_imu = np.arange(len(ax)) / imu_fs
        time_chest = np.arange(len(c)) / chest_fs

        # --------------------------------------------------
        # CHOOSE PEAK DETECTION AXIS
        # --------------------------------------------------

        if peak_axis == "-X (Running)":
            detection_signal = ax_f
            peak_row = 1

        elif peak_axis == "X":
            detection_signal = ax_f
            peak_row = 1

        elif peak_axis == "Y":
            detection_signal = ay_f
            peak_row = 2

        elif peak_axis == "-Z (Skierg)":
            detection_signal = az_f
            peak_row = 3

        else:  # Z
            detection_signal = az_f
            peak_row = 3

        # --------------------------------------------------
        # FIGURE
        # --------------------------------------------------

        fig = make_subplots(
            rows=4,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            subplot_titles=(
                "Vertical Axis (X)",
                "Lateral Axis (Y)",
                "Anterior/Posterior (Z)",
                "Breathing Signal"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=time_imu,
                y=ax_f,
                name="Axis X",
                line=dict(color="#00b4d8", width=1.5)
            ),
            row=1,
            col=1
        )

        fig.add_trace(
            go.Scatter(
                x=time_imu,
                y=ay_f,
                name="Axis Y",
                line=dict(color="#fca311", width=1.5)
            ),
            row=2,
            col=1
        )

        fig.add_trace(
            go.Scatter(
                x=time_imu,
                y=az_f,
                name="Axis Z",
                line=dict(color="#e63946", width=1.5)
            ),
            row=3,
            col=1
        )

        fig.add_trace(
            go.Scatter(
                x=time_chest,
                y=c,
                name="Breathing",
                line=dict(color="#1dd3b0", width=2)
            ),
            row=4,
            col=1
        )

        # --------------------------------------------------
        # LRC BUTTON
        # --------------------------------------------------

        if st.button("Analyse LRC"):

            if peak_axis == "X" or peak_axis == "Y" or peak_axis == "Z":
                peak_idx, peak_properties = find_peaks(
                    detection_signal,
                    distance=peak_distance,
                    prominence=peak_prominence
                )
            else:  
                peak_idx, peak_properties = find_peaks(
                    -detection_signal,
                    distance=peak_distance,
                    prominence=peak_prominence
                )

            peak_times = peak_idx / imu_fs

            breathing_at_peaks = np.interp(
                peak_times,
                time_chest,
                c
            )

            st.success(
                f"{len(peak_idx)} peaks detected on axis {peak_axis}"
            )

            # Peaks on acceleration signal

            fig.add_trace(
                go.Scatter(
                    x=peak_times,
                    y=detection_signal[peak_idx],
                    mode="markers",
                    marker=dict(
                        symbol="circle-open",
                        size=12,
                        color="red",
                        line=dict(
                            color="red",
                            width=2
                        )
                    ),
                    name="Detected Peaks"
                ),
              
                row=peak_row,
                col=1
                
            )

            # Same instants on breathing signal

            x_lines = []
            y_lines = []

            ymin = np.min(c)
            ymax = np.max(c)

            for t in peak_times:
                x_lines.extend([t, t, None])
                y_lines.extend([ymin, ymax, None])

            fig.add_trace(
                go.Scatter(
                    x=x_lines,
                    y=y_lines,
                    mode="lines",
                    line=dict(
                        color="lightblue",
                        width=1,
                        dash="dot"
                    ),
                    showlegend=False,
                    hoverinfo="skip"
                ),
                row=4,
                col=1
            ) 

        # --------------------------------------------------
        # FORMATTING
        # --------------------------------------------------

        fig.update_layout(
            template="plotly_white",
            height=950,
            hovermode="x unified",
            margin=dict(
                l=40,
                r=40,
                t=60,
                b=40
            ),
            legend=dict(
                orientation="h"
            )
        )

        fig.update_xaxes(
            showgrid=True,
            gridwidth=1,
            gridcolor="#eaeaea"
        )

        acc_abs_max = max(
            np.max(ax),
            np.max(ay),
            np.max(az)
        )
        acc_abs_min = min(
            np.min(ax),
            np.min(ay),
            np.min(az)
        )

        acc_limit_up = acc_abs_max * 1.10
        acc_limit_down = acc_abs_min * 1.10
        for row in [1, 2, 3]:
            fig.update_yaxes(
                range=[acc_limit_down, acc_limit_up],
                showgrid=True,
                gridwidth=1,
                gridcolor='#eaeaea',
                zeroline=False,
                row=row,
                col=1
            )

        # Chest panel keeps automatic scaling
        fig.update_yaxes(
            showgrid=True,
            gridwidth=1,
            gridcolor='#eaeaea',
            zeroline=False,
            row=4,
            col=1
        )

        fig.update_xaxes(
            rangeslider=dict(
                visible=True,
                thickness=0.05
            ),
            row=4,
            col=1
        )

        fig.update_xaxes(
            title_text="Time (s)",
            row=4,
            col=1
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            theme=None
        )

        st.subheader("Player Load Analysis")

        display_mode = st.radio(
            "Display",
            ["Total", "Per second", "Per minute"],
            horizontal=True
        )

        col1, col2 = st.columns(2)

        with col1:
            start_time = st.number_input(
                "Start time (s)",
                min_value=0.0,
                value=0.0,
                step=1.0
            )

        with col2:
            end_time = st.number_input(
                "End time (s)",
                min_value=0.0,
                value=float(time_imu[-1]),
                step=1.0
            )
            start_idx = int(start_time * 125)
        end_idx = int(end_time * 125)

        start_idx = max(0, start_idx)
        end_idx = min(len(ax), end_idx)
        ax_seg = ax_f[start_idx:end_idx]
        ay_seg = ay_f[start_idx:end_idx]
        az_seg = az_f[start_idx:end_idx]
        dx = np.diff(ax_seg)
        dy = np.diff(ay_seg)
        dz = np.diff(az_seg)
        acc_mag = np.sqrt(dx**2 + dy**2 + dz**2)/100
        duration = end_time - start_time

        player_load = np.sum(acc_mag) / 125
        pl_per_sec = player_load / duration
        pl_per_min = pl_per_sec * 60
        
        if display_mode == "Total":
            value = player_load
            unit = "AU"

        elif display_mode == "Per second":
            value = pl_per_sec
            unit = "AU/s"

        else:  # Per minute
            value = pl_per_min
            unit = "AU/min"

        st.metric(
            "Player Load",
            f"{value:.1f} {unit}"
        )



    except Exception as e:

        st.error(
            "Error processing the JSON file."
        )

        st.exception(e)
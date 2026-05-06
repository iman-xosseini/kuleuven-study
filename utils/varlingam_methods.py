# ============================================================
# VAR-LiNGAM helper methods for this notebook
# ============================================================
# Assumes that df_MET exists in the notebook and contains:
#   MET_TimeCycleStart, MET_TimeCycleEnd
# The main method intentionally has exactly four required parameters:
#   input_dataframe, target_dataframe, target_variable, lag

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _get_met_time_columns() -> pd.DataFrame:
    """Return MET cycle start/end columns from the global notebook variable df_MET."""
    if "df_MET" not in globals():
        raise NameError(
            "df_MET is not defined. Run the notebook cell that creates df_MET before calling this method."
        )

    required_cols = ["MET_TimeCycleStart", "MET_TimeCycleEnd"]
    missing = [col for col in required_cols if col not in df_MET.columns]
    if missing:
        raise KeyError(f"df_MET is missing required time columns: {missing}")

    return df_MET[required_cols].copy()


def _drop_duplicate_named_columns(df_in: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate column names while keeping the first occurrence."""
    return df_in.loc[:, ~df_in.columns.duplicated()].copy()


def _drop_highly_correlated_columns(
    X: pd.DataFrame,
    threshold: float = 0.995,
    always_keep: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Drop near-duplicate/highly correlated variables.

    This is useful when VARLiNGAM fails with numerical warnings/errors such as
    'leading minor is not positive definite', usually caused by multicollinearity.
    """
    always_keep = set(always_keep or [])

    if X.shape[1] <= 1:
        return X.copy(), []

    corr = X.corr().abs().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

    to_drop = []
    for col in upper.columns:
        if col in always_keep:
            continue
        if (upper[col] > threshold).any():
            to_drop.append(col)

    return X.drop(columns=to_drop), to_drop


def diagnose_varlingam_input(
    X: pd.DataFrame,
    lag: int,
    warnings_list: Optional[List[str]] = None,
    exception: Optional[Exception] = None,
) -> pd.DataFrame:
    """
    Helper function that summarizes common reasons why VARLiNGAM gives warnings or fails.

    Returns a small diagnostics dataframe with the problem type, severity, and recommendation.
    """
    issues = []
    warnings_list = warnings_list or []

    n_rows, n_cols = X.shape
    n_params_approx = n_cols * lag

    if exception is not None:
        issues.append({
            "issue": "VARLiNGAM exception",
            "severity": "error",
            "detail": str(exception),
            "recommendation": "Inspect the specific error. If it mentions positive definiteness, reduce multicollinearity or use fewer variables/lags.",
        })

    if warnings_list:
        issues.append({
            "issue": "VARLiNGAM warning(s)",
            "severity": "warning",
            "detail": " | ".join(warnings_list),
            "recommendation": "Warnings are captured even though the notebook globally suppresses warnings. Check whether the fitted graph is numerically stable.",
        })

    if n_rows <= n_params_approx + 5:
        issues.append({
            "issue": "Low sample size for VAR lag structure",
            "severity": "warning",
            "detail": f"Rows={n_rows}, variables={n_cols}, lag={lag}, approximate lagged predictors={n_params_approx}.",
            "recommendation": "Use fewer variables, reduce lag, or increase the number of time-ordered observations.",
        })

    constant_cols = X.columns[X.nunique(dropna=True) <= 1].tolist()
    if constant_cols:
        issues.append({
            "issue": "Constant columns",
            "severity": "warning",
            "detail": f"{len(constant_cols)} constant columns: {constant_cols[:20]}",
            "recommendation": "Drop constant columns before fitting VARLiNGAM.",
        })

    missing_count = int(X.isna().sum().sum())
    if missing_count > 0:
        issues.append({
            "issue": "Missing values",
            "severity": "warning",
            "detail": f"Total missing values: {missing_count}",
            "recommendation": "Drop, interpolate, or impute missing values before fitting. Avoid arbitrary imputation for time-series causality.",
        })

    if n_cols > 1:
        corr = X.corr().abs().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        high_corr_pairs = int((upper > 0.995).sum().sum())
        if high_corr_pairs > 0:
            issues.append({
                "issue": "Near-perfect multicollinearity",
                "severity": "warning",
                "detail": f"Found {high_corr_pairs} variable pairs with absolute correlation > 0.995.",
                "recommendation": "Drop duplicate/near-duplicate features. This often resolves positive-definite matrix warnings.",
            })

        try:
            corr_values = corr.values
            condition_number = float(np.linalg.cond(corr_values))
            if np.isfinite(condition_number) and condition_number > 1e8:
                issues.append({
                    "issue": "Ill-conditioned correlation matrix",
                    "severity": "warning",
                    "detail": f"Condition number: {condition_number:.2e}",
                    "recommendation": "The variables are numerically unstable together. Remove highly correlated columns or reduce dimensionality.",
                })
            elif not np.isfinite(condition_number):
                issues.append({
                    "issue": "Singular correlation matrix",
                    "severity": "warning",
                    "detail": "Condition number is infinite or undefined.",
                    "recommendation": "Drop collinear/duplicate variables before fitting VARLiNGAM.",
                })
        except Exception as cond_error:
            issues.append({
                "issue": "Could not compute condition number",
                "severity": "info",
                "detail": str(cond_error),
                "recommendation": "Proceed, but inspect correlations manually if VARLiNGAM fails.",
            })

    if not issues:
        issues.append({
            "issue": "No obvious input problem detected",
            "severity": "ok",
            "detail": f"Rows={n_rows}, variables={n_cols}, lag={lag}.",
            "recommendation": "If VARLiNGAM still fails, try fewer variables, lower lag, stronger preprocessing, or another temporal causal method.",
        })

    return pd.DataFrame(issues)


def _prepare_varlingam_dataframe(
    input_dataframe: pd.DataFrame,
    target_dataframe: pd.DataFrame,
    target_variable: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], Dict[str, Any]]:
    """
    Merge input features with MET time columns and the selected target variable.

    Returns:
        data_with_time: cleaned dataframe including MET time columns.
        X_model: numeric dataframe used by VARLiNGAM.
        feature_names: names corresponding to X_model columns.
        preprocessing_report: what was dropped/changed.
    """
    if target_variable not in target_dataframe.columns:
        raise KeyError(
            f"target_variable='{target_variable}' was not found in target_dataframe. "
            f"Available columns: {list(target_dataframe.columns)}"
        )

    if len(input_dataframe) != len(target_dataframe):
        raise ValueError(
            f"input_dataframe and target_dataframe must have the same number of rows. "
            f"Got {len(input_dataframe)} and {len(target_dataframe)}."
        )

    time_df = _get_met_time_columns()
    if len(time_df) != len(input_dataframe):
        raise ValueError(
            f"df_MET time columns and input_dataframe must have the same number of rows. "
            f"Got {len(time_df)} and {len(input_dataframe)}."
        )

    # Avoid duplicate target if it already exists in the input dataframe.
    input_part = input_dataframe.copy()
    if target_variable in input_part.columns:
        input_part = input_part.drop(columns=[target_variable])

    data_with_time = pd.concat(
        [
            time_df.reset_index(drop=True),
            input_part.reset_index(drop=True),
            target_dataframe[[target_variable]].reset_index(drop=True),
        ],
        axis=1,
    )
    data_with_time = _drop_duplicate_named_columns(data_with_time)

    # Keep time columns for traceability but do not pass them to VARLiNGAM.
    time_cols = ["MET_TimeCycleStart", "MET_TimeCycleEnd"]
    for col in time_cols:
        data_with_time[col] = pd.to_datetime(data_with_time[col], errors="coerce")

    # Sort by time if possible. VARLiNGAM is time-order sensitive.
    if data_with_time["MET_TimeCycleStart"].notna().any():
        data_with_time = data_with_time.sort_values("MET_TimeCycleStart", kind="mergesort").reset_index(drop=True)

    candidate_cols = [col for col in data_with_time.columns if col not in time_cols]
    X_model = data_with_time[candidate_cols].apply(pd.to_numeric, errors="coerce")

    preprocessing_report: Dict[str, Any] = {
        "initial_rows": int(X_model.shape[0]),
        "initial_columns": int(X_model.shape[1]),
        "target_variable": target_variable,
    }

    # Drop columns that are fully non-numeric/missing after conversion.
    all_missing_cols = X_model.columns[X_model.isna().all()].tolist()
    if all_missing_cols:
        X_model = X_model.drop(columns=all_missing_cols)

    # Drop rows with missing/infinite values after numeric conversion.
    X_model = X_model.replace([np.inf, -np.inf], np.nan)
    valid_rows = X_model.notna().all(axis=1)
    dropped_rows = int((~valid_rows).sum())
    X_model = X_model.loc[valid_rows].copy()
    data_with_time = data_with_time.loc[valid_rows].reset_index(drop=True)
    X_model = X_model.reset_index(drop=True)

    # Drop constant columns, except the target cannot be constant for meaningful analysis anyway.
    constant_cols = X_model.columns[X_model.nunique(dropna=True) <= 1].tolist()
    if constant_cols:
        X_model = X_model.drop(columns=constant_cols)

    if target_variable not in X_model.columns:
        raise ValueError(
            f"After preprocessing, target variable '{target_variable}' is not available. "
            "It may be non-numeric, fully missing, or constant."
        )

    preprocessing_report.update({
        "dropped_all_missing_columns": all_missing_cols,
        "dropped_constant_columns": constant_cols,
        "dropped_rows_with_missing_or_infinite_values": dropped_rows,
        "final_rows": int(X_model.shape[0]),
        "final_columns": int(X_model.shape[1]),
    })

    return data_with_time, X_model, list(X_model.columns), preprocessing_report


def _fit_varlingam_with_warning_capture(
    X_model: pd.DataFrame,
    lag: int,
    prune: bool = True,
):
    """Fit VARLiNGAM while capturing warnings that are otherwise suppressed in this notebook."""
    import lingam

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        model = lingam.VARLiNGAM(
            lags=int(lag),
            criterion=None,   # force the exact lag supplied by the user
            prune=prune,
            random_state=42,
        )
        model.fit(X_model.values)

    warning_messages = [str(w.message) for w in caught_warnings]
    return model, warning_messages


def _adjacency_matrices_to_edge_table(
    adjacency_matrices: np.ndarray,
    feature_names: List[str],
    zero_threshold: float = 1e-10,
) -> pd.DataFrame:
    """
    Convert VARLiNGAM adjacency matrices into a readable edge table.

    In lingam.VARLiNGAM, adjacency_matrices_[tau][target, source] stores the effect
    from source at lag tau to target at current time t.
    tau=0 means contemporaneous x_j(t) -> x_i(t).
    tau=1 means lagged x_j(t-1) -> x_i(t), etc.
    """
    edges = []

    for tau, matrix in enumerate(adjacency_matrices):
        matrix = np.asarray(matrix)
        for target_idx in range(matrix.shape[0]):
            for source_idx in range(matrix.shape[1]):
                coef = float(matrix[target_idx, source_idx])

                if abs(coef) <= zero_threshold:
                    continue
                if tau == 0 and source_idx == target_idx:
                    continue

                source_var = feature_names[source_idx]
                target_var = feature_names[target_idx]
                source_node = f"{source_var}(t)" if tau == 0 else f"{source_var}(t-{tau})"
                target_node = f"{target_var}(t)"

                edges.append({
                    "source": source_var,
                    "target": target_var,
                    "source_node": source_node,
                    "target_node": target_node,
                    "lag": int(tau),
                    "effect": coef,
                    "abs_effect": abs(coef),
                    "sign": "positive" if coef > 0 else "negative",
                })

    if not edges:
        return pd.DataFrame(
            columns=["source", "target", "source_node", "target_node", "lag", "effect", "abs_effect", "sign"]
        )

    return pd.DataFrame(edges).sort_values("abs_effect", ascending=False).reset_index(drop=True)


def run_varlingam_causal_graph(
    input_dataframe: pd.DataFrame,
    target_dataframe: pd.DataFrame,
    target_variable: str,
    lag: int,
) -> Dict[str, Any]:
    """
    Main method requested by the user.

    Parameters
    ----------
    input_dataframe : pd.DataFrame
        Feature dataframe, e.g. df_DRY, df_DXP, or a selected feature subset.
    target_dataframe : pd.DataFrame
        Target dataframe, e.g. df_target.
    target_variable : str
        Name of target variable, e.g. 'CV_Warpage' or 'LBL_NOK'.
    lag : int
        Exact VARLiNGAM lag to use.

    Returns
    -------
    dict with:
        model               : fitted VARLiNGAM model
        adjacency_matrices  : VARLiNGAM adjacency matrices
        edge_table          : readable causal edge table
        data_with_time      : feature+target dataframe with MET_TimeCycleStart and MET_TimeCycleEnd
        X_model             : numeric dataframe actually used by VARLiNGAM
        feature_names       : variable names used in the model
        diagnostics         : helper diagnostics dataframe
        warnings            : captured warnings
        preprocessing_report: preprocessing details
        fit_status          : status string
    """
    if not isinstance(lag, int) or lag < 1:
        raise ValueError("lag must be a positive integer, e.g. 1, 2, or 3.")

    data_with_time, X_model, feature_names, preprocessing_report = _prepare_varlingam_dataframe(
        input_dataframe=input_dataframe,
        target_dataframe=target_dataframe,
        target_variable=target_variable,
    )

    diagnostics_before = diagnose_varlingam_input(X_model, lag)

    model = None
    warning_messages: List[str] = []
    exception = None
    fit_status = "not_fitted"
    fallback_report: Dict[str, Any] = {}

    try:
        model, warning_messages = _fit_varlingam_with_warning_capture(X_model, lag, prune=True)
        fit_status = "fitted_with_pruning"
    except Exception as exc:
        exception = exc
        fit_status = "initial_fit_failed"

    # If there was a numerical warning/error, try a conservative fallback:
    # 1) remove near-duplicate/highly correlated columns,
    # 2) fit without adaptive-lasso pruning.
    warning_text = " ".join(warning_messages).lower()
    exception_text = str(exception).lower() if exception is not None else ""
    needs_fallback = (
        exception is not None
        or "positive definite" in warning_text
        or "positive definite" in exception_text
        or "singular" in warning_text
        or "singular" in exception_text
        or "covariance" in warning_text
        or "covariance" in exception_text
    )

    X_used = X_model
    if needs_fallback:
        X_reduced, dropped_corr_cols = _drop_highly_correlated_columns(
            X_model,
            threshold=0.995,
            always_keep=[target_variable],
        )
        fallback_report["dropped_highly_correlated_columns"] = dropped_corr_cols
        fallback_report["fallback_prune"] = False

        try:
            model, fallback_warnings = _fit_varlingam_with_warning_capture(X_reduced, lag, prune=False)
            warning_messages = warning_messages + fallback_warnings
            X_used = X_reduced
            feature_names = list(X_reduced.columns)
            fit_status = "fitted_after_warning_helper_fallback"
        except Exception as fallback_exc:
            diagnostics_after_failure = diagnose_varlingam_input(
                X_model,
                lag,
                warnings_list=warning_messages,
                exception=fallback_exc,
            )
            raise RuntimeError(
                "VARLiNGAM failed even after the warning-helper fallback. "
                "Inspect the returned diagnostics by running diagnose_varlingam_input(X_model, lag). "
                f"Original error: {exception}; fallback error: {fallback_exc}"
            ) from fallback_exc

    diagnostics = diagnose_varlingam_input(
        X_used,
        lag,
        warnings_list=warning_messages,
        exception=exception,
    )

    adjacency_matrices = np.asarray(model.adjacency_matrices_)
    edge_table = _adjacency_matrices_to_edge_table(adjacency_matrices, feature_names)

    try:
        causal_order = [feature_names[i] for i in model.causal_order_]
    except Exception:
        causal_order = []

    result = {
        "model": model,
        "adjacency_matrices": adjacency_matrices,
        "edge_table": edge_table,
        "data_with_time": data_with_time,
        "X_model": X_used,
        "feature_names": feature_names,
        "target_variable": target_variable,
        "lag": lag,
        "causal_order": causal_order,
        "diagnostics_before_fit": diagnostics_before,
        "diagnostics": diagnostics,
        "warnings": warning_messages,
        "preprocessing_report": preprocessing_report,
        "fallback_report": fallback_report,
        "fit_status": fit_status,
    }

    print(f"VARLiNGAM status: {fit_status}")
    print(f"Rows used: {X_used.shape[0]} | Variables used: {X_used.shape[1]} | Lag: {lag}")
    print(f"Edges extracted before visualization thresholding: {len(edge_table)}")
    if warning_messages:
        print("Captured warning(s):")
        for msg in warning_messages:
            print(f"  - {msg}")
    if fallback_report.get("dropped_highly_correlated_columns"):
        print("Fallback dropped highly correlated columns:")
        print(fallback_report["dropped_highly_correlated_columns"])

    return result


def visualize_varlingam_graph(
    varlingam_result: Dict[str, Any],
    theme: str = "publication",
    threshold: float = 0.05,
    top_n_edges: Optional[int] = 40,
    show_edge_labels: bool = True,
    figsize: Tuple[int, int] = (15, 9),
    save_path: Optional[str] = None,
):
    """
    Visualize a VARLiNGAM causal graph with different themes.

    Parameters
    ----------
    varlingam_result : dict
        Output of run_varlingam_causal_graph(...).
    theme : str
        One of: 'publication', 'dark', 'minimal', 'presentation', 'target_focus'.
    threshold : float
        Only plot edges with abs(effect) >= threshold.
    top_n_edges : int or None
        Plot only the strongest N edges after thresholding. Use None for all edges.
    show_edge_labels : bool
        Whether to show coefficients on edges.
    figsize : tuple
        Matplotlib figure size.
    save_path : str or None
        Optional path to save the figure.
    """
    try:
        import networkx as nx
    except ImportError as exc:
        raise ImportError(
            "networkx is required for visualization. Install it with: pip install networkx"
        ) from exc

    edge_table = varlingam_result["edge_table"].copy()
    target_variable = varlingam_result.get("target_variable")
    feature_names = varlingam_result.get("feature_names", [])

    if edge_table.empty:
        raise ValueError("No edges found in varlingam_result['edge_table'].")

    edge_table = edge_table[edge_table["abs_effect"] >= threshold].copy()
    if top_n_edges is not None:
        edge_table = edge_table.nlargest(top_n_edges, "abs_effect")

    if edge_table.empty:
        raise ValueError(
            f"No edges survive threshold={threshold}. Try a smaller threshold, e.g. 0.01."
        )

    themes = {
        "publication": {
            "background": "white", "node_current": "#E8F1FA", "node_lag": "#F4F4F4",
            "node_target": "#FFD166", "edge_pos": "#2A9D8F", "edge_neg": "#E76F51",
            "font": "black", "edge_label": "#333333", "title": "black",
        },
        "dark": {
            "background": "#111827", "node_current": "#1F77B4", "node_lag": "#374151",
            "node_target": "#F59E0B", "edge_pos": "#34D399", "edge_neg": "#F87171",
            "font": "white", "edge_label": "white", "title": "white",
        },
        "minimal": {
            "background": "white", "node_current": "white", "node_lag": "white",
            "node_target": "#F5F5F5", "edge_pos": "#555555", "edge_neg": "#999999",
            "font": "black", "edge_label": "#555555", "title": "black",
        },
        "presentation": {
            "background": "white", "node_current": "#D7E3FC", "node_lag": "#EDE7F6",
            "node_target": "#FFCC80", "edge_pos": "#006D77", "edge_neg": "#D62828",
            "font": "black", "edge_label": "#222222", "title": "black",
        },
        "target_focus": {
            "background": "white", "node_current": "#ECEFF1", "node_lag": "#F7F7F7",
            "node_target": "#FFB703", "edge_pos": "#219EBC", "edge_neg": "#FB8500",
            "font": "black", "edge_label": "#333333", "title": "black",
        },
    }

    if theme not in themes:
        raise ValueError(f"Unknown theme='{theme}'. Choose one of: {list(themes.keys())}")

    cfg = themes[theme]

    G = nx.DiGraph()
    for _, row in edge_table.iterrows():
        G.add_edge(
            row["source_node"],
            row["target_node"],
            weight=row["effect"],
            abs_weight=row["abs_effect"],
            lag=row["lag"],
            sign=row["sign"],
        )

    # Layered time-aware layout: lagged variables on the left, current variables on the right.
    nodes = list(G.nodes())

    def _node_base_name(node: str) -> str:
        return node.split("(t")[0]

    def _node_lag(node: str) -> int:
        if "(t-" in node:
            return int(node.split("(t-")[1].split(")")[0])
        return 0

    base_order = {name: idx for idx, name in enumerate(feature_names)}
    pos = {}
    max_lag = max(_node_lag(node) for node in nodes)
    for node in nodes:
        lag_value = _node_lag(node)
        base = _node_base_name(node)
        y = -base_order.get(base, len(base_order))
        x = -lag_value
        pos[node] = (x, y)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(cfg["background"])
    ax.set_facecolor(cfg["background"])

    node_colors = []
    node_sizes = []
    for node in G.nodes():
        base = _node_base_name(node)
        lag_value = _node_lag(node)
        if base == target_variable and lag_value == 0:
            node_colors.append(cfg["node_target"])
            node_sizes.append(2400)
        elif lag_value == 0:
            node_colors.append(cfg["node_current"])
            node_sizes.append(1800)
        else:
            node_colors.append(cfg["node_lag"])
            node_sizes.append(1500)

    edge_colors = [cfg["edge_pos"] if G[u][v]["weight"] > 0 else cfg["edge_neg"] for u, v in G.edges()]
    edge_widths = [1.0 + 5.0 * G[u][v]["abs_weight"] / max(edge_table["abs_effect"].max(), 1e-12) for u, v in G.edges()]

    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors=cfg["font"],
        linewidths=1.0,
    )
    nx.draw_networkx_edges(
        G, pos, ax=ax,
        edge_color=edge_colors,
        width=edge_widths,
        arrows=True,
        arrowsize=18,
        connectionstyle="arc3,rad=0.08",
        alpha=0.85,
    )
    nx.draw_networkx_labels(
        G, pos, ax=ax,
        font_size=8,
        font_color=cfg["font"],
        font_weight="bold",
    )

    if show_edge_labels:
        edge_labels = {(u, v): f"{G[u][v]['weight']:.3f}" for u, v in G.edges()}
        nx.draw_networkx_edge_labels(
            G, pos, ax=ax,
            edge_labels=edge_labels,
            font_size=7,
            font_color=cfg["edge_label"],
            label_pos=0.55,
        )

    title = (
        f"VARLiNGAM causal graph for {target_variable} | "
        f"threshold ≥ {threshold}, shown edges = {len(edge_table)}"
    )
    ax.set_title(title, fontsize=14, color=cfg["title"], pad=20)

    # Add light vertical guides for time layers.
    for lag_value in range(max_lag, -1, -1):
        x = -lag_value
        label = "t" if lag_value == 0 else f"t-{lag_value}"
        ax.axvline(x=x, color="gray", linestyle="--", linewidth=0.5, alpha=0.25)
        ax.text(x, 1.02, label, transform=ax.get_xaxis_transform(), ha="center", color=cfg["font"], fontsize=10)

    ax.axis("off")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())

    plt.show()
    return fig, ax


# Example usage:
# result = run_varlingam_causal_graph(df_DRY, df_target, "CV_Warpage", 1)
# result["diagnostics"]
# result["edge_table"].head(20)
# visualize_varlingam_graph(result, theme="publication", threshold=0.05, top_n_edges=40)
# visualize_varlingam_graph(result, theme="dark", threshold=0.05, top_n_edges=40)

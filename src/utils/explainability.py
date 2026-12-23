"""
Explainability Module for DS Intent Classification
Tracks and visualizes belief progression during intent disambiguation
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    import plotly.graph_objects as go

    _PLOTLY_AVAILABLE = True
except ImportError:
    _PLOTLY_AVAILABLE = False


class BeliefTracker:
    """
    Tracks belief values across multiple turns during intent disambiguation.
    Provides methods to record, save, and retrieve belief progression.
    """

    def __init__(self):
        """Initialize an empty belief history."""
        self.belief_history: list[tuple[dict[str, float], str]] = []

    def record_belief(self, belief_dict: dict[str, float], turn_label: str):
        """
        Record belief values for a specific turn.

        Args:
            belief_dict: Dictionary mapping intent names to belief values
            turn_label: Label for this turn (e.g., "Turn 1", "After Clarification")
        """
        self.belief_history.append((belief_dict.copy(), turn_label))

    def clear_history(self):
        """Clear all recorded belief history."""
        self.belief_history = []

    def get_history(self) -> list[tuple[dict[str, float], str]]:
        """
        Get the complete belief history.

        Returns:
            List of tuples containing (belief_dict, turn_label)
        """
        return self.belief_history.copy()

    def get_latest_belief(self) -> dict[str, float] | None:
        """Get the most recent belief state.

        Returns:
            Latest belief dictionary, or None if no history
        """
        if not self.belief_history:
            return None
        return self.belief_history[-1][0]

    def save_to_json(self, filepath: str):
        """
        Save belief history to a JSON file.

        Args:
            filepath: Path to save the JSON file
        """
        history_export = [
            {"turn": label, "belief": belief_dict}
            for belief_dict, label in self.belief_history
        ]
        Path(filepath).write_text(json.dumps(history_export, indent=2))

    def load_from_json(self, filepath: str):
        """
        Load belief history from a JSON file.

        Args:
            filepath: Path to the JSON file
        """
        data = json.loads(Path(filepath).read_text())
        self.belief_history = [(entry["belief"], entry["turn"]) for entry in data]

    def get_final_belief(self) -> dict[str, float] | None:
        """
        Get the belief values from the last recorded turn.

        Returns:
            Dictionary of belief values from the final turn, or None if empty
        """
        if not self.belief_history:
            return None
        return self.belief_history[-1][0].copy()

    def get_belief_at_turn(self, turn_index: int) -> dict[str, float] | None:
        """
        Get belief values at a specific turn index.

        Args:
            turn_index: Index of the turn (0-based)

        Returns:
            Dictionary of belief values, or None if index is invalid
        """
        if 0 <= turn_index < len(self.belief_history):
            return self.belief_history[turn_index][0].copy()
        return None


class BeliefVisualizer:
    """
    Visualizes belief progression during intent disambiguation.
    Creates plots showing how belief values change across turns.
    """

    @staticmethod
    def plot_belief_progression(
        belief_history: list[tuple[dict[str, float], str]],
        title: str = "Belief Progression Over Turns",
        save_path: str | None = None,
        figsize: tuple[int, int] = (12, 6),
        show_uncertainty: bool = True,
    ):
        """
        Create a bar plot showing belief progression across turns.

        Args:
            belief_history: List of tuples [(belief_dict, "Turn 1"), (belief_dict, "Turn 2"), ...]
            title: Title for the plot
            save_path: Optional path to save the figure
            figsize: Figure size as (width, height)
            show_uncertainty: Whether to highlight uncertainty in red
        """
        if not belief_history:
            print("No belief history to plot.")
            return

        # Collect all intents across all turns
        all_intents = set()
        for belief_dict, _ in belief_history:
            all_intents.update(belief_dict.keys())

        if show_uncertainty:
            all_intents.add("Uncertainty")  # Ensure uncertainty is always included

        # Create records for DataFrame
        records = []
        for belief_dict, label in belief_history:
            for intent in all_intents:
                belief_value = belief_dict.get(intent, 0.0)
                records.append(
                    {"Intent": intent, "Belief": belief_value, "Turn": label}
                )

        df = pd.DataFrame(records)

        # Create the plot
        plt.figure(figsize=figsize)
        sns.barplot(data=df, x="Intent", y="Belief", hue="Turn", palette="tab10")
        plt.title(title, fontsize=14, fontweight="bold")
        plt.ylabel("Belief Value", fontsize=12)
        plt.xlabel("Intent", fontsize=12)
        plt.xticks(rotation=45, ha="right")
        plt.legend(title="Turn", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.ylim(0, 1.0)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Plot saved to {save_path}")
        else:
            plt.show()

        plt.close()

    @staticmethod
    def plot_top_intents_progression(
        belief_history: list[tuple[dict[str, float], str]],
        top_k: int = 5,
        title: str = "Top Intent Belief Progression",
        save_path: str | None = None,
        figsize: tuple[int, int] = (10, 6),
        ax=None,
        show_legend: bool = True,
    ):
        """
        Plot progression of top-k intents across turns using grouped bars.

        Args:
            belief_history: List of tuples [(belief_dict, "Turn 1"), (belief_dict, "Turn 2"), ...]
            top_k: Number of top intents to display
            title: Title for the plot
            save_path: Optional path to save the figure (ignored when ax is provided)
            figsize: Figure size as (width, height) — used only when ax is None
            ax: Optional matplotlib Axes to draw on. When provided the caller owns
                the figure; save_path and figsize are ignored and plt.show/close
                are not called. Use this to embed the chart in a multi-panel figure
                (e.g. the Study 2 explainability composite).
        """
        if not belief_history:
            print("No belief history to plot.")
            return

        final_beliefs = belief_history[-1][0]
        top_intents = sorted(final_beliefs.items(), key=lambda x: x[1], reverse=True)[
            :top_k
        ]
        top_intent_names = [intent for intent, _ in top_intents]

        turn_labels = [label for _, label in belief_history]
        turn_count = len(turn_labels)
        intent_count = len(top_intent_names)

        x = np.arange(turn_count)
        bar_width = 0.8 / max(intent_count, 1)

        standalone = ax is None
        if standalone:
            _fig, ax = plt.subplots(figsize=figsize)

        for idx, intent in enumerate(top_intent_names):
            intent_beliefs = [
                belief_dict.get(intent, 0.0) for belief_dict, _ in belief_history
            ]
            offsets = x - 0.4 + (idx + 0.5) * bar_width
            ax.bar(offsets, intent_beliefs, width=bar_width, label=intent)

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylabel("Belief Value", fontsize=12)
        ax.set_xlabel("Turn", fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(turn_labels, rotation=45, ha="right")
        if show_legend:
            ax.legend(title="Intent", bbox_to_anchor=(1.05, 1), loc="upper left")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3)

        if standalone:
            plt.tight_layout()
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
            else:
                plt.show()
            plt.close()

    @staticmethod
    def compare_belief_progressions(
        belief_histories: list[tuple[list[tuple[dict[str, float], str]], str]],
        title: str = "Belief Progression Comparison",
        save_path: str | None = None,
        figsize: tuple[int, int] = (14, 6),
    ):
        """
        Compare belief progressions from multiple sessions (e.g., LLM vs Human).

        Args:
            belief_histories: List of (belief_history, label) tuples
                e.g., [(llm_history, "LLM"), (human_history, "Human")]
            title: Title for the plot
            save_path: Optional path to save the figure
            figsize: Figure size as (width, height)
        """
        if not belief_histories:
            print("No belief histories to compare.")
            return

        # Collect all intents across all sessions
        all_intents = set()
        for history, _ in belief_histories:
            for belief_dict, _ in history:
                all_intents.update(belief_dict.keys())

        # Create subplots for each session
        fig, axes = plt.subplots(1, len(belief_histories), figsize=figsize, sharey=True)
        if len(belief_histories) == 1:
            axes = [axes]

        for idx, (history, session_label) in enumerate(belief_histories):
            ax = axes[idx]

            # Create records for this session
            records = []
            for belief_dict, turn_label in history:
                for intent in all_intents:
                    belief_value = belief_dict.get(intent, 0.0)
                    records.append(
                        {"Intent": intent, "Belief": belief_value, "Turn": turn_label}
                    )

            df = pd.DataFrame(records)

            # Plot
            palette = {
                intent: "#ff6961" if intent == "Uncertainty" else None
                for intent in all_intents
            }
            sns.barplot(
                data=df, x="Intent", y="Belief", hue="Turn", ax=ax, palette=palette
            )
            ax.set_title(session_label, fontsize=12, fontweight="bold")
            ax.set_ylabel("Belief Value" if idx == 0 else "", fontsize=10)
            ax.set_xlabel("Intent", fontsize=10)
            ax.tick_params(axis="x", rotation=45)
            ax.set_ylim(0, 1.0)
            ax.grid(axis="y", alpha=0.3)

            if idx < len(belief_histories) - 1:
                ax.get_legend().remove()
            else:
                ax.legend(title="Turn", bbox_to_anchor=(1.05, 1), loc="upper left")

        fig.suptitle(title, fontsize=14, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Comparison plot saved to {save_path}")
        else:
            plt.show()

        plt.close()

    @staticmethod
    def plot_app_style(
        belief_history: list[tuple[dict[str, float], str]],
        predicted_intent: str = "",
        true_intent: str = "",
        top_k: int = 5,
        title: str = "Belief Progression",
        leaf_only: bool = True,
        hierarchy: dict | None = None,
        save_path: str | None = None,
        figsize: tuple[int, int] = (11, 5),
    ):
        """
        Line-plot belief progression matching the Study 2 graph style from
        create_study2_explainability_graphs.py.

        Colour rules:
          - predicted intent   → strong blue (#1565C0), hollow circle, bold line
          - oracle intent      → dark green (#2E7D32), square marker (if different from predicted)
          - all others         → grey shades, receding

        Final turn is shaded with a light blue band labelled "committed".
        An outcome inset box shows ŷ / y★ labels in the top-right of the chart.

        Args:
            belief_history: List of (belief_dict, turn_label) tuples from BeliefTracker
            predicted_intent: System's final predicted intent (marked [ŷ])
            true_intent: Ground-truth intent (marked [y★]); omit if unknown
            top_k: Number of top intents plotted (ranked by final-turn belief)
            title: Chart title
            leaf_only: Filter to leaf intents before ranking (mirrors generate_belief_visualization)
            hierarchy: DS hierarchy dict — needed when leaf_only=True
            save_path: If given, save PNG to this path; otherwise call plt.show()
            figsize: Figure size in inches
        """
        if not belief_history:
            print("No belief history to plot.")
            return

        if leaf_only and hierarchy:
            all_intents = {k for bd, _ in belief_history for k in bd}
            leaves = {i for i in all_intents if i not in hierarchy or not hierarchy[i]}
            if leaves:
                belief_history = [
                    ({k: v for k, v in bd.items() if k in leaves}, label)
                    for bd, label in belief_history
                ]

        final_beliefs = belief_history[-1][0]
        top_intents = [
            intent
            for intent, _ in sorted(
                final_beliefs.items(), key=lambda x: x[1], reverse=True
            )[:top_k]
        ]

        GREY_SHADES = ["#9E9E9E", "#BDBDBD", "#D5D5D5"]
        intent_color: dict[str, str] = {}
        intent_lw: dict[str, float] = {}
        intent_zorder: dict[str, int] = {}
        intent_marker: dict[str, str] = {}
        grey_idx = 0
        for intent in top_intents:
            if intent == predicted_intent:
                intent_color[intent] = "#1565C0"
                intent_lw[intent] = 2.8
                intent_zorder[intent] = 10
                intent_marker[intent] = "o"
            elif intent == true_intent and intent != predicted_intent:
                intent_color[intent] = "#2E7D32"
                intent_lw[intent] = 2.0
                intent_zorder[intent] = 8
                intent_marker[intent] = "s"
            else:
                intent_color[intent] = GREY_SHADES[min(grey_idx, len(GREY_SHADES) - 1)]
                intent_lw[intent] = 1.2
                intent_zorder[intent] = 3
                intent_marker[intent] = "^"
                grey_idx += 1

        n_turns = len(belief_history)
        x = np.arange(n_turns)
        turn_labels = [label for _, label in belief_history]

        all_vals = [
            bd.get(intent, 0.0) for bd, _ in belief_history for intent in top_intents
        ]
        ymax = max(all_vals) * 1.28 if all_vals else 0.4
        ymax = max(ymax, 0.15)

        fig, ax = plt.subplots(figsize=figsize)

        for intent in reversed(top_intents):
            values = [bd.get(intent, 0.0) for bd, _ in belief_history]
            label = intent.replace("_", " ")
            if intent == predicted_intent:
                label += "  [ŷ]"
            elif intent == true_intent and intent != predicted_intent:
                label += "  [y★]"
            ax.plot(
                x,
                values,
                marker=intent_marker[intent],
                markersize=8 if intent == predicted_intent else 6,
                color=intent_color[intent],
                linewidth=intent_lw[intent],
                label=label,
                zorder=intent_zorder[intent],
                markerfacecolor="white"
                if intent == predicted_intent
                else intent_color[intent],
                markeredgecolor=intent_color[intent],
                markeredgewidth=2.2 if intent == predicted_intent else 1.4,
            )

        if n_turns > 1:
            ax.axvspan(
                x[-1] - 0.35, x[-1] + 0.35, alpha=0.07, color="#1565C0", zorder=1
            )
            ax.text(
                x[-1],
                ymax * 0.97,
                "committed",
                ha="center",
                va="top",
                fontsize=8,
                color="#1565C0",
                style="italic",
            )

        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_ylabel("Belief mass", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(turn_labels, fontsize=10)
        ax.set_xlim(-0.4, n_turns - 0.6)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", alpha=0.25, linestyle="--", color="#AAAAAA")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            title="Intent",
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            frameon=True,
            framealpha=0.92,
            fontsize=9,
            title_fontsize=9,
        )

        if predicted_intent or true_intent:
            outcome_parts = []
            if predicted_intent:
                outcome_parts.append(
                    f"ŷ  (prediction):  {predicted_intent.replace('_', ' ')}"
                )
            if true_intent:
                match_sym = (
                    "✓ match" if true_intent == predicted_intent else "✗ diverges"
                )
                outcome_parts.append(
                    f"y★ (oracle):      {true_intent.replace('_', ' ')}  {match_sym}"
                )
            ax.text(
                0.985,
                0.04,
                "\n".join(outcome_parts),
                transform=ax.transAxes,
                fontsize=8.2,
                va="bottom",
                ha="right",
                family="monospace",
                bbox={
                    "boxstyle": "round,pad=0.45",
                    "fc": "#F7F9FC",
                    "ec": "#BBBBCC",
                    "alpha": 0.95,
                },
                zorder=20,
            )

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=220, bbox_inches="tight")
        else:
            plt.show()
        plt.close(fig)

    @staticmethod
    def plot_top_intents_plotly(
        belief_history: list[tuple[dict[str, float], str]],
        top_k: int = 5,
        title: str = "Top Intent Belief Progression",
        leaf_only: bool = True,
        hierarchy: dict | None = None,
        height: int = 400,
    ):
        """
        Interactive Plotly grouped-bar chart — same layout as plot_top_intents_progression
        but using the plotly_white template from belief_viz.py for notebook rendering.

        Args:
            belief_history: List of (belief_dict, turn_label) tuples from BeliefTracker
            top_k: Top intents ranked by final-turn belief
            title: Chart title
            leaf_only: If True, filter to leaf intents (mirrors generate_belief_visualization)
            hierarchy: DS hierarchy dict — needed when leaf_only=True
            height: Figure height in pixels

        Returns:
            plotly.graph_objects.Figure (call .show() in Jupyter or pass to st.plotly_chart)
        """
        if not _PLOTLY_AVAILABLE:
            raise ImportError("plotly is required: pip install plotly")
        if not belief_history:
            return go.Figure().add_annotation(text="No belief history", showarrow=False)

        if leaf_only and hierarchy:
            all_intents = {k for bd, _ in belief_history for k in bd}
            leaves = {i for i in all_intents if i not in hierarchy or not hierarchy[i]}
            if leaves:
                belief_history = [
                    ({k: v for k, v in bd.items() if k in leaves}, label)
                    for bd, label in belief_history
                ]

        final_beliefs = belief_history[-1][0]
        top_intents = [
            intent
            for intent, _ in sorted(
                final_beliefs.items(), key=lambda x: x[1], reverse=True
            )[:top_k]
        ]
        turn_labels = [label for _, label in belief_history]

        fig = go.Figure()
        for intent in top_intents:
            fig.add_trace(
                go.Bar(
                    name=intent,
                    x=turn_labels,
                    y=[bd.get(intent, 0.0) for bd, _ in belief_history],
                    hovertemplate=f"<b>{intent}</b><br>Turn: %{{x}}<br>Belief: %{{y:.4f}}<extra></extra>",
                )
            )

        fig.update_layout(
            title=title,
            xaxis_title="Dialogue Turn",
            yaxis_title="Belief Value",
            yaxis_range=[0, 1],
            barmode="group",
            hovermode="x unified",
            template="plotly_white",
            height=height,
            legend_title="Intent",
            margin={"l": 50, "r": 50, "t": 80, "b": 50},
        )
        return fig

    @staticmethod
    def generate_belief_summary(
        belief_history: list[tuple[dict[str, float], str]],
    ) -> dict:
        """
        Generate a statistical summary of belief progression.

        Args:
            belief_history: List of tuples [(belief_dict, "Turn 1"), (belief_dict, "Turn 2"), ...]

        Returns:
            Dictionary containing summary statistics
        """
        if not belief_history:
            return {"error": "No belief history available"}

        # Extract data
        initial_beliefs = belief_history[0][0]
        final_beliefs = belief_history[-1][0]
        num_turns = len(belief_history)

        # Find most confident intent at each turn
        top_intents_per_turn = []
        for belief_dict, turn_label in belief_history:
            if belief_dict:
                top_intent = max(belief_dict.items(), key=lambda x: x[1])
                top_intents_per_turn.append(
                    {
                        "turn": turn_label,
                        "intent": top_intent[0],
                        "belief": top_intent[1],
                    }
                )

        # Calculate uncertainty progression
        uncertainty_progression = [
            {"turn": turn_label, "uncertainty": belief_dict.get("Uncertainty", 0.0)}
            for belief_dict, turn_label in belief_history
        ]

        summary = {
            "num_turns": num_turns,
            "initial_top_intent": max(initial_beliefs.items(), key=lambda x: x[1])[0]
            if initial_beliefs
            else None,
            "initial_top_belief": max(initial_beliefs.items(), key=lambda x: x[1])[1]
            if initial_beliefs
            else 0,
            "final_top_intent": max(final_beliefs.items(), key=lambda x: x[1])[0]
            if final_beliefs
            else None,
            "final_top_belief": max(final_beliefs.items(), key=lambda x: x[1])[1]
            if final_beliefs
            else 0,
            "top_intents_per_turn": top_intents_per_turn,
            "uncertainty_progression": uncertainty_progression,
            "initial_uncertainty": initial_beliefs.get("Uncertainty", 0.0),
            "final_uncertainty": final_beliefs.get("Uncertainty", 0.0),
        }

        return summary

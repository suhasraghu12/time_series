import os
import matplotlib.pyplot as plt

def generate_plots():
    # Ensure output directory exists
    os.makedirs("plots", exist_ok=True)

    # Experimental results
    lookbacks = [24, 48, 96, 192]
    
    trans_mae = [0.2000, 0.2028, 0.2035, 0.1905]
    trans_rmse = [0.2639, 0.2702, 0.2670, 0.2510]
    
    lstm_mae = [0.2165, 0.2194, 0.2294, 0.2277]
    lstm_rmse = [0.2805, 0.2859, 0.2947, 0.2956]

    # --- 1. DARK THEME GENERATION ---
    dark_bg = "#0f111a"
    dark_card = "#171a26"
    dark_grid = "rgba(255, 255, 255, 0.08)"
    blue_color = "#38bdf8"
    orange_color = "#f97316"
    white_text = "#ffffff"
    muted_text = "#94a3b8"

    with plt.style.context("dark_background"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)
        fig.patch.set_facecolor(dark_bg)
        
        # Left Subplot: MAE
        ax1.set_facecolor(dark_card)
        ax1.plot(lookbacks, trans_mae, color=blue_color, linestyle="-", marker="o", linewidth=2.5, markersize=8, label="Transformer")
        ax1.plot(lookbacks, lstm_mae, color=orange_color, linestyle="--", marker="s", linewidth=2.5, markersize=8, label="LSTM Baseline")
        ax1.set_title("Mean Absolute Error (MAE)", fontsize=14, fontweight="bold", color=white_text, pad=15)
        ax1.set_xlabel("Lookback Window (Hours)", fontsize=11, color=muted_text, labelpad=10)
        ax1.set_ylabel("MAE", fontsize=11, color=muted_text, labelpad=10)
        ax1.set_xticks(lookbacks)
        ax1.grid(True, color="#2e3440", linestyle=":", alpha=0.6)
        
        # Right Subplot: RMSE
        ax2.set_facecolor(dark_card)
        ax2.plot(lookbacks, trans_rmse, color=blue_color, linestyle="-", marker="o", linewidth=2.5, markersize=8, label="Transformer")
        ax2.plot(lookbacks, lstm_rmse, color=orange_color, linestyle="--", marker="s", linewidth=2.5, markersize=8, label="LSTM Baseline")
        ax2.set_title("Root Mean Squared Error (RMSE)", fontsize=14, fontweight="bold", color=white_text, pad=15)
        ax2.set_xlabel("Lookback Window (Hours)", fontsize=11, color=muted_text, labelpad=10)
        ax2.set_ylabel("RMSE", fontsize=11, color=muted_text, labelpad=10)
        ax2.set_xticks(lookbacks)
        ax2.grid(True, color="#2e3440", linestyle=":", alpha=0.6)

        # Labels, annotations and legends
        for ax, trans_vals, lstm_vals in [(ax1, trans_mae, lstm_mae), (ax2, trans_rmse, lstm_rmse)]:
            ax.legend(facecolor=dark_bg, edgecolor="#2e3440", fontsize=10, loc="upper right")
            ax.tick_params(colors=muted_text, labelsize=10)
            
            # Text Annotations for Transformer
            for x, y in zip(lookbacks, trans_vals):
                ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 10),
                            ha="center", fontsize=9, fontweight="bold", color=blue_color)
                            
            # Text Annotations for LSTM
            for x, y in zip(lookbacks, lstm_vals):
                ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, -15),
                            ha="center", fontsize=9, color=orange_color)

        plt.suptitle("Transformer vs LSTM — Performance Across Lookback Windows", fontsize=16, fontweight="bold", color=white_text, y=0.98)
        plt.tight_layout()
        plt.savefig("plots/crossover_plot.png", dpi=300, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')
        plt.close()

    # --- 2. LIGHT THEME GENERATION ---
    light_bg = "#ffffff"
    light_card = "#f8fafc"
    light_grid = "#cbd5e1"
    blue_light = "#1d4ed8"
    orange_light = "#ea580c"
    black_text = "#0f172a"
    muted_light = "#64748b"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)
    fig.patch.set_facecolor(light_bg)
    
    # Left Subplot: MAE
    ax1.set_facecolor(light_card)
    ax1.plot(lookbacks, trans_mae, color=blue_light, linestyle="-", marker="o", linewidth=2.5, markersize=8, label="Transformer")
    ax1.plot(lookbacks, lstm_mae, color=orange_light, linestyle="--", marker="s", linewidth=2.5, markersize=8, label="LSTM Baseline")
    ax1.set_title("Mean Absolute Error (MAE)", fontsize=14, fontweight="bold", color=black_text, pad=15)
    ax1.set_xlabel("Lookback Window (Hours)", fontsize=11, color=muted_light, labelpad=10)
    ax1.set_ylabel("MAE", fontsize=11, color=muted_light, labelpad=10)
    ax1.set_xticks(lookbacks)
    ax1.grid(True, color=light_grid, linestyle=":", alpha=0.8)
    
    # Right Subplot: RMSE
    ax2.set_facecolor(light_card)
    ax2.plot(lookbacks, trans_rmse, color=blue_light, linestyle="-", marker="o", linewidth=2.5, markersize=8, label="Transformer")
    ax2.plot(lookbacks, lstm_rmse, color=orange_light, linestyle="--", marker="s", linewidth=2.5, markersize=8, label="LSTM Baseline")
    ax2.set_title("Root Mean Squared Error (RMSE)", fontsize=14, fontweight="bold", color=black_text, pad=15)
    ax2.set_xlabel("Lookback Window (Hours)", fontsize=11, color=muted_light, labelpad=10)
    ax2.set_ylabel("RMSE", fontsize=11, color=muted_light, labelpad=10)
    ax2.set_xticks(lookbacks)
    ax2.grid(True, color=light_grid, linestyle=":", alpha=0.8)

    # Labels, annotations and legends
    for ax, trans_vals, lstm_vals in [(ax1, trans_mae, lstm_mae), (ax2, trans_rmse, lstm_rmse)]:
        ax.legend(facecolor=light_bg, edgecolor="#e2e8f0", fontsize=10, loc="upper right")
        ax.tick_params(colors=muted_light, labelsize=10)
        ax.spines['bottom'].set_color(light_grid)
        ax.spines['top'].set_color(light_grid)
        ax.spines['right'].set_color(light_grid)
        ax.spines['left'].set_color(light_grid)
        
        # Text Annotations for Transformer
        for x, y in zip(lookbacks, trans_vals):
            ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 10),
                        ha="center", fontsize=9, fontweight="bold", color=blue_light)
                        
        # Text Annotations for LSTM
        for x, y in zip(lookbacks, lstm_vals):
            ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, -15),
                        ha="center", fontsize=9, color=orange_light)

    plt.suptitle("Transformer vs LSTM — Performance Across Lookback Windows", fontsize=16, fontweight="bold", color=black_text, y=0.98)
    plt.tight_layout()
    plt.savefig("plots/crossover_plot_light.png", dpi=300, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')
    plt.close()

    print("Success: Generated plots/crossover_plot.png and plots/crossover_plot_light.png successfully.")

if __name__ == "__main__":
    generate_plots()

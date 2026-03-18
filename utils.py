import csv
import numpy as np

def minutes_to_time(minutes: int):
    """
    Converts cumulative minutes into (hours, minutes) format.
    
    Args:
        minutes (int): Total minutes from midnight.
        
    Returns:
        tuple: (hours, minutes)
    """
    hours = int(minutes // 60)
    minutes_res = int(minutes % 60)
    return hours, minutes_res


def hours_to_minutes(hours: float):
    """
    Converts a float hour representation (e.g., 10.30 for 10:30) 
    to cumulative minutes from midnight.
    
    Args:
        hours (float): Hours in HH.MM format.
        
    Returns:
        float: Total minutes.
    """
    hours_int = int(hours)
    # Extract decimal part and treat as minutes
    minutes_rem = np.round((hours - hours_int) * 1e02, 0)
    return hours_int * 60 + minutes_rem


def append_to_csv(filename, row):
    """
    Appends a single row to a CSV file.
    
    Args:
        filename (str): Path to the CSV file.
        row (list): List of values to append.
    """
    with open(filename, 'a', newline='') as f:
        writer = csv.writer(f, delimiter=',')
        writer.writerow(row)


def plot_operator_stats(csv_file):
    """
    Generates a stacked bar chart of operator workload (Service/Routing/Idle).
    Saves the plot as a PNG file in the same location as the CSV.
    """
    try:
        import pandas as pd
        import matplotlib.pyplot as plt
    except ImportError:
        print(" [Warning] pandas or matplotlib not installed. Skipping visualization.")
        return

    try:
        df = pd.read_csv(csv_file, delimiter='|')
        
        # Prepare data for stacked bars
        categories = ['Service Time', 'Routing Time', 'Idle time']
        labels = df['Operator'].astype(str).tolist()
        
        # Modern color palette
        colors = ['#636EFA', '#EF553B', '#00CC96']
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bottom = np.zeros(len(df))
        for i, cat in enumerate(categories):
            ax.bar(labels, df[cat], bottom=bottom, label=cat, color=colors[i], alpha=0.85)
            bottom += df[cat].values

        # Add line for Contracted Time (Capacity)
        ax.plot(labels, df['Contracted Time'], color='red', marker='_', markersize=12, 
                linestyle='None', label='Contracted Limit', linewidth=2)

        ax.set_title("Operator Resource Utilization Dashboard", fontsize=14, pad=20, fontweight='bold')
        ax.set_xlabel("Operator ID", fontsize=12)
        ax.set_ylabel("Duration (Minutes)", fontsize=12)
        ax.legend(loc='upper right', frameon=True, shadow=True)
        ax.grid(axis='y', linestyle='--', alpha=0.3)
        
        # Beautify spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        img_name = csv_file.replace('.csv', '.png')
        plt.savefig(img_name, dpi=150)
        print(f" [Dashboard] Stats visualization saved as: {img_name}")
        plt.close(fig)
    except Exception as e:
        print(f" [Error] Could not generate visualization: {e}")

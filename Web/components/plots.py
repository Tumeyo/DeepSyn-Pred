import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd

def plot_top_synergies(df, top_n=10):
    """Plot the top synergy combinations."""
    # Create a copy with display labels
    plot_df = df.nlargest(top_n, 'predicted_synergy').copy()
    plot_df['Display_Label'] = plot_df['Drug Pair'] + " (" + plot_df['cell_line'] + ")"
    
    # Sort for better display
    plot_df = plot_df.sort_values('predicted_synergy')
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, max(6, int(top_n/2))))
    
    # Create horizontal bar chart
    bars = ax.barh(plot_df['Display_Label'], plot_df['predicted_synergy'], color='#4B89DC')
    
    # Add values at end of bars
    for i, bar in enumerate(bars):
        value = plot_df['predicted_synergy'].iloc[i]
        ax.text(
            value + 0.01,
            bar.get_y() + bar.get_height()/2, 
            f"{value:.4f}",
            va='center',
            fontweight='bold',
            color='black'
        )
        
        # Add star indicators based on value
        if value > 30:
            ax.text(value - 0.5, bar.get_y() + bar.get_height()/2, "★★★", va='center', ha='right', color='black')
        elif value > 10:
            ax.text(value - 0.5, bar.get_y() + bar.get_height()/2, "★★", va='center', ha='right', color='black')
        elif value > 0:
            ax.text(value - 0.5, bar.get_y() + bar.get_height()/2, "★", va='center', ha='right', color='black')
    
    # Add legend
    ax.text(0.02, 0.02, "★★★ Хүчтэй синерги (>30)\n★★ Дунд зэрэг синерги (>10)\n★ Сул синерги (>0)", 
            transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.8), fontsize=9)
    
    # Add labels and title
    ax.set_xlabel('Синерги оноо')
    ax.set_title(f'Синерги оноогоор шилдэг {top_n} эмийн хослол')
    ax.grid(axis='x', linestyle='--', alpha=0.7)
    
    # Add vertical line at 0
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.5)
    
    # Adjust layout
    plt.tight_layout()
    
    return fig
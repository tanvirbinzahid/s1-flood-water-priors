"""JSTARS print variant (all text >= 8 pt at printed width). Shared style for all paper figures (IEEE widths, colour-blind-safe palette, vector PDF with embeddable fonts)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, os
ROOT = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(ROOT, 'paper', 'figures_jstars'); os.makedirs(FIG, exist_ok=True)
W1, W2 = 3.5, 6.95   # IEEE single / double column width (in)
C = dict(unet='#2166AC', ssl='#D6604D', ssl2='#B2182B', sslft='#762A83', otsu='#7F7F7F', crop='#4DAC26', non='#8C8C8C',
         post='#9AA5B1', pre='#1B7837', good='#1B7837', bad='#C51B7D', ink='#222222', soft='#F2F2F2', water='#2B83BA')
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'axes.grid': True, 'grid.color': '#E3E3E3', 'grid.linewidth': 0.5, 'axes.axisbelow': True, 'figure.dpi': 150, 'mathtext.fontset': 'stix'})

def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight', pad_inches=0.06, dpi=600)
    fig.savefig(os.path.join(FIG, name + '.png'), bbox_inches='tight', pad_inches=0.06, dpi=200)
    plt.close(fig); print('saved', name)
